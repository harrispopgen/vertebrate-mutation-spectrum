"""Life-history models of the spectrum: the species table with traits, and the joint
model  share ~ theta + body mass + maturity  that the hold-out and within-class analyses
share.

Trait columns read from data/traits/life_history.tsv (all untransformed):
    species, adult_mass_g, adult_mass_fishbase_g, female_maturity_d
`adult_mass_g` holds measured masses only; `adult_mass_fishbase_g` the FishBase
length-weight estimates used to fill fish that lack one (fish_mass=True).
"""
import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
import config as cfg
from . import phylo
from .classes import class_type, TYPES

CLASSES = ["Mammalia", "Aves", "Actinopteri", "Lepidosauria", "Testudines", "other"]
XATOL = 1e-3            # tolerance on lambda in the life-history fits


def load_traits():
    return pd.read_csv(cfg.data("traits", "life_history.tsv"), sep="\t").drop_duplicates("species").set_index("species")


def frame(fish_mass=False, spec="c52", types=False):
    """Panel species with shares (columns named by class), log10_theta, lm = log10 adult
    mass (g), lf = log10 female age at maturity (d), and grp, the vertebrate class used
    for hold-outs (turtles separated; everything outside the five big groups 'other').
    types=True sums the 52 classes into the five display types. Returns (D, columns)."""
    S = pd.read_csv(cfg.out("spectra.csv"))
    cols = [c for c in S.columns if c.startswith(spec + "|")]
    D = S[["biosample", "species", "class_group", "order", "theta", "log10_theta"]].copy()
    names = [c[len(spec) + 1:] for c in cols]
    for c, n in zip(cols, names):
        D[n] = S[c].values
    if types:
        ty = np.array([class_type(n) for n in names])
        for t in TYPES:
            D["type:" + t] = D[[n for n, k in zip(names, ty) if k == t]].sum(axis=1)
        names = ["type:" + t for t in TYPES]
    T = load_traits().reindex(D.species)
    m = T.adult_mass_g.where(T.adult_mass_g > 0)
    if fish_mass:
        m = m.fillna(T.adult_mass_fishbase_g.where(T.adult_mass_fishbase_g > 0))
    D["lm"] = np.log10(m).values
    D["lf"] = np.log10(T.female_maturity_d.where(T.female_maturity_d > 0)).values
    D["grp"] = np.where(D.order == "Testudines", "Testudines",
                        np.where(D.class_group.isin(CLASSES[:4]), D.class_group, "other"))
    return D, names


def gls(y, X, C):
    return phylo.gls(y, X, C, xatol=XATOL)


class JointFit(object):
    """share ~ 1 + theta + mass + maturity for every class on one species set.

    Lambda is estimated once per class and then held, so the model can be refitted
    thousands of times with a simulated trait (see `simulate`). run() returns the
    (mass, maturity) coefficients divided by the class's mean share, i.e. d log share
    per log10 unit of the trait."""

    def __init__(self, D, cols, C):
        self.n, self.C = len(D), C
        self.Y = D[cols].values
        self.mu = self.Y.mean(0)
        self.base = np.column_stack([np.ones(self.n), D.log10_theta.values])
        self.T = np.column_stack([D.lm.values, D.lf.values])
        self.X = np.column_stack([self.base, self.T])
        self.fits = [gls(self.Y[:, j], self.X, C) for j in range(len(cols))]
        self.lam = np.array([f.lam for f in self.fits])
        self.L = [cholesky(phylo.lam_V(C, l), lower=True) for l in self.lam]
        self.Yw = [solve_triangular(Lc, self.Y[:, j], lower=True) for j, Lc in enumerate(self.L)]
        self.Bw = [solve_triangular(Lc, self.base, lower=True) for Lc in self.L]

    def run(self, T=None):
        T = self.T if T is None else T
        b = np.empty((len(self.L), 2))
        for j, Lc in enumerate(self.L):
            Xw = np.column_stack([self.Bw[j], solve_triangular(Lc, T, lower=True)])
            b[j] = np.linalg.lstsq(Xw, self.Yw[j], rcond=None)[0][2:]
        return b / self.mu[:, None]

    def table(self, k=3):
        """Per-class coefficient k of X (3 = maturity, 2 = mass): relative effect, SE, p,
        and log2 fold change per tenfold increase in the trait at the set's median covariates."""
        med = np.median(self.X, axis=0)
        rows = []
        for f, mu in zip(self.fits, self.mu):
            base = med @ f.b
            lo, hi = base - f.b[k] / 2, base + f.b[k] / 2
            rows.append(dict(b=f.b[k], se=f.se[k], lam=f.lam, mean_share=mu, rel=f.b[k] / mu,
                             rel_se=f.se[k] / mu, p=f.p[k],
                             log2fc=np.log2(hi / lo) if lo > 0 and hi > 0 else np.nan))
        O = pd.DataFrame(rows)
        O["q"] = phylo.bh(O.p.values)
        return O


def simulate(F, k, nsim, rng):
    """nsim draws of trait k (0 mass, 1 maturity) from its own phylogenetic regression on
    the other trait: same tree structure and the same correlation with the other trait,
    but no relation to the spectrum beyond that. The null for 'this trait carries signal'."""
    y, other = F.T[:, k], F.T[:, 1 - k]
    X = np.column_stack([np.ones(F.n), other])
    f = gls(y, X, F.C)
    Lc = cholesky(phylo.lam_V(F.C, f.lam), lower=True)
    r = solve_triangular(Lc, y - X @ f.b, lower=True)
    return (X @ f.b)[:, None] + np.sqrt(r @ r / f.df) * (Lc @ rng.standard_normal((F.n, nsim)))


def sim_null(F, k, nsim, rng, stat):
    """stat(vector of relative coefficients of trait k) under `simulate`."""
    S = simulate(F, k, nsim, rng)
    out = []
    for s in range(nsim):
        T = F.T.copy()
        T[:, k] = S[:, s]
        out.append(stat(F.run(T)[:, k]))
    return np.array(out)
