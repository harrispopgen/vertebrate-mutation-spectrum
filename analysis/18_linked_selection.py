"""Is the theta signature produced by linked selection rather than by mutation?

Background selection removes more neutral diversity from GC-rich, early-replicating
DNA, and more so in large populations. A heterozygosity spectrum could then shift with
theta through WHERE diversity survives. Four tests (Supplementary Fig. 1):

  B  premise. Across vertebrate genomes with regional data, diversity in the GC-richest
     fifth of 100 kb windows relative to the GC-poorest falls with theta.
  A  size and direction. Human spectra for late, middle and early replicating thirds of
     the genome are mixed in proportion to their diversity, and the early third's
     weight is cut by the slope from B per tenfold increase in theta (middle third: half as much).
     B contrasts GC extremes, so this overstates the shift between thirds. The
     simulated fold changes per tenfold increase in theta are compared with the observed ones; q values
     are from a block bootstrap over 50 kb bins.
  C  sufficiency. Each genome's spectrum is recomputed with diversity equalized across
     deciles of window GC (rate = SNVs / targets / decile theta) and projected on the
     panel-wide theta loadings. The same genomes enter raw and standardized, so the
     change in slope is a paired comparison.
  D  the same for the GC-context axis: mean CLR of classes with two G/C flanks minus
     those with two A/T flanks, within C<>A, C<>G and C<>T.

Slopes in B-D are PGLS on the dated tree (Pagel's lambda by ML) over the genomes whose
species is in it; a genome of a species outside the panel has no tip and drops out. The
earlier estimator, OLS with taxonomic-group fixed effects over all genomes, is kept in
the output for comparison. A genome whose species data/genomes.tsv flags with a data-use
restriction would be tabulated (column `restricted`) and kept out of every fit and
figure; this repository lists no such genome, so the column is False throughout. Standardizing removes
GC-correlated diversity whatever its cause, so its effect bounds linked selection from
above.

Inputs: data/windows/ (prep/window_counts.py), data/hprc/rt_bin_counts.npz
        (prep/hprc_rt_bin_counts.py), results/spectra.csv, results/theta_pgls.csv
Output: results/linked_selection_gc_genomes.csv, linked_selection_gc_fits.csv,
        linked_selection_rt_simulation.csv
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
from scipy.stats import norm, t as tdist
import config as cfg
from mutspec import io, phylo, spectrum as sp
from mutspec.classes import het_class

B = "ACGT"
VERTEBRATE = ["mammal", "bird", "reptile", "amphibian", "fish"]
# window-table species name -> the panel's name for the same genome (the bowfin assembly
# is filed under Amia calva in the panel; A. ocellicauda is the later split)
PANEL_NAME = {"Amia ocellicauda": "Amia calva"}
N_BOOT_GENOMES, N_BOOT_BINS = 2000, 500


def class_matrix(channels):
    """(channels x 52) indicator folding (triplet, mutation_type) channels into classes."""
    lab = [het_class(t, mt) for t, mt in channels]
    cls = sorted(set(lab))
    A = np.zeros((len(lab), len(cls)))
    A[np.arange(len(lab)), [cls.index(l) for l in lab]] = 1
    return cls, A


def theta_loadings(cls):
    """Panel-wide PGLS slope of each class's CLR share on log10 theta."""
    S = pd.read_csv(cfg.out("spectra.csv"))
    Y = sp.clr(S[["c52|" + c for c in cls]].values)
    C = phylo.covariance(S.species, cfg.TREE)
    return np.array([phylo.pgls(Y[:, j], S.log10_theta.values, C).b[1] for j in range(len(cls))])


def fe_fit(x, y, g):
    """OLS slope of y on x with group fixed effects: slope, se, p."""
    X = np.column_stack([x, pd.get_dummies(g).values.astype(float)])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ b
    df = len(y) - X.shape[1]
    se = np.sqrt(r @ r / df * np.linalg.pinv(X.T @ X)[0, 0])
    return b[0], se, 2 * tdist.sf(abs(b[0] / se), df)


def gc_genomes(loadings=None):
    """Per genome: theta, GC-quintile diversity ratio, and the signature score S and
    GC-context axis G from raw and GC-decile-standardized spectra."""
    T = pd.read_csv(cfg.data("windows", "gc_deciles.tsv"), sep="\t")
    meta = pd.read_csv(cfg.data("windows", "genomes.tsv"), sep="\t").set_index("genome")
    P = pd.read_csv(cfg.data("genomes.tsv"), sep="\t")
    restricted = set(P.species[P.exclude_reason.astype(str).str.contains("data-use restriction")])
    tips = {t.name for t in phylo.load_tree("dated").get_terminals()}
    tcols = [c for c in T.columns if c.startswith("t_")]
    hcols = [c for c in T.columns if c.startswith("h_")]
    cls, A = class_matrix([tuple(c[2:].split("_")) for c in hcols])
    hum = np.repeat(io.hg38_triplets().reindex([c[2:] for c in tcols]).values, 3)
    L = theta_loadings(cls) if loadings is None else loadings.reindex(cls).values
    fam = np.array([c[2:5] for c in cls])
    ngc = np.array([(c[0] in "CG") + (c[6] in "CG") for c in cls])
    rows = []
    for gname, d in T.groupby("genome"):
        d = d.sort_values("decile")
        het, tri, call = d[hcols].values.astype(float), d[tcols].values.astype(float), d.callable.values
        nh = het.sum(1)
        th10 = nh / call
        sp_ = meta.species.get(gname)
        tip = PANEL_NAME.get(sp_, sp_)
        r = dict(genome=gname, species=sp_, group=meta.group.get(gname), restricted=sp_ in restricted,
                 tree_species=tip if tip in tips else np.nan,
                 theta=nh.sum() / call.sum(), n_windows=int(d.n_windows.sum()), n_snvs=int(nh.sum()),
                 gc_poorest_fifth=d.gc.values[:2].sum() / call[:2].sum(),
                 gc_richest_fifth=d.gc.values[8:].sum() / call[8:].sum(),
                 log10_ratio_gc=np.log10(nh[8:].sum() / call[8:].sum() / (nh[:2].sum() / call[:2].sum())))
        for tag, wt in (("raw", np.ones(10)), ("std", 1 / th10)):
            y = ((het * wt[:, None]).sum(0) / np.repeat(tri.sum(0), 3) * hum) @ A
            c = sp.clr(y) if (y > 0).all() else np.full(len(cls), np.nan)
            r["G_" + tag] = np.mean([c[(fam == f) & (ngc == 2)].mean() - c[(fam == f) & (ngc == 0)].mean()
                                     for f in ("C>A", "C>G", "C>T")])
            r["S_" + tag] = float(c @ L)
        rows.append(r)
    D = pd.DataFrame(rows)
    D["log10_theta"] = np.log10(D.theta)
    return D


def gc_fits(V, seed=7):
    """Slopes on theta, and the standardized/raw slope ratios.

    PRIMARY: PGLS on the dated tree with Pagel's lambda by ML, over the genomes whose
    species is a tip of it (column tree_species). The ratio's interval is a delete-one
    jackknife over genomes, each response refitted at its full-sample lambda: genomes
    cannot be resampled with replacement under a tree (a repeated tip makes the
    covariance singular), and the jackknife keeps the comparison paired.
    SECONDARY, for comparison: OLS with taxonomic-group fixed effects over every genome,
    in the tree or not, with the ratio bootstrapped over genomes."""
    rows = []
    T = V[V.tree_species.notna()].reset_index(drop=True)
    C = phylo.covariance(T.tree_species, cfg.TREE)
    x = T.log10_theta.values
    fit = {}
    for y in ("log10_ratio_gc", "S_raw", "S_std", "G_raw", "G_std"):
        f = fit[y] = phylo.pgls(T[y].values, x, C)
        rows.append(dict(response=y, method="PGLS", n=len(T), slope=f.b[1], se=f.se[1], p=f.p[1],
                         intercept=f.b[0], lam=f.lam))
    for stat in ("S", "G"):
        def ratio(k):
            return (phylo.pgls(T[stat + "_std"].values[k], x[k], C[np.ix_(k, k)], lam=fit[stat + "_std"].lam).b[1]
                    / phylo.pgls(T[stat + "_raw"].values[k], x[k], C[np.ix_(k, k)], lam=fit[stat + "_raw"].lam).b[1])
        n = len(T)
        full = fit[stat + "_std"].b[1] / fit[stat + "_raw"].b[1]
        jk = np.array([ratio(np.delete(np.arange(n), i)) for i in range(n)])
        se = np.sqrt((n - 1) / n * ((jk - jk.mean()) ** 2).sum())
        rows.append(dict(response=stat + ": standardized / raw slope", method="PGLS", n=n, slope=full, se=se,
                         ci_lo=full - 1.96 * se, ci_hi=full + 1.96 * se))
    x, g = V.log10_theta.values, V.group.values
    tag = " (OLS, group fixed effects)"
    for y in ("log10_ratio_gc", "S_raw", "S_std", "G_raw", "G_std"):
        b, se, p = fe_fit(x, V[y].values, g)
        rows.append(dict(response=y + tag, method="OLS+FE", n=len(V), slope=b, se=se, p=p))
    for stat in ("S", "G"):
        def ratio(D):
            return (fe_fit(D.log10_theta.values, D[stat + "_std"].values, D.group.values)[0]
                    / fe_fit(D.log10_theta.values, D[stat + "_raw"].values, D.group.values)[0])
        rng = np.random.default_rng(seed)
        bs = []
        for _ in range(N_BOOT_GENOMES):
            D = V.iloc[rng.integers(0, len(V), len(V))]
            if D.group.nunique() == V.group.nunique():
                bs.append(ratio(D))
        rows.append(dict(response=stat + ": standardized / raw slope" + tag, method="OLS+FE", n=len(V), slope=ratio(V),
                         ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
    return pd.DataFrame(rows)


def rt_simulation(d_decade, seed=7):
    """Late/early class contrast in human, and the fold change of each class
    if a tenfold increase in theta multiplied the early third's diversity by 10^d_decade."""
    z = np.load(io.need("hprc", "rt_bin_counts.npz"))
    TB, HB, SB, tri32 = z["targets"].astype(float), z["H"], z["stratum"], list(z["triplets"])
    chan = [(t, t[1] + ">" + a) for t in tri32 for a in B]
    real = np.array([t[1] != a for t in tri32 for a in B])
    cls, A = class_matrix([c for c, k in zip(chan, real) if k])
    M = np.zeros((128, len(cls)))
    M[real] = A
    hum = np.repeat(io.hg38_triplets().reindex(tri32).values, 4)
    idx = [np.where(SB == s)[0] for s in (0, 1, 2)]
    f = np.array([1.0, 10 ** (d_decade / 2), 10 ** d_decade])

    def stat(ws):
        sh, tot = [], []
        for w, ii in zip(ws, idx):
            Hs = w @ HB[ii]
            v = (Hs / np.repeat(w @ TB[ii], 4) * hum) @ M
            sh.append(v / v.sum())
            tot.append(Hs.sum())
        sh, tot = np.array(sh), np.array(tot)
        base = (sh * tot[:, None]).sum(0) / tot.sum()
        shifted = (sh * (tot * f)[:, None]).sum(0) / (tot * f).sum()
        return np.concatenate([np.log2(sh[0] / sh[2]), np.log2(shifted / base)])

    k = len(cls)
    pt = stat([np.ones(len(ii)) for ii in idx])
    rng = np.random.default_rng(seed)
    bs = np.array([stat([np.bincount(rng.integers(0, len(ii), len(ii)), minlength=len(ii)).astype(float)
                         for ii in idx]) for _ in range(N_BOOT_BINS)])
    se = bs.std(0, ddof=1)
    p = 2 * norm.sf(np.abs(pt / se))
    return pd.DataFrame(dict(cls=cls, log2_late_early=pt[:k], late_early_se=se[:k], late_early_q=phylo.bh(p[:k]),
                             sim_log2fc=pt[k:], sim_se=se[k:], sim_p=p[k:], sim_q=phylo.bh(p[k:])))


def observed_per_decade():
    """Observed log2 fold change of each class over a tenfold increase in theta centered on the
    panel median, from the 52-class PGLS fits."""
    T = pd.read_csv(cfg.out("theta_pgls.csv"))
    T = T[(T.spectrum == "c52") & (T.group == "All species") & (T.subset == "all")].set_index("cls")
    xm = np.median(pd.read_csv(cfg.out("spectra.csv")).log10_theta)
    return np.log2((T.intercept + T.slope * (xm + 0.5)) / (T.intercept + T.slope * (xm - 0.5)))


if __name__ == "__main__":
    D = gc_genomes()
    D.to_csv(cfg.out("linked_selection_gc_genomes.csv"), index=False)
    V = D[D.group.isin(VERTEBRATE) & (D.theta >= cfg.THETA_MIN) & ~D.restricted].dropna(subset=["S_raw", "S_std"]).reset_index(drop=True)
    F = gc_fits(V)
    F.to_csv(cfg.out("linked_selection_gc_fits.csv"), index=False)
    print("%d vertebrate genomes at theta >= %.0e (of %d genomes with regional data; %d under a data-use restriction left out)"
          % (len(V), cfg.THETA_MIN, len(D), int(D.restricted.sum())))
    print(F.to_string(index=False, float_format=lambda v: "%.3g" % v))

    d = F.slope[F.response == "log10_ratio_gc"].iloc[0]
    R = rt_simulation(d)
    R["obs_log2fc"] = observed_per_decade().reindex(R.cls).values
    R.to_csv(cfg.out("linked_selection_rt_simulation.csv"), index=False)
    print("\nearly-replicating diversity cut 10^%.3f-fold per tenfold increase in theta" % d)
    print("simulated: %d of 52 classes at q < 0.05; largest change %.1f%% per tenfold increase (observed: up to %.0f%%)"
          % ((R.sim_q < 0.05).sum(), 100 * (2 ** R.sim_log2fc.abs().max() - 1), 100 * (2 ** R.obs_log2fc.abs().max() - 1)))
    print("correlation of simulated with observed class pattern: r = %+.2f; SD ratio %.3f"
          % (np.corrcoef(R.sim_log2fc, R.obs_log2fc)[0, 1], R.sim_log2fc.std() / R.obs_log2fc.std()))
