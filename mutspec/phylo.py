"""Trees, phylogenetic covariance and generalized least squares with Pagel's lambda."""
from io import StringIO
import numpy as np
from Bio import Phylo
from scipy.optimize import minimize_scalar
from scipy.stats import t as tdist
import config as cfg


def load_tree(kind):
    """kind: 'topology' (Open Tree of Life, no branch lengths) or 'dated' (the panel
    chronogram written by prep/date_tree.py)."""
    t = Phylo.read(StringIO(open(cfg.data("tree", kind + ".nwk")).read()), "newick")
    for x in t.get_terminals():
        x.name = x.name.replace("_", " ")
    return t


def grafen(tree, rho=1.0):
    """Grafen branch lengths: node height from the number of descendant tips."""
    nt = {}
    for cl in tree.find_clades(order="postorder"):
        nt[cl] = 1 if not cl.clades else sum(nt[c] for c in cl.clades)
    rn = nt[tree.root]
    h = {cl: ((nt[cl] - 1) / (rn - 1)) ** rho for cl in nt}
    for p in tree.find_clades(order="level"):
        for c in p.clades:
            c.branch_length = max(h[p] - h[c], 1e-9)
    tree.root.branch_length = 0.0
    return tree


def vcv(tree, tips):
    """Shared root-to-MRCA path length for every pair of `tips`, in one preorder pass."""
    idx = {t: i for i, t in enumerate(tips)}
    dep = tree.depths()
    C = np.zeros((len(tips), len(tips)))
    for cl in tree.find_clades(order="preorder"):
        ii = [idx[x.name] for x in cl.get_terminals() if x.name in idx]
        if ii:
            C[np.ix_(ii, ii)] = dep[cl]
    return C


def covariance(species, kind=None):
    """Phylogenetic covariance among `species`. kind: 'dated' (the panel chronogram) or
    'grafen' (Grafen lengths on the full topology); default cfg.TREE, so one setting
    moves every fit in the analysis to the other tree."""
    kind = cfg.TREE if kind is None else kind
    t = grafen(load_tree("topology")) if kind == "grafen" else load_tree("dated")
    return vcv(t, list(species))


def lam_V(C, lam):
    V = C * lam
    np.fill_diagonal(V, np.diag(C))
    return V


class Fit(object):
    """b, se, p (two-sided t), df, lam; r = partial correlation implied by t."""

    def __init__(self, b, se, df, lam):
        self.b, self.se, self.df, self.lam = b, se, df, lam
        self.t = b / se
        self.p = 2 * tdist.sf(np.abs(self.t), df)
        self.r = self.t / np.sqrt(self.t ** 2 + df)


def _whiten(V, X, y):
    Lc = np.linalg.cholesky(V)
    return Lc, np.linalg.solve(Lc, X), np.linalg.solve(Lc, y)


def gls(y, X, C, lam=None, xatol=None):
    """GLS of y on the columns of X (include the intercept column yourself).

    lam=None estimates Pagel's lambda on [0, 1] by maximum likelihood; a number fixes
    it (1 = Brownian motion, 0 = OLS)."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    n, k = X.shape

    def parts(l):
        Lc, Xw, yw = _whiten(lam_V(C, l), X, y)
        b = np.linalg.lstsq(Xw, yw, rcond=None)[0]
        r = yw - Xw @ b
        return Lc, Xw, b, float(r @ r)

    if lam is None:
        def nll(l):
            Lc, _, _, q = parts(l)
            return 0.5 * (n * np.log(q / n) + 2 * np.log(np.diag(Lc)).sum())
        opt = {} if xatol is None else {"xatol": xatol}
        lam = minimize_scalar(nll, bounds=(0, 1), method="bounded", options=opt).x
    _, Xw, b, q = parts(lam)
    se = np.sqrt(np.diag(q / (n - k) * np.linalg.inv(Xw.T @ Xw)))
    return Fit(b, se, n - k, lam)


def pgls(y, x, C, lam=None, xatol=None):
    """y ~ 1 + x (x may be a vector or a matrix of covariates)."""
    return gls(y, np.column_stack([np.ones(len(y)), x]), C, lam, xatol)


def pagel_lambda(y, C):
    return gls(y, np.ones((len(y), 1)), C).lam


def bh(p):
    """Benjamini-Hochberg q values."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out
