"""Species-pair machinery: CLR spectra with their counting noise, the chronogram and
its node ages, Felsenstein contrasts, and cluster-robust OLS."""
import sys
import numpy as np
import pandas as pd
from scipy.stats import t as tdist
import config as cfg
from . import io, phylo, spectrum as sp


def clr_and_noise(biosample, hum, kind):
    """CLR of the humanized 52-class spectrum, and the expected contribution of
    counting noise to a squared CLR distance from the true spectrum.

    A class weight is sum(observed x a) over its rows, so by the delta method
    var(log w) = sum(a^2 observed) / w^2 (1 / count when a is constant), and the CLR
    squared norm of the noise is (1 - 1/K) times the sum over classes."""
    d = io.read_counts(biosample, kind)
    a = sp.triplet_factors(d, hum)
    o = d.observed.values.astype(float)
    cls = sp.row_classes(d)
    w = pd.Series(o * a).groupby(cls).sum()
    v = pd.Series(o * a * a).groupby(cls).sum() / w ** 2
    if (w <= 0).any():
        raise ValueError("%s has an empty class" % biosample)
    return pd.Series(sp.clr(w / w.sum()), index=w.index), (1 - 1.0 / len(w)) * v.sum()


def clade_class(P):
    """Vertebrate class per panel row, for fixed effects. Species without a class in
    the assembly metadata take their order's modal class; turtles are their own group;
    jawless fish are pooled; anything else is '?'."""
    mode = P.dropna(subset=["class"]).groupby("order")["class"].agg(lambda v: v.mode().iloc[0])
    out = []
    for c, o in zip(P["class"], P.order):
        if not isinstance(c, str):
            c = "Testudines" if o == "Testudines" else mode.get(o, "?")
        out.append({"Hyperoartia": "Cyclostomata", "Myxini": "Cyclostomata", "Cladistia": "?"}.get(c, c))
    return np.array(out)


def chronogram():
    """(tree, age): the dated panel tree (prep/date_tree.py) and every node's age in Myr."""
    t = phylo.load_tree("dated")
    age = {}
    for cl in t.find_clades(order="postorder"):
        age[cl] = 0.0 if cl.is_terminal() else age[cl.clades[0]] + cl.clades[0].branch_length
    return t, age


def mrca_ages(tree, age, species):
    """Matrix of divergence times (age of the MRCA) in the order of `species`."""
    idx = {s: i for i, s in enumerate(species)}
    T = np.zeros((len(species), len(species)))
    for cl in tree.find_clades(order="preorder"):       # deeper nodes overwrite
        if cl.is_terminal():
            continue
        ii = [idx[x.name] for x in cl.get_terminals() if x.name in idx]
        T[np.ix_(ii, ii)] = age[cl]
    np.fill_diagonal(T, 0.0)
    return T


def contrasts(tree, age, X, TH, SN, labels):
    """Felsenstein's independent contrasts at every bifurcating node (postorder).

    X, TH, SN: species -> CLR vector, log10 theta, counting noise. `labels`: dict of
    name -> (species -> group); a node gets the group shared by all its tips, else
    'deep'. Per node: v = summed branch lengths (each extended by its daughter's
    reconstruction variance), u2 = |x_a - x_b|^2 / v, noise = expected u2 from counting
    alone, theta = reconstructed log10 theta at the node, dtheta = |theta_a - theta_b|.
    """
    out = []

    def comb(a, b, A):
        (xa, ta, sa, ea, aa, na, ra, ka), (xb, tb, sb, eb, ab, nb, rb, kb) = a, b
        va, vb = A - aa + ea, A - ab + eb
        v = va + vb
        c = xa - xb
        k = {n: ka[n] | kb[n] for n in ka}
        rec = dict(age=A, v=v, u2=float(c @ c) / v, noise=(sa + sb) / v,
                   theta=(vb * ta + va * tb) / v, dtheta=abs(ta - tb), ntip=na + nb,
                   kind="cherry" if na == nb == 1 else "deeper", rep=ra)
        rec.update({n: next(iter(s)) if len(s) == 1 else "deep" for n, s in k.items()})
        out.append(rec)
        return ((vb * xa + va * xb) / v, (vb * ta + va * tb) / v,
                (vb ** 2 * sa + va ** 2 * sb) / v ** 2, va * vb / v, A, na + nb, ra, k)

    def rec(cl):
        if cl.is_terminal():
            s = cl.name
            return (X[s], TH[s], SN[s], 0.0, 0.0, 1, s, {n: frozenset([m[s]]) for n, m in labels.items()})
        kids = [rec(c) for c in cl.clades]
        if len(kids) == 1:
            return kids[0]
        assert len(kids) == 2, "polytomy"
        return comb(kids[0], kids[1], age[cl])

    sys.setrecursionlimit(20000)      # the Open Tree topology is mostly long unary chains
    rec(tree.root)
    return pd.DataFrame(out)


def ols(y, X, cluster=None):
    """OLS coefficients, SEs and two-sided p. With `cluster`, CR1 cluster-robust SEs
    and a t reference on (clusters - 1) df."""
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ b
    n, k = X.shape
    XtXi = np.linalg.pinv(X.T @ X)
    if cluster is None:
        se = np.sqrt(np.diag(XtXi) * float(r @ r) / (n - k))
        return b, se, 2 * tdist.sf(np.abs(b / se), n - k)
    g = pd.factorize(cluster)[0]
    G = g.max() + 1
    meat = np.zeros((k, k))
    for j in range(G):
        u = X[g == j].T @ r[g == j]
        meat += np.outer(u, u)
    se = np.sqrt(np.diag(XtXi @ meat @ XtXi * G / (G - 1) * (n - 1) / (n - k)))
    return b, se, 2 * tdist.sf(np.abs(b / se), G - 1)


def design(Z, cols, order_fe=False):
    """[1, cols, class dummies (+ order dummies)] and the cluster labels: a node's order,
    else its class, else itself. Dummies need >= 5 contrasts; order dummies collinear
    with the class block (Testudines is both) are dropped."""
    X = [np.ones(len(Z))] + [Z[c].values.astype(float) for c in cols]
    X += [(Z.cls == c).values.astype(float) for c in sorted(Z.cls.unique())
          if c != "deep" and (Z.cls == c).sum() >= 5]
    M = np.column_stack(X)
    if order_fe:
        for c in sorted(Z.order.unique()):
            if c != "deep" and (Z.order == c).sum() >= 5:
                T = np.column_stack([M, (Z.order == c).values.astype(float)])
                if np.linalg.matrix_rank(T) > np.linalg.matrix_rank(M):
                    M = T
    clu = np.where(Z.order != "deep", Z.order,
                   np.where(Z.cls != "deep", "class:" + Z.cls, "node:" + Z.index.astype(str)))
    return M, clu
