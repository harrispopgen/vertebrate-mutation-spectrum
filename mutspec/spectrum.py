"""From count tables to composition-corrected ('humanized') spectra.

A raw share of SNVs confounds mutation rate with how common each context is in the
genome. Every count is therefore converted to a rate over its own targets and
multiplied by the number of the same targets in the human genome, so all spectra are
expressed on one composition:

    weight(row) = observed(row) x a(row),     a = human targets / own targets

Two levels of correction:
  triplet   a = hg38 triplet count / own triplet count, for every row.
  cell      the same for baseline rows; for homopolymer rows the targets are those of
            the (n, m) cell, so a genome's own tract-length distribution cannot move
            its boundary-SNV shares. Used wherever long boundary SNVs are separated out.
"""
import numpy as np
import pandas as pd
import config as cfg
from .classes import het_class
from .io import CELL, triplet_targets


def triplet_factors(d, hum):
    tg = triplet_targets(d)
    if set(tg.index) != set(hum.index):
        raise ValueError("triplet set differs from the human reference table")
    return hum.reindex(d.triplet).values / tg.reindex(d.triplet).values


_MIRROR = {}


def _mirror_channel(hc):
    """channel -> the other channel of its unpolarized class (itself if self-mirror)."""
    if not _MIRROR:
        by = {}
        for t, mt in set(zip(hc.index.get_level_values(0), hc.index.get_level_values(1))):
            by.setdefault(het_class(t, mt), []).append((t, mt))
        for l in by.values():
            assert len(l) in (1, 2)
            _MIRROR[l[0]] = l[-1]
            _MIRROR[l[-1]] = l[0]
    return _MIRROR


def _kbin(k):
    for i, (lo, hi) in enumerate(cfg.K_BINS):
        if lo <= k <= hi:
            return i
    raise ValueError(k)


def cell_factors(d, hum, hc, diag=None):
    """Per-row factor a with homopolymer rows corrected at the (n, m) cell level.

    THE UNIT IS THE MIRROR PAIR. An X^n Y^m -> X^(n+1) Y^(m-1) event read from the other
    haplotype is a Y -> X... event in cell (m - 1, n + 1) of the mirror channel, and
    which is recorded depends only on which haplotype was the reference. The two cells
    hold near-equal events over unequal targets, so rate and human targets are taken
    over the pair: a = (H1 + H2) / (T1 + T2). Pairs share k and class.

    SPARSE PAIRS ARE POOLED. A pair with fewer than cfg.CELL_MIN_TARGETS own targets is
    pooled with the other sparse pairs of its class and k-bin; a pool still too small
    falls back to all sparse pairs of the class on its side of k = cfg.K_LONG.
    """
    mir = _mirror_channel(hc)
    a = pd.Series(triplet_factors(d, hum), index=d.index)
    hp = d[d.category == "homopolymer"]
    own = hp.set_index(CELL).groupby(level=CELL)[["targets", "observed"]].sum()
    allc = own.index.union(hc.index)
    T = own.targets.reindex(allc).fillna(0.0).astype(float)
    O = own.observed.reindex(allc).fillna(0.0).astype(float)
    H = hc.reindex(allc).fillna(0.0)
    cells = list(allc)
    pair = [min(c, mir[(c[0], c[1])] + (c[3] - 1, c[2] + 1)) for c in cells]
    k = np.array([c[2] + c[3] for c in cells], int)
    U = pd.DataFrame(dict(pair=pair, T=T.values, H=H.values, O=O.values,
                          cls=[het_class(c[0], c[1]) for c in cells],
                          side=(k >= cfg.K_LONG).astype(int), kb=[_kbin(x) for x in k]))
    P = U.groupby("pair").agg(T=("T", "sum"), H=("H", "sum"), cls=("cls", "first"),
                              side=("side", "first"), kb=("kb", "first"))
    fac = pd.Series(np.nan, index=P.index)
    dense = (P["T"] >= cfg.CELL_MIN_TARGETS).values
    fac[dense] = (P.H[dense] / P["T"][dense]).values
    pooled = lost = 0.0
    for _, g in P[~dense].groupby(["cls", "side"]):
        rest = []
        for _, gg in g.groupby("kb"):
            if gg["T"].sum() >= cfg.CELL_MIN_TARGETS:
                fac[gg.index] = gg["H"].sum() / gg["T"].sum()
                pooled += gg["H"].sum()
            else:
                rest.append(gg)
        if rest:
            gg = pd.concat(rest)
            if gg["T"].sum() > 0:
                fac[gg.index] = gg["H"].sum() / gg["T"].sum()
                pooled += gg["H"].sum()
            else:
                lost += gg["H"].sum()
    cfac = pd.Series(fac.fillna(0.0).reindex(pair).values, index=allc)
    a.loc[hp.index] = cfac.reindex(pd.MultiIndex.from_frame(hp[CELL])).values
    if a.isna().any():
        raise ValueError("row without a normalization factor")
    if diag is not None:
        diag.update(pooled_frac=pooled / H.sum(), lost_frac=lost / H.sum())
    return a.values


def row_classes(d):
    return np.array([het_class(t, mt) for t, mt in zip(d.triplet, d.mutation_type)])


def is_long(d):
    k = (d.n.fillna(0) + d.m.fillna(0)).values
    return (d.category == "homopolymer").values & (k >= cfg.K_LONG)


def shares(d, a, split_long=False, drop_long=False):
    """Humanized shares of the 52 classes (Series indexed by class label).

    split_long: the 8 boundary classes are each split into '<class>|long' (boundary SNVs
    in tracts of k >= cfg.K_LONG) and the remainder, giving 60 parts.
    drop_long: long boundary SNVs are removed before normalizing."""
    w = d.observed.values.astype(float) * a
    cls = row_classes(d)
    lg = is_long(d)
    if drop_long:
        w, cls = w[~lg], cls[~lg]
    elif split_long:
        cls = np.where(lg, np.char.add(cls.astype(str), "|long"), cls)
    s = pd.Series(w).groupby(cls).sum()
    return s / s.sum()


def subsample(d, n, rng):
    """Multivariate hypergeometric draw of n SNVs across the rows of a count table.
    Targets are left unchanged."""
    out = d.copy()
    out["observed"] = rng.multivariate_hypergeometric(d.observed.values.astype(np.int64), n)
    return out


def clr(p):
    lp = np.log(np.asarray(p, float))
    return lp - lp.mean(axis=-1, keepdims=True)
