"""Logistic model of boundary-SNV rate against tract length k = n + m:

    log rate(k) = b + A / (1 + exp(-s (k - h)))

b baseline (short tracts), A rise to the plateau, h midpoint, s steepness. Fitted by
Poisson maximum likelihood on counts pooled per k with log(targets) as offset.
Uncertainty is from resampling (n, m) cells: rates differ several-fold among the cells
pooled at one k, so cell-to-cell heterogeneity, not counting noise, sets the error.
"""
import zlib
import numpy as np
from scipy.optimize import minimize
import config as cfg

KLO, KHI = cfg.LOGISTIC_K
KK = np.arange(KLO, KHI + 1)
L10 = np.log(10)


def fit(k, y, targets, start=None):
    """Returns (b, A, s, h) in natural-log units, or None. Needs >= 8 k-bins."""
    if len(k) < 8:
        return None
    off = np.log(targets)

    def nll(p):
        b, A, s, h = p
        if s <= 0 or A <= 0 or not (KLO <= h <= KHI + 4):
            return 1e12
        eta = b + A / (1.0 + np.exp(-np.clip(s * (k - h), -40, 40)))
        return float(np.sum(np.exp(np.clip(eta + off, -60, 60)) - y * (eta + off)))

    if start is not None:
        r = minimize(nll, start, method="Nelder-Mead", options=dict(maxiter=8000, xatol=1e-7, fatol=1e-7))
        return None if r.fun >= 1e11 else r.x
    lo = np.log((y[:2].sum() + .5) / targets[:2].sum())
    hi = np.log((y[-3:].sum() + .5) / targets[-3:].sum())
    best = None
    for s0 in (.5, .9, 1.5):
        for h0 in (8., 10., 12.):
            r = minimize(nll, [lo, max(hi - lo, .1), s0, h0], method="Nelder-Mead",
                         options=dict(maxiter=20000, xatol=1e-9, fatol=1e-9))
            if best is None or r.fun < best.fun:
                best = r
    return None if best.fun >= 1e11 else best.x


def cells(d, a=None):
    """Per-cell arrays (k index, own targets, numerator, denominator) for m >= 2 cells
    with KLO <= k <= KHI. With normalization factors `a`, numerator and denominator are
    observed x a and targets x a: per k, a mean of cell rates weighted by human targets."""
    k = (d.n.fillna(0) + d.m.fillna(0)).values.astype(int)
    sel = (d.category == "homopolymer").values & (d.m.values >= 2) & (k >= KLO) & (k <= KHI)
    T = d.targets.values.astype(float)
    O = d.observed.values.astype(float)
    a = np.ones(len(d)) if a is None else a
    return k[sel] - KLO, T[sel], (O * a)[sel], (T * a)[sel]


def pool(ki, own_t, num, den):
    ot = np.bincount(ki, weights=own_t, minlength=len(KK))
    nm = np.bincount(ki, weights=num, minlength=len(KK))
    dn = np.bincount(ki, weights=den, minlength=len(KK))
    m = (ot >= cfg.LOGISTIC_MIN_TARGETS) & (dn > 0)
    return KK[m] * 1.0, nm[m], dn[m]


def fit_genome(name, ki, own_t, num, den, nboot=cfg.N_BOOT):
    """Point estimate and cell-bootstrap SEs. A is returned in log10 units; rate_lo and
    rate_hi are the fitted rates at the two ends of the curve."""
    p = fit(*pool(ki, own_t, num, den))
    if p is None:
        return dict(biosample=name, nboot=0)
    b, A, s, h = p
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    B = []
    for _ in range(nboot):
        ii = rng.integers(0, len(ki), len(ki))
        r = fit(*pool(ki[ii], own_t[ii], num[ii], den[ii]), start=p)
        if r is not None and r[1] > 0:
            B.append(r)
    B = np.array(B) if B else np.zeros((0, 4))
    row = dict(biosample=name, nboot=len(B), b=b, A=A / L10, s=s, h=h,
               rate_lo=float(np.exp(b)), rate_hi=float(np.exp(b + A)))
    if len(B) >= 20:
        row.update(A_se=np.std(B[:, 1] / L10, ddof=1), s_se=np.std(B[:, 2], ddof=1),
                   h_se=np.std(B[:, 3], ddof=1), b_se=np.std(B[:, 0], ddof=1),
                   rate_lo_se=np.std(np.exp(B[:, 0]), ddof=1),
                   rate_hi_se=np.std(np.exp(B[:, 0] + B[:, 1]), ddof=1))
    return row


def curve(k, b, A, s, h):
    """log10 rate at tract length k, for parameters as stored (b natural log, A log10)."""
    return b / L10 + A / (1.0 + np.exp(-s * (np.asarray(k, float) - h)))
