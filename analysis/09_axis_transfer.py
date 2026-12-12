"""Are the theta, body-mass and maturity effects on the spectrum vertebrate-wide?

Each vertebrate class (and each order with >= 10 species) is held out in turn. The
effect of the tested trait on every mutation class is estimated from the remaining
species and turned into one axis: weights w = t / sd(share). Each held-out species is
scored by projecting its spectrum on w, and the score is regressed on the trait within
the held-out group (PGLS, same covariates). If the effect were the same inside the
group, the slope would equal E = sum (b^2 - se^2) / (se sd), the axis's own slope with
the estimation noise in b removed. transfer = within-group slope / E: 1 is full
replication, 0 none. `power` is the chance of a one-sided p < 0.05 at transfer = 1,
which separates informative nulls from underpowered ones.

Models: theta (share ~ theta), mass (~ theta + mass), maturity (~ theta + mass +
maturity), and theta|LH (the theta term of the last). Classes and orders are combined
by DerSimonian-Laird random-effects meta-analysis.

Options: --spec c52 (default) | c60 | c52nolong     spectrum (see 02_spectra.py)
         --fish-mass      fill fish body mass from FishBase length-weight estimates
         --within-class   build each order's axis from the other orders of its class only

Output: results/axis_transfer[_<options>]_{classes,orders,meta}.csv
"""
import _path  # noqa: F401
import argparse
import numpy as np
import pandas as pd
from scipy.stats import t as tdist, norm, chi2
import config as cfg
from mutspec import phylo, lh_models as lh

ap = argparse.ArgumentParser()
ap.add_argument("--spec", default="c52", choices=["c52", "c60", "c52nolong"])
ap.add_argument("--fish-mass", action="store_true")
ap.add_argument("--within-class", action="store_true")
ap.add_argument("--min-n", type=int, default=10)
a = ap.parse_args()
OUT = cfg.out("axis_transfer" + ("" if a.spec == "c52" else "_" + a.spec)
              + ("_fishmass" if a.fish_mass else "") + ("_withinclass" if a.within_class else ""))
MODELS = {"theta": (["log10_theta"], 0), "mass": (["log10_theta", "lm"], 1),
          "maturity": (["log10_theta", "lm", "lf"], 2), "theta|LH": (["log10_theta", "lm", "lf"], 0)}


def axis(Y, X, C, j, lam=None):
    """Weights and the noise-corrected expected slope from the reference species. `lam`
    fixes one lambda per class (order hold-outs reuse the all-species estimates)."""
    fits = [lh.gls(Y[:, c], X, C) if lam is None else phylo.gls(Y[:, c], X, C, lam=lam[c])
            for c in range(Y.shape[1])]
    b = np.array([f.b[j + 1] for f in fits])
    se = np.array([f.se[j + 1] for f in fits])
    sd = Y.std(0, ddof=1)
    return b / se / sd, np.sum((b ** 2 - se ** 2) / (se * sd))


def meta(est, se):
    est, se = np.asarray(est), np.asarray(se)
    w = 1 / se ** 2
    m0 = np.sum(w * est) / w.sum()
    Q, k = np.sum(w * (est - m0) ** 2), len(est)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - np.sum(w ** 2) / w.sum())) if k > 1 else 0.0
    wr = 1 / (se ** 2 + tau2)
    m, sm = np.sum(wr * est) / wr.sum(), np.sqrt(1 / wr.sum())
    return dict(k=k, mean=m, se=sm, p=2 * norm.sf(abs(m / sm)), Q=Q,
                pQ=chi2.sf(Q, k - 1) if k > 1 else np.nan,
                I2=max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0, tau=np.sqrt(tau2))


D, cols = lh.frame(fish_mass=a.fish_mass, spec=a.spec)
C0 = phylo.covariance(D.species, cfg.TREE)
crow, orow, mrow = [], [], []
for mname, (pred, j) in MODELS.items():
    keep = np.where(D[pred].notna().all(1))[0]
    g = D.iloc[keep].reset_index(drop=True)
    C, Y = C0[np.ix_(keep, keep)], g[cols].values
    X = np.column_stack([np.ones(len(g))] + [g[p].values for p in pred])
    lam_all = np.array([lh.gls(Y[:, c], X, C).lam for c in range(Y.shape[1])])
    print("\n== %s: n %d" % (mname, len(g)), flush=True)

    def test(m_in, lam, level, grp, unit):
        m_out = ~m_in
        if level == "order" and a.within_class:
            m_out = m_out & (g.grp == grp).values
        ii, oo = np.where(m_in)[0], np.where(m_out)[0]
        if len(ii) < a.min_n or np.std(X[ii, j + 1]) < 1e-9:
            return None
        w, E = axis(Y[oo], X[oo], C[np.ix_(oo, oo)], j, lam)
        f = lh.gls(Y[ii] @ w, X[ii], C[np.ix_(ii, ii)])
        b, se, df = f.b[j + 1], f.se[j + 1], f.df
        tc = tdist.ppf(0.975, df)
        return dict(model=mname, level=level, grp=grp, unit=unit, n=len(ii),
                    trait_sd=np.std(X[ii, j + 1], ddof=1), lam_within=f.lam, beta=b, se=se,
                    p=f.p[j + 1], E=E, transfer=b / E, tr_se=se / E, tr_lo=(b - tc * se) / E,
                    tr_hi=(b + tc * se) / E, p_vs1=2 * tdist.sf(abs((b - E) / se), df),
                    power=tdist.sf(tdist.ppf(0.95, df) - E / se, df))

    def show(r, ind=""):
        print("  %s%-18s n %3d  transfer %5.2f [%5.2f, %5.2f]  p %.2g  p(vs 1) %.2g  power %.2f"
              % (ind, r["unit"], r["n"], r["transfer"], r["tr_lo"], r["tr_hi"], r["p"], r["p_vs1"], r["power"]),
              flush=True)

    for grp in lh.CLASSES:
        r = test((g.grp == grp).values, None, "class", grp, grp)
        if r:
            crow.append(r)
            show(r)
        orders = g[g.grp == grp].order.value_counts()
        if a.within_class and (orders >= a.min_n).sum() < 2:
            continue
        for o in orders[orders >= a.min_n].index:
            r = test((g.order == o).values, lam_all, "order", grp, o)
            if r:
                orow.append(r)
                show(r, "    ")
    Cc = pd.DataFrame([r for r in crow if r["model"] == mname])
    mrow.append(dict(model=mname, over="classes", within="all", **meta(Cc.transfer, Cc.tr_se)))
    Oo = pd.DataFrame([r for r in orow if r["model"] == mname])
    if len(Oo):
        mrow.append(dict(model=mname, over="orders", within="all", **meta(Oo.transfer, Oo.tr_se)))
        for grp, s in Oo.groupby("grp"):
            if len(s) >= 2:
                mrow.append(dict(model=mname, over="orders", within=grp, **meta(s.transfer, s.tr_se)))
pd.DataFrame(crow).to_csv(OUT + "_classes.csv", index=False)
pd.DataFrame(orow).to_csv(OUT + "_orders.csv", index=False)
M = pd.DataFrame(mrow)
M.to_csv(OUT + "_meta.csv", index=False)
print("\n" + M.round(3).to_string(index=False))
