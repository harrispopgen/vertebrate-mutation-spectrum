"""Do the phylogenetic results depend on the branch lengths?

Every fit in the paper uses the TimeTree-dated chronogram. Dating is incomplete (some
node ages are interpolated), so the main regressions are repeated with Grafen branch
lengths on the same topology, which use no dates at all. This script only compares two
finished runs; make the second one first:

    VMS_TREE=grafen VMS_OUT=results_grafen bash run_all.sh      # or the analysis steps alone
    python analysis/tree_robustness.py results_grafen

For each family of tests it reports how many are significant under each tree, how many
under both, sign agreement, the correlation of effect sizes, and the median Pagel's
lambda. Not part of run_all.sh because it needs the second run.

Output: results/tree_robustness.csv
"""
import _path  # noqa: F401
import os
import sys
import numpy as np
import pandas as pd
import config as cfg

OTHER = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(cfg.ROOT, "results_grafen"))
A = lambda f: pd.read_csv(cfg.out(f))                                      # noqa: E731
B = lambda f: pd.read_csv(os.path.join(OTHER, f))                          # noqa: E731
rows = []


def family(name, a, b, key, eff, q, lam=None):
    """One family of tests present in both runs, matched on `key`."""
    m = a.merge(b, on=key, suffixes=("_dated", "_grafen"))
    assert len(m) == len(a) == len(b), name
    ea, eb = m[eff + "_dated"], m[eff + "_grafen"]
    sa, sb = m[q + "_dated"] < 0.05, m[q + "_grafen"] < 0.05
    rows.append(dict(tests=name, n_tests=len(m), sig_dated=int(sa.sum()), sig_grafen=int(sb.sum()), sig_both=int((sa & sb).sum()),
                     same_sign=int((np.sign(ea) == np.sign(eb)).sum()), same_sign_among_sig_either=int(((np.sign(ea) == np.sign(eb)) & (sa | sb)).sum()),
                     sig_either=int((sa | sb).sum()), effect_r=float(np.corrcoef(ea, eb)[0, 1]),
                     median_effect_ratio_grafen_over_dated=float(np.median((eb / ea)[sa & sb])) if (sa & sb).any() else np.nan,
                     median_lambda_dated=float(m[lam + "_dated"].median()) if lam else np.nan,
                     median_lambda_grafen=float(m[lam + "_grafen"].median()) if lam else np.nan))


def single(name, a, b, coef, se, p, lam):
    rows.append(dict(tests=name, n_tests=1, effect_dated=a[coef], se_dated=a[se], p_dated=a[p], effect_grafen=b[coef],
                     se_grafen=b[se], p_grafen=b[p], median_lambda_dated=a[lam], median_lambda_grafen=b[lam]))


sel = lambda T, spec, grp=None: T[(T.spectrum == spec) & (T.subset == "all") & ((T.group == grp) if grp else (T.group != "All species"))]   # noqa: E731
Ta, Tb = A("theta_pgls.csv"), B("theta_pgls.csv")
family("share ~ theta, 52 classes, all species", sel(Ta, "c52", "All species"), sel(Tb, "c52", "All species"), ["cls"], "slope", "q", "lam")
family("share ~ theta, 60 parts, all species", sel(Ta, "c60", "All species"), sel(Tb, "c60", "All species"), ["cls"], "slope", "q", "lam")
family("share ~ theta, 52 classes, within orders", sel(Ta, "c52"), sel(Tb, "c52"), ["group", "cls"], "slope", "q", "lam")
La, Lb = A("lh_trait_sets.csv"), B("lh_trait_sets.csv")
for ts, term in (("mass", "mass"), ("mass+maturity", "mass"), ("mass+maturity", "maturity")):
    family("share ~ theta + %s: %s term" % (ts.replace("+", " + "), term), La[La.trait_set == ts], Lb[Lb.trait_set == ts],
           ["cls"], term + "_b", term + "_q", "thetaT_lam")
Ma, Mb = A("maturity_by_class.csv"), B("maturity_by_class.csv")
for s in Ma["set"].unique():
    family("maturity term within %s" % s, Ma[Ma["set"] == s], Mb[Mb["set"] == s], ["cls"], "b", "q", "lam")
Sa, Sb = A("slippage_vs_theta.csv").set_index("test"), B("slippage_vs_theta.csv").set_index("test")
for t in ("A ~ theta", "h ~ theta", "s ~ theta", "k90 ~ theta", "h ~ theta + theta^2 + A: A term"):
    single(t, Sa.loc[t], Sb.loc[t], "slope", "se", "p", "lam")
Oa, Ob = A("slippage_vs_theta_orders.csv"), B("slippage_vs_theta_orders.csv")
for par in ("A", "h"):
    family("%s ~ theta within orders" % par, Oa[Oa.parameter == par], Ob[Ob.parameter == par], ["order"], "slope", "p", "lam")
Qa, Qb = A("slippage_curvature.csv").set_index(["model", "term"]), B("slippage_curvature.csv").set_index(["model", "term"])
for k in (("A ~ theta + theta^2", "theta^2"), ("A ~ theta + theta^2 + adult_mass_g", "adult_mass_g")):
    single("%s: %s term" % k, Qa.loc[k], Qb.loc[k], "coef", "se", "p", "lam")
T = pd.DataFrame(rows)
T.to_csv(cfg.out("tree_robustness.csv"), index=False)
pd.set_option("display.width", 250)
print(T.dropna(axis=1, how="all").to_string(index=False, float_format=lambda v: "%.3g" % v))
