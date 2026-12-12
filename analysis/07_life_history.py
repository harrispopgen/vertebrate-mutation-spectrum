"""Life history and the 52-class spectrum.

1. TRAIT SETS. For each set of log10 traits T, on the species that have them:
       y ~ theta        y ~ theta + T        y ~ T   (single traits only)
   per class (humanized share; cfg.TREE tree; Pagel's lambda by ML per model), with
   Benjamini-Hochberg q over the 52 classes within set and term. This answers both
   questions: does the theta response survive the control (theta_* vs thetaT_*), and
   does the trait shift the spectrum given theta (<trait>_*)? '<trait>_l2fc' is the
   log2 change in share per tenfold increase in the trait at the median of the other terms.
   Sets: each trait alone; mass with FishBase-estimated fish masses; mass + maturity
   (the joint model of the text); maturity + mass + longevity.
2. VARIANCE SHARES AND THE DOMINANT TRAIT AXIS, on species with mass, maturity and
   longevity. Shares and traits are z-scored; lambda is fitted once per class in the
   full model and every nested model reuses that covariance, so sums of squares are
   comparable. The fitted life-history component (theta partialled out, one common
   lambda = median over classes) is decomposed by SVD: a rank-1 reduced-rank regression.

Output: results/lh_trait_sets.csv, results/lh_trait_sets_summary.csv,
        results/lh_joint_variance.csv, results/lh_joint_summary.csv
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
from scipy.stats import f as fdist
import config as cfg
from mutspec import phylo, traits
from mutspec.traits import zscore

S = pd.read_csv(cfg.out("spectra.csv"))
cols = [c for c in S.columns if c.startswith("c52|")]
cls = [c[4:] for c in cols]
T = traits.load(S.species)
Cfull = phylo.covariance(S.species, cfg.TREE)
th = S.log10_theta.values
SETS = [(k, [k]) for k in ("maturity", "mass", "longevity", "fecundity", "offspring", "mass_fb")]
SETS += [("mass+maturity", ["mass", "maturity"]), ("maturity+mass+longevity", ["maturity", "mass", "longevity"])]

# ---------------------------------------------------------------- 1: trait sets
rows = []
for name, ks in SETS:
    Z = T[ks].values
    ii = np.where(np.isfinite(Z).all(1))[0]
    C, x, Z, one = Cfull[np.ix_(ii, ii)], th[ii], Z[ii], np.ones(len(ii))
    X1 = np.column_stack([one, x, Z])
    med = np.median(X1, axis=0)
    print("%-26s n %3d  spearman(theta, T) %s" % (name, len(ii), " ".join(
        "%+.2f" % pd.Series(x).corr(pd.Series(Z[:, j]), method="spearman") for j in range(len(ks)))), flush=True)
    for c, lab in zip(cols, cls):
        y = S[c].values[ii]
        f0 = phylo.pgls(y, x, C, xatol=1e-3)
        f1 = phylo.gls(y, X1, C, xatol=1e-3)
        r = dict(trait_set=name, n=len(ii), cls=lab, mean_share=y.mean(),
                 theta_b=f0.b[1], theta_se=f0.se[1], theta_p=f0.p[1], theta_lam=f0.lam,
                 thetaT_b=f1.b[1], thetaT_se=f1.se[1], thetaT_p=f1.p[1], thetaT_lam=f1.lam)
        base = med @ f1.b
        for j, k in enumerate(ks):
            b = f1.b[2 + j]
            r.update({k + "_b": b, k + "_se": f1.se[2 + j], k + "_p": f1.p[2 + j],
                      k + "_l2fc": np.log2((base + b / 2) / (base - b / 2))})
        if len(ks) == 1:
            f2 = phylo.pgls(y, Z, C, xatol=1e-3)
            r.update({ks[0] + "_alone_b": f2.b[1], ks[0] + "_alone_p": f2.p[1]})
        rows.append(r)
O = pd.DataFrame(rows)
for c in [c for c in O.columns if c.endswith("_p")]:
    q = c[:-2] + "_q"
    O[q] = np.nan
    for _, g in O.groupby("trait_set"):
        m = g[c].notna()
        if m.any():
            O.loc[g.index[m], q] = phylo.bh(g[c][m].values)
O.to_csv(cfg.out("lh_trait_sets.csv"), index=False)

summ = []
for name, ks in SETS:
    g = O[O.trait_set == name]
    sig0 = g.theta_q < 0.05
    ratio = (g.thetaT_b / g.theta_b)[sig0]
    r = dict(trait_set=name, n=g.n.iloc[0], theta_sig=int(sig0.sum()), thetaT_sig=int((g.thetaT_q < 0.05).sum()),
             lost=int((sig0 & (g.thetaT_q >= 0.05)).sum()),
             sign_flips=int((sig0 & (np.sign(g.thetaT_b) != np.sign(g.theta_b))).sum()),
             slope_r=np.corrcoef(g.theta_b, g.thetaT_b)[0, 1], median_ratio=ratio.median(),
             ratio_q25=ratio.quantile(.25), ratio_q75=ratio.quantile(.75))
    for k in ks:
        r[k + "_sig_given_theta"] = int((g[k + "_q"] < 0.05).sum())
        r[k + "_falling"] = int(((g[k + "_q"] < 0.05) & (g[k + "_b"] < 0)).sum())
    if len(ks) == 1:
        r["trait_alone_sig"] = int((g[ks[0] + "_alone_q"] < 0.05).sum())
    summ.append(r)
summ = pd.DataFrame(summ)
summ.to_csv(cfg.out("lh_trait_sets_summary.csv"), index=False)
pd.set_option("display.width", 250)
print(summ.to_string(index=False, float_format="%.3g"))

# ------------------------------------------- 2: variance shares, dominant axis
ks = ["mass", "maturity", "longevity"]


def rss(yw, Xw):
    r = yw - Xw @ np.linalg.lstsq(Xw, yw, rcond=None)[0]
    return float(r @ r)


ii = np.where(np.isfinite(T[ks].values).all(1))[0]
C, n, one = Cfull[np.ix_(ii, ii)], len(ii), np.ones(len(ii))
TT, t0, Y = zscore(T[ks].values[ii]), zscore(th[ii]), zscore(S[cols].values[ii])
X = {"null": one[:, None], "theta": np.column_stack([one, t0]), "theta+mass": np.column_stack([one, t0, TT[:, 0]]),
     "full": np.column_stack([one, t0, TT])}
k, df2 = len(ks), n - X["full"].shape[1]
rows = []
for j, lab in enumerate(cls):
    lam = phylo.gls(Y[:, j], X["full"], C, xatol=1e-3).lam
    Lc = np.linalg.cholesky(phylo.lam_V(C, lam))
    yw = np.linalg.solve(Lc, Y[:, j])
    s = {m: rss(yw, np.linalg.solve(Lc, Xm)) for m, Xm in X.items()}
    rows.append(dict(cls=lab, n=n, lam=lam, ss_null=s["null"], ss_theta=s["theta"], ss_theta_mass=s["theta+mass"],
                     ss_full=s["full"],
                     p_traits=fdist.sf(((s["theta"] - s["full"]) / k) / (s["full"] / df2), k, df2),
                     p_beyond_mass=fdist.sf(((s["theta+mass"] - s["full"]) / (k - 1)) / (s["full"] / df2), k - 1, df2)))
V = pd.DataFrame(rows)
V["q_traits"], V["q_beyond_mass"] = phylo.bh(V.p_traits.values), phylo.bh(V.p_beyond_mass.values)
V.to_csv(cfg.out("lh_joint_variance.csv"), index=False)

lam = float(V.lam.median())
Lc = np.linalg.cholesky(phylo.lam_V(C, lam))
Xt = np.linalg.solve(Lc, X["theta"])
P = np.eye(n) - Xt @ np.linalg.pinv(Xt)                  # partial out intercept and theta
Yr, Tr = P @ np.linalg.solve(Lc, Y), P @ np.linalg.solve(Lc, TT)
B = np.linalg.lstsq(Tr, Yr, rcond=None)[0]               # traits x classes
U, sv, Vt = np.linalg.svd(Tr @ B, full_matrices=False)
a = B @ Vt[0]
a = a / np.linalg.norm(a) * np.sign(a[0])
tot = V.ss_null.sum()
J = dict(n=n, var_theta=1 - V.ss_theta.sum() / tot, var_theta_traits=1 - V.ss_full.sum() / tot,
         traits_share_of_theta_residual=(V.ss_theta - V.ss_full).sum() / V.ss_theta.sum(),
         mass_share_of_traits=(V.ss_theta - V.ss_theta_mass).sum() / (V.ss_theta - V.ss_full).sum(),
         classes_traits_sig=int((V.q_traits < .05).sum()), classes_beyond_mass_sig=int((V.q_beyond_mass < .05).sum()),
         common_lambda=lam, rank1_share=sv[0] ** 2 / (sv ** 2).sum(),
         rank1_r_mass=np.corrcoef(Tr @ a, Tr[:, 0])[0, 1])
J.update({"loading_" + k_: v for k_, v in zip(ks, a)})
pd.DataFrame([J]).to_csv(cfg.out("lh_joint_summary.csv"), index=False)
print("\njoint model, %d species: theta alone explains %.1f%% of whitened spectrum variance, theta + traits %.1f%%"
      % (n, 100 * J["var_theta"], 100 * J["var_theta_traits"]))
print("traits explain %.1f%% of the theta-residual variance (%d/52 classes); mass alone recovers %.0f%% of it"
      % (100 * J["traits_share_of_theta_residual"], J["classes_traits_sig"], 100 * J["mass_share_of_traits"]))
print("rank-1 axis: %.0f%% of the jointly explained variance; loadings %s; r with mass %.3f"
      % (100 * J["rank1_share"], ", ".join("%s %.3f" % (k_, v) for k_, v in zip(ks, a)), J["rank1_r_mass"]))
