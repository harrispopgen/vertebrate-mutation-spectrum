"""Is the body-mass axis a mass effect, or something that travels with mass?

All models are per class, share ~ theta + mass (+ ...), on species with a measured
adult mass (cfg.TREE tree, Pagel's lambda by ML).

A. WITHIN ORDERS. Genome architecture differs sharply between clades, so a between-
   clade contrast could pass for a mass effect. (i) Order fixed effects. (ii) For each
   order with >= 8 species and SD(log10 mass) >= 0.3: its 52 within-order mass slopes
   against the slopes fitted on all other orders. (iii) A one-degree-of-freedom test:
   each species' z-scored shares projected on the leave-one-order-out mass t-vector,
   score ~ theta + mass within the order, orders combined by inverse-variance weights.
B. GENOME COMPOSITION. GC content and CpG observed/expected (from the triplet targets:
   GC = N_C / L, o/e = 2 L N_CG / N_C^2) and, on the genomes scanned, regional GC
   heterogeneity and CpG-island share, added as covariates.
C. WHICH 'SLOW LIFE'? Generation length (mammals: COMBINE reported; birds: from Bird et
   al. 2020 survival and age at first breeding) against mass, as variance explained
   beyond theta and beyond the other trait, and with a composite score whose weights
   come from species outside the test set. Residual basal metabolic rate (allometry
   fitted by PGLS, class-specific intercepts) added to score ~ theta + mass.

Output: results/lh_mass_order_fe.csv, lh_mass_within_orders.csv, lh_mass_within_orders_meta.csv,
        lh_mass_gc_covariates.csv, lh_generation_bmr.csv
"""
import _path  # noqa: F401
import os
import numpy as np
import pandas as pd
from scipy.stats import norm
import config as cfg
from mutspec import io, phylo, traits
from mutspec.traits import zscore

S0 = pd.read_csv(cfg.out("spectra.csv"))
cols = [c for c in S0.columns if c.startswith("c52|")]
cls = [c[4:] for c in cols]
T0 = traits.load(S0.species)
S0["grp"] = traits.groups(S0)
C0 = phylo.covariance(S0.species, cfg.TREE)


def fit(y, X, C):
    return phylo.gls(y, X, C, xatol=1e-3)


def sub(ii):
    return C0[np.ix_(ii, ii)]


def mass_t(ii):
    """Unit-length vector of mass-given-theta t statistics over the 52 classes."""
    X = np.column_stack([np.ones(len(ii)), S0.log10_theta.values[ii], T0.mass.values[ii]])
    t = np.array([fit(S0[c].values[ii], X, sub(ii)).t[2] for c in cols])
    return t / np.linalg.norm(t)


# ------------------------------------------------------------ A: within orders
mi = np.where(np.isfinite(T0.mass.values))[0]
S, m, th, C = S0.iloc[mi].reset_index(drop=True), T0.mass.values[mi], S0.log10_theta.values[mi], sub(mi)
Y = S[cols].values
Z = zscore(Y)
one = np.ones(len(S))
vc = S.order.value_counts()
dums = np.column_stack([(S.order == o).values.astype(float) for o in vc.index[1:]])
rows = []
for j, lab in enumerate(cls):
    f, g = fit(Y[:, j], np.column_stack([one, th, m]), C), fit(Y[:, j], np.column_stack([one, th, m, dums]), C)
    rows.append(dict(cls=lab, mass_b=f.b[2], mass_t=f.t[2], mass_p=f.p[2], lam=f.lam,
                     massFE_b=g.b[2], massFE_t=g.t[2], massFE_p=g.p[2], lamFE=g.lam, thetaFE_b=g.b[1], thetaFE_p=g.p[1]))
A = pd.DataFrame(rows)
for c in ("mass_p", "massFE_p", "thetaFE_p"):
    A[c[:-2] + "_q"] = phylo.bh(A[c].values)
A.to_csv(cfg.out("lh_mass_order_fe.csv"), index=False)
sig = A.mass_q < 0.05
print("A  %d species with mass. mass|theta significant in %d/52 classes; with %d order fixed effects %d/52; "
      "sign kept in %d/%d; slope r %.3f" % (len(S), sig.sum(), dums.shape[1], (A.massFE_q < .05).sum(),
                                            (sig & (np.sign(A.mass_b) == np.sign(A.massFE_b))).sum(), sig.sum(),
                                            np.corrcoef(A.mass_b, A.massFE_b)[0, 1]), flush=True)
O = []
for o in [o for o, k in vc.items() if k >= 8 and np.std(m[S.order == o]) >= 0.3]:
    io_, ix = np.where(S.order == o)[0], np.where(S.order != o)[0]
    Cx, Co = C[np.ix_(ix, ix)], C[np.ix_(io_, io_)]
    Xx, Xo = np.column_stack([one[ix], th[ix], m[ix]]), np.column_stack([one[io_], th[io_], m[io_]])
    ref = [fit(Z[ix, j], Xx, Cx) for j in range(len(cls))]
    ref_t, ref_b = np.array([f.t[2] for f in ref]), np.array([f.b[2] for f in ref])
    win_b = np.array([fit(Z[io_, j], Xo, Co).b[2] for j in range(len(cls))])
    f = fit(Z[io_] @ (ref_t / np.linalg.norm(ref_t)), Xo, Co)
    top = np.abs(ref_t) > 3
    O.append(dict(order=o, group=S.grp[io_[0]], n=len(io_), mass_sd=np.std(m[io_]), pattern_r=np.corrcoef(win_b, ref_b)[0, 1],
                  sign_agree=float((np.sign(win_b[top]) == np.sign(ref_b[top])).mean()), n_ref_classes=int(top.sum()),
                  score_b=f.b[2], score_se=f.se[2], score_t=f.t[2], score_p=f.p[2], lam=f.lam))
    print("   %-18s n %3d  pattern r %+.2f  sign %3.0f%%  score %+.3f +- %.3f  p %.1e"
          % (o, len(io_), O[-1]["pattern_r"], 100 * O[-1]["sign_agree"], f.b[2], f.se[2], f.p[2]), flush=True)
O = pd.DataFrame(O)
O.to_csv(cfg.out("lh_mass_within_orders.csv"), index=False)
meta = []
for lab, g in [("all", O)] + list(O.groupby("group")):
    w = 1 / g.score_se ** 2
    b, se = (w * g.score_b).sum() / w.sum(), 1 / np.sqrt(w.sum())
    meta.append(dict(group=lab, orders=len(g), n=g.n.sum(), slope=b, se=se, z=b / se, p=2 * norm.sf(abs(b / se)),
                     positive=int((g.score_b > 0).sum()), Q=(w * (g.score_b - b) ** 2).sum()))
meta = pd.DataFrame(meta)
meta.to_csv(cfg.out("lh_mass_within_orders_meta.csv"), index=False)
print(meta.to_string(index=False, float_format="%.3g"))

# -------------------------------------------------------- B: genome composition
G = []
for bs in S.biosample:
    tg = io.triplet_targets(io.read_counts(bs, "sub"))
    L, nc, ncg = tg.sum(), tg[tg.index.str[1] == "C"].sum(), tg[tg.index.str[1:] == "CG"].sum()
    G.append((nc / L, 2 * L * ncg / nc ** 2))
cov = {"gc": zscore(np.array(G)[:, 0]), "cpg_oe": zscore(np.array(G)[:, 1])}
models = [("all mass species", np.ones(len(S), bool), [[], ["gc"], ["cpg_oe"], ["gc", "cpg_oe"]])]
scan = cfg.data("reference", "genome_regional_gc.csv")
if os.path.exists(scan):
    R = pd.read_csv(scan).drop_duplicates("species").set_index("species").reindex(S.species)
    for k, c in (("gc_sd_100k", "gc_sd_100k"), ("gc_sd_1m", "gc_sd_1m"), ("cgi_frac", "cgi_frac_cpg")):
        cov[k] = ((R[c] - R[c].mean()) / R[c].std(ddof=0)).values
    models.append(("regional scan subset", np.isfinite(cov["gc_sd_1m"]),
                   [[], ["gc", "cpg_oe"], ["gc_sd_100k"], ["gc_sd_1m"], ["cgi_frac"],
                    ["gc", "cpg_oe", "gc_sd_100k", "gc_sd_1m", "cgi_frac"]]))
summ = []
for setname, mask, mods in models:
    ii = np.where(mask)[0]
    Ci, grp = C[np.ix_(ii, ii)], S.grp.values[ii]
    base = None
    for covs in mods:
        X = np.column_stack([one[ii], th[ii], m[ii]] + [cov[c][ii] for c in covs])
        F = [fit(Y[ii, j], X, Ci) for j in range(len(cls))]
        R_ = pd.DataFrame(dict(cls=cls, mass_b=[f.b[2] for f in F], mass_t=[f.t[2] for f in F],
                               mass_q=phylo.bh([f.p[2] for f in F]), theta_q=phylo.bh([f.p[1] for f in F])))
        if base is None:
            base = R_
            score = Z[ii] @ (R_.mass_t.values / np.linalg.norm(R_.mass_t.values))
        r = dict(set=setname, model="+".join(covs) or "base", n=len(ii), mass_sig=int((R_.mass_q < .05).sum()),
                 theta_sig=int((R_.theta_q < .05).sum()), slope_r=np.corrcoef(base.mass_b, R_.mass_b)[0, 1],
                 median_ratio=(R_.mass_b / base.mass_b)[base.mass_q < 0.05].median())
        for g in ("all", "mammals", "birds", "reptiles", "fish"):
            jj = np.arange(len(ii)) if g == "all" else np.where(grp == g)[0]
            if len(jj) >= 20:
                keep = np.ptp(X[jj], axis=0) > 0
                keep[0] = True
                r["score_t_" + g] = fit(score[jj], X[jj][:, keep], Ci[np.ix_(jj, jj)]).t[2]
        for k, c in enumerate(covs):
            r["median_abs_t_" + c] = np.median(np.abs([f.t[3 + k] for f in F]))
        summ.append(r)
        print("B  %-22s %-42s mass sig %2d/52  slope r %.3f  ratio %.2f  score t %+.1f"
              % (setname, r["model"], r["mass_sig"], r["slope_r"], r["median_ratio"], r["score_t_all"]), flush=True)
pd.DataFrame(summ).to_csv(cfg.out("lh_mass_gc_covariates.csv"), index=False)

# ------------------------------------- C: generation length, metabolic rate
D = pd.concat([S0[["grp"]], T0, pd.DataFrame({"theta": S0.log10_theta.values})], axis=1)
Yall = S0[cols].values
rows = []


def rss(yw, Xw):
    r = yw - Xw @ np.linalg.lstsq(Xw, yw, rcond=None)[0]
    return float(r @ r)


def joint(ii, names, label):
    """Variance explained by each trait beyond theta, and beyond theta + the other traits."""
    Ci, n = sub(ii), len(ii)
    Yz, o, t0 = zscore(Yall[ii]), np.ones(len(ii)), zscore(D.theta.values[ii])
    P = {k: zscore(D[k].values[ii]) for k in names}
    full = np.column_stack([o, t0] + [P[k] for k in names])
    M = {"null": [], "theta": [t0], "full": [t0] + [P[k] for k in names]}
    for k in names:
        M["theta+" + k] = [t0, P[k]]
        M["all-" + k] = [t0] + [P[x] for x in names if x != k]
    ssq = dict.fromkeys(M, 0.0)
    pk, pa = {k: [] for k in names}, {k: [] for k in names}
    for j in range(Yz.shape[1]):
        f = fit(Yz[:, j], full, Ci)
        Lc = np.linalg.cholesky(phylo.lam_V(Ci, f.lam))
        yw = np.linalg.solve(Lc, Yz[:, j])
        for k, cs in M.items():
            ssq[k] += rss(yw, np.linalg.solve(Lc, np.column_stack([o] + cs)))
        for i, k in enumerate(names):
            pk[k].append(f.p[2 + i])
            pa[k].append(fit(Yz[:, j], np.column_stack([o, t0, P[k]]), Ci).p[2])
    tot = ssq["null"]
    for k in names:
        rows.append(dict(test=label, n=n, trait=k, var_theta=(tot - ssq["theta"]) / tot, var_full=(tot - ssq["full"]) / tot,
                         beyond_theta=(ssq["theta"] - ssq["theta+" + k]) / tot, unique=(ssq["all-" + k] - ssq["full"]) / tot,
                         sig_given_theta=int((phylo.bh(pa[k]) < .05).sum()), sig_given_all=int((phylo.bh(pk[k]) < .05).sum())))
        print("C  %-44s n %3d  %-10s beyond theta %4.1f%%  unique %4.1f%%  classes given theta %2d, given all %2d"
              % (label, n, k, 100 * rows[-1]["beyond_theta"], 100 * rows[-1]["unique"], rows[-1]["sig_given_theta"],
                 rows[-1]["sig_given_all"]), flush=True)


def score_test(ii, w, xs, label):
    f = fit(zscore(Yall[ii]) @ w, np.column_stack([np.ones(len(ii))] + [zscore(D[c].values[ii]) for c in xs]), sub(ii))
    for i, c in enumerate(xs):
        rows.append(dict(test=label + ": score ~ " + " + ".join(xs), n=len(ii), trait=c, score_b=f.b[1 + i],
                         score_t=f.t[1 + i], score_p=f.p[1 + i]))
        print("C  %-60s %-10s t %+.2f  p %.2g" % (rows[-1]["test"], c, f.t[1 + i], f.p[1 + i]), flush=True)


def weights_excluding(ii):
    return mass_t(np.setdiff1d(np.where(np.isfinite(D.mass.values))[0], ii))


has = lambda *ks: np.isfinite(D[list(ks)].values).all(1)                          # noqa: E731
for label, mk in (("mammals", D.grp == "mammals"), ("birds", D.grp == "birds"),
                  ("mammals + birds", D.grp.isin(["mammals", "birds"]))):
    ii = np.where(mk.values & has("mass", "generation"))[0]
    joint(ii, ["mass", "generation"], label + ": mass vs generation length")
    if "+" not in label:
        joint(np.where(mk.values & has("mass", "generation", "maturity"))[0], ["mass", "generation", "maturity"],
              label + ": mass vs generation length vs maturity")
    w = weights_excluding(ii)
    for xs in (["theta", "mass"], ["theta", "generation"], ["theta", "mass", "generation"]):
        score_test(ii, w, xs, label)
kk = np.where(has("bmr", "bmr_mass", "mass"))[0]
w = weights_excluding(kk)
grp = D.grp.values[kk]
X = np.column_stack([np.ones(len(kk)), D.bmr_mass.values[kk]] + [(grp == g).astype(float) for g in ("birds", "reptiles") if (grp == g).any()])
f = fit(D.bmr.values[kk], X, sub(kk))
D["rbmr"] = np.nan
D.loc[D.index[kk], "rbmr"] = D.bmr.values[kk] - X @ f.b
print("C  residual BMR: %d species, allometric exponent %.2f" % (len(kk), f.b[1]))
score_test(kk, w, ["theta", "mass"], "BMR species")
score_test(kk, w, ["theta", "mass", "rbmr"], "BMR species")
mm = kk[grp == "mammals"]
if len(mm) >= 20:
    score_test(mm, w, ["theta", "mass", "rbmr"], "BMR mammals")
pd.DataFrame(rows).to_csv(cfg.out("lh_generation_bmr.csv"), index=False)
