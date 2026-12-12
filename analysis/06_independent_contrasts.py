"""Do spectra evolve faster at low diversity, and between sister lineages that differ
in diversity? Phylogenetically independent contrasts at every node of the chronogram.

The local rate of spectrum evolution at a node is u2 = |x_a - x_b|^2 / v (CLR spectra of
the two daughters over their summed branch lengths), minus its expected counting noise.
log10 rate is regressed on the node's reconstructed log10 theta, on |d log10 theta|
between the daughters, and on log10 v (which absorbs residual dependence of rate on
branch length). Headline fit: OLS with vertebrate-class fixed effects and standard
errors clustered by order. Variants: no fixed effects, order fixed effects, cherries
only, deeper nodes only, full or subsampled counts, with or without noise subtraction.

A second, model-free comparison splits contrasts by tertiles: 'discordant' (top third
of |d theta|) against 'concordant' (bottom third), at equal node theta; and against the
concordant low-theta contrasts, which is the comparison a pure drift model predicts
should go the other way.

Output: results/contrasts.csv (full counts), results/contrast_fits.csv,
        results/contrast_groups.csv
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
import config as cfg
from mutspec import io, pairs

P = io.panel()
hum = io.hg38_triplets()
tree, age = pairs.chronogram()
P = P.set_index("species").loc[[t.name for t in tree.get_terminals()]].reset_index()
TH = dict(zip(P.species, P.log10_theta))
labels = dict(cls=dict(zip(P.species, pairs.clade_class(P))), order=dict(zip(P.species, P.order)))


def fits(Q, label):
    rows = []
    Q = Q.assign(logv=np.log10(Q.v.where(Q.v > 0)))
    for resp in ("debias", "raw"):
        yv = Q.u2 - (Q.noise if resp == "debias" else 0)
        Z = Q[(yv > 0) & (Q.v > 0)].reset_index(drop=True)
        y = np.log10(yv[(yv > 0) & (Q.v > 0)].values)
        for model, xs in (("theta+dtheta", ["theta", "dtheta"]),
                          ("theta+dtheta+logv", ["theta", "dtheta", "logv"])):
            Xc, clu = pairs.design(Z, xs)
            Xo, _ = pairs.design(Z, xs, order_fe=True)
            X0 = Xc[:, :len(xs) + 1]
            for meth, X, c in (("OLS", X0, None), ("class FE", Xc, None),
                               ("class FE, order-clustered SE", Xc, clu),
                               ("class+order FE", Xo, None),
                               ("class+order FE, order-clustered SE", Xo, clu)):
                b, se, p = pairs.ols(y, X, c)
                rows += [dict(set=label, response=resp, model=model, method=meth, n=len(y),
                              term=t, coef=b[k + 1], se=se[k + 1], p=p[k + 1])
                         for k, t in enumerate(xs)]
    return rows


def groups(Q, label, resp):
    yv = Q.u2 - (Q.noise if resp == "debias" else 0)
    Q = Q[(yv > 0) & (Q.v > 0)].copy()
    Q["y"] = np.log10(Q.u2 - (Q.noise if resp == "debias" else 0))
    Q["logv"] = np.log10(Q.v)
    d1, d2 = Q.dtheta.quantile([1 / 3, 2 / 3])
    t1, t2 = Q.theta.quantile([1 / 3, 2 / 3])
    disc, conc = Q.dtheta >= d2, Q.dtheta <= d1
    Q["grp"] = np.select([disc, conc & (Q.theta <= t1), conc & (Q.theta >= t2), conc],
                         ["discordant", "both low", "both high", "concordant mid"], "other")
    Q["yres"] = Q.y - np.polyval(np.polyfit(Q.logv, Q.y, 1), Q.logv)
    rows = [dict(set=label, response=resp, kind="group summary", term=g, n=len(z),
                 theta_median=z.theta.median(), dtheta_median=z.dtheta.median(),
                 rate_resid_median=z.yres.median()) for g, z in Q.groupby("grp")]
    S = Q[Q.grp.isin(["discordant", "both low", "both high"])].reset_index(drop=True)
    S["discordant"] = (S.grp == "discordant").astype(float)
    S["both_high"] = (S.grp == "both high").astype(float)
    for kind, S, cols in (("vs concordant low-theta", S, ["discordant", "both_high", "logv"]),
                          ("discordant vs concordant at equal theta",
                           Q[disc | conc].assign(discordant=lambda z: (z.dtheta >= d2).astype(float))
                           .reset_index(drop=True), ["discordant", "theta", "logv"])):
        X, clu = pairs.design(S, cols)
        b, se, p = pairs.ols(S.y.values, X, clu)
        rows += [dict(set=label, response=resp, kind=kind, term=t, n=len(S), coef=b[k + 1],
                      se=se[k + 1], p=p[k + 1], fold=10 ** b[k + 1] if t != "theta" else np.nan)
                 for k, t in enumerate(cols[:2])]
    rows.append(dict(set=label, response=resp, kind="tertile cuts", term="", n=len(Q),
                     dtheta_lo=d1, dtheta_hi=d2, theta_lo=t1, theta_hi=t2))
    return rows


F, G = [], []
for kind in ("full", "sub"):
    S = {s: pairs.clr_and_noise(b, hum, kind) for s, b in zip(P.species, P.biosample)}
    Q = pairs.contrasts(tree, age, {s: v[0].values for s, v in S.items()}, TH,
                        {s: v[1] for s, v in S.items()}, labels)
    subsets = (("all", Q), ("cherries", Q[Q.kind == "cherry"]), ("deeper", Q[Q.kind == "deeper"]))
    for nm, Z in subsets:
        F += fits(Z.reset_index(drop=True), "%s:%s" % (kind, nm))
    for nm, Z in subsets[:2]:
        for resp in ("debias", "raw"):
            G += groups(Z.reset_index(drop=True), "%s:%s" % (kind, nm), resp)
    if kind == "full":
        Q.to_csv(cfg.out("contrasts.csv"), index=False)
        print("%d contrasts (%d cherries); %d with non-positive branch-length sum dropped from fits; "
              "noise share of u2: median %.4f" % (len(Q), (Q.kind == "cherry").sum(), (Q.v <= 0).sum(),
                                                  (Q.noise / Q.u2)[Q.v > 0].median()))
F, G = pd.DataFrame(F), pd.DataFrame(G)
F.to_csv(cfg.out("contrast_fits.csv"), index=False)
G.to_csv(cfg.out("contrast_groups.csv"), index=False)
pd.set_option("display.width", 200)
m = (F.response == "debias") & (F.model == "theta+dtheta+logv") & (F.method == "class FE, order-clustered SE") & (F.term != "logv")
print(F[m][["set", "n", "term", "coef", "se", "p"]].to_string(index=False, float_format="%.3g"))
m = (G.response == "debias") & G.kind.str.contains("discordant|vs concordant") & (G.term == "discordant")
print(G[m][["set", "kind", "n", "fold", "p"]].to_string(index=False, float_format="%.3g"))
