"""Slippage amplitude A against genetic diversity, and whether the relation is an artifact.

A is the log10 rise in boundary-SNV rate from short to long tracts (04_slippage_fits.py).
Because it is a ratio of two rates in one genome, call sensitivity and the per-generation
mutation rate cancel.

PART 1 (species medians over genomes; cfg.TREE tree; Pagel's lambda by ML)
  A ~ theta and h ~ theta, overall and within orders; then the artifact checks:
  * a uniform per-site error floor phi, subtracted analytically from both ends of the
    curve, A(phi) = log10((rate_hi - phi) / (rate_lo - phi)): errors compress A, so
    removing them can only steepen the slope;
  * recurrent mutation at the plateau (infinite-alleles and two-allele corrections of H);
  * HiFi and non-HiFi assemblies separately, contig N50 and HiFi as covariates, and
    species with short-boundary heterozygosity >= 4e-4 only.
PART 2 (the same species medians and tree)
  curvature (theta^2), slopes within thirds of theta, and body mass given theta.

Output: results/slippage_species.csv, slippage_vs_theta.csv, slippage_vs_theta_orders.csv,
        slippage_curvature.csv
"""
import _path  # noqa: F401
import os
import numpy as np
import pandas as pd
import config as cfg
from mutspec import io, phylo

XA = 1e-3   # lambda search tolerance used for all amplitude fits

# ---------------------------------------------------------------- species medians
F = pd.read_csv(cfg.out("slippage_fits.csv")).dropna(subset=["A", "h", "s"])
G = io.genomes()
G["log10_theta"] = np.log10(G.theta)
G["log10_contig_n50"] = np.log10(G.contig_n50_pri)
G["hifi"] = G.hifi.astype(str).str.lower().isin(["true", "1", "1.0"]).astype(float)
D = F.merge(G, on="biosample")
sp = D.groupby("species")
S = sp[["A", "h", "s", "log10_theta", "rate_lo", "rate_hi", "log10_contig_n50",
        "short_boundary_het", "hifi"]].median()
S["order"], S["class_group"], S["n_genomes"] = sp["order"].first(), sp.class_group.first(), sp.size()
S["hifi"] = (S.hifi >= 0.5).astype(float)
tips = [t.name for t in phylo.load_tree("dated").get_terminals() if t.name in S.index]
S = S.loc[tips]
C = phylo.covariance(S.index, cfg.TREE)
x = S.log10_theta.values
fold = 10 ** S.A
print("%d species (%d with several genomes); amplitude %.0f- to %.0f-fold (2.5th-97.5th percentile)"
      % (len(S), (S.n_genomes > 1).sum(), *np.percentile(fold, [2.5, 97.5])))

rows = []


def add(test, y, k=None, note=""):
    k = np.arange(len(S)) if k is None else k
    f = phylo.pgls(y[k], x[k], C[np.ix_(k, k)], xatol=XA)
    rows.append(dict(test=test, n=len(k), slope=f.b[1], se=f.se[1], p=f.p[1], r=f.r[1], lam=f.lam, note=note))


add("A ~ theta", S.A.values)
add("h ~ theta", S.h.values)
add("s ~ theta", S.s.values)
# Where the rise ends, not only where it is half done: the tract length at which the curve
# has covered 90% of its rise is k90 = h + ln(9) / s.
S["k90"] = S.h + np.log(9) / S.s
add("k90 ~ theta", S.k90.values)
xc0 = x - x.mean()
for par in ("h", "k90"):
    # is the response to theta curved, and at a given theta do high-amplitude species rise earlier?
    f = phylo.gls(S[par].values, np.column_stack([np.ones(len(S)), xc0, xc0 ** 2]), C, xatol=XA)
    for j, term in ((1, "theta"), (2, "theta^2")):
        rows.append(dict(test="%s ~ theta + theta^2: %s term" % (par, term), n=len(S), slope=f.b[j], se=f.se[j],
                         p=f.p[j], r=f.r[j], lam=f.lam, note="theta centered on its mean"))
    f = phylo.gls(S[par].values, np.column_stack([np.ones(len(S)), xc0, xc0 ** 2, S.A - S.A.mean()]), C, xatol=XA)
    rows.append(dict(test="%s ~ theta + theta^2 + A: A term" % par, n=len(S), slope=f.b[3], se=f.se[3], p=f.p[3],
                     r=f.r[3], lam=f.lam, note="bp per tenfold increase in amplitude"))
for frac in (0.1, 0.25, 0.5):
    phi = frac * S.rate_lo.min()
    add("A, error floor %d%% of lowest baseline" % (100 * frac),
        np.log10((S.rate_hi - phi) / (S.rate_lo - phi)).values, note="phi %.1e" % phi)
add("log10 baseline rate ~ theta", np.log10(S.rate_lo.values))
add("log10 plateau rate ~ theta", np.log10(S.rate_hi.values))
add("A, short-boundary heterozygosity >= 4e-4", S.A.values, np.where(S.short_boundary_het.values >= 4e-4)[0])
add("A, HiFi assemblies", S.A.values, np.where(S.hifi.values == 1)[0])
add("A, non-HiFi assemblies", S.A.values, np.where(S.hifi.values == 0)[0])
for nm, g in (("infinite-alleles H/(1-H)", lambda h: h / (1 - h)), ("two-allele H/(1-2H)", lambda h: h / (1 - 2 * h))):
    add("A, recurrent-mutation corrected, " + nm, np.log10(g(S.rate_hi) / g(S.rate_lo)).values)
f = phylo.gls(S.A.values, np.column_stack([np.ones(len(S)), x, S.log10_contig_n50, S.hifi]), C, xatol=XA)
rows.append(dict(test="A ~ theta + log10 contig N50 + HiFi", n=len(S), slope=f.b[1], se=f.se[1], p=f.p[1],
                 r=f.r[1], lam=f.lam, note="contig N50 %+.3f p %.2g; HiFi %+.3f p %.2g" % (f.b[2], f.p[2], f.b[3], f.p[3])))
T = pd.DataFrame(rows)
T.to_csv(cfg.out("slippage_vs_theta.csv"), index=False)
S.to_csv(cfg.out("slippage_species.csv"))
print(T.to_string(index=False, float_format=lambda v: "%.3g" % v))
print("plateau heterozygosity: max %.3f, 99th percentile %.3f" % (S.rate_hi.max(), np.percentile(S.rate_hi, 99)))

orows = []
for o, g in S.groupby("order"):
    if len(g) < cfg.MIN_ORDER_N:
        continue
    k = np.array([S.index.get_loc(s) for s in g.index])
    for par in ("A", "h"):
        f = phylo.pgls(g[par].values, x[k], C[np.ix_(k, k)], xatol=XA)
        orows.append(dict(order=o, class_group=g.class_group.iloc[0], parameter=par, n=len(g),
                          slope=f.b[1], se=f.se[1], p=f.p[1], r=f.r[1], lam=f.lam))
pd.DataFrame(orows).to_csv(cfg.out("slippage_vs_theta_orders.csv"), index=False)

# ---------------------------------------------------------------- curvature and body mass
P = io.panel()
P = P[P.species.isin(S.index)].reset_index(drop=True)
P["A"] = S.A.reindex(P.species).values
# theta here is the species median over genomes, as in part 1, so that the curvature and the
# slopes describe the same points (the panel table carries one genome's theta per species)
P["log10_theta"] = S.log10_theta.reindex(P.species).values
Cg = phylo.covariance(P.species, cfg.TREE)
xp, y = P.log10_theta.values, P.A.values
xc, one = xp - xp.mean(), np.ones(len(P))
out = []
f = phylo.gls(y, np.column_stack([one, xc, xc ** 2]), Cg, xatol=XA)
out.append(dict(model="A ~ theta + theta^2", term="theta^2", n=len(P), coef=f.b[2], se=f.se[2], p=f.p[2], lam=f.lam))
out.append(dict(model="A ~ theta + theta^2", term="theta", n=len(P), coef=f.b[1], se=f.se[1], p=f.p[1], lam=f.lam))
tb = np.digitize(xp, np.quantile(xp, [1 / 3, 2 / 3]))
for k in range(3):
    m = np.where(tb == k)[0]
    f = phylo.pgls(y[m], xp[m] - xp[m].mean(), Cg[np.ix_(m, m)], xatol=XA)
    out.append(dict(model="within third %d of theta" % (k + 1), term="theta", n=len(m), coef=f.b[1],
                    se=f.se[1], p=f.p[1], lam=f.lam))
X = np.column_stack([(tb == k).astype(float) for k in range(3)] + [xc, (tb == 1) * xc, (tb == 2) * xc])
f = phylo.gls(y, X, Cg, xatol=XA)
out.append(dict(model="joint thirds", term="slope(top) - slope(bottom)", n=len(P), coef=f.b[5], se=f.se[5], p=f.p[5], lam=f.lam))
out.append(dict(model="joint thirds", term="slope(middle) - slope(bottom)", n=len(P), coef=f.b[4], se=f.se[4], p=f.p[4], lam=f.lam))

tr = cfg.data("traits", "life_history.tsv")
if os.path.exists(tr):
    L = pd.read_csv(tr, sep="\t").set_index("species")
    for col in ("adult_mass_g", "female_maturity_d"):
        t = np.log10(L[col].reindex(P.species).values.astype(float))
        m = np.where(np.isfinite(t))[0]
        a, b = xp[m] - xp[m].mean(), t[m] - t[m].mean()
        f = phylo.gls(y[m], np.column_stack([np.ones(len(m)), a, a ** 2, b]), Cg[np.ix_(m, m)], xatol=XA)
        for j, term in ((1, "theta"), (2, "theta^2"), (3, col)):
            out.append(dict(model="A ~ theta + theta^2 + " + col, term=term, n=len(m), coef=f.b[j],
                            se=f.se[j], p=f.p[j], lam=f.lam))
Q = pd.DataFrame(out)
Q.to_csv(cfg.out("slippage_curvature.csv"), index=False)
print(Q.to_string(index=False, float_format=lambda v: "%.3g" % v))
