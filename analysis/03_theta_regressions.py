"""Does each mutation class's share change with genetic diversity?

For every class, PGLS of its humanized share on log10 theta (Pagel's lambda by maximum
likelihood, on the tree named by cfg.TREE: the TimeTree-dated chronogram by default), over all species and
within every order with at least cfg.MIN_ORDER_N species. Run on four spectra (see
02_spectra.py): c52, c52nolong, c60 and c52cell.

Columns: slope (share per log10 theta), rel = slope / mean share, log2fc = log2 ratio of
the fitted share at theta = 8e-3 over 8e-4, r = t / sqrt(t^2 + df), q = Benjamini-
Hochberg within (spectrum, group, subset). `subset` 'theta>=1.5e-3' repeats the
all-species fits without the lowest-diversity species, where false heterozygous calls
are the largest share of SNVs.

Output: results/theta_pgls.csv           one row per spectrum x group x class
        results/theta_pgls_order_signs.csv  per class: orders with a negative slope, sign test
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import config as cfg
from mutspec import phylo

S = pd.read_csv(cfg.out("spectra.csv"))
C = phylo.covariance(S.species, cfg.TREE)
x = S.log10_theta.values
orders = [o for o, g in S.groupby("order") if len(g) >= cfg.MIN_ORDER_N]
groups = [("All species", "all", np.arange(len(S))),
          ("All species", "theta>=1.5e-3", np.where(S.theta.values >= 1.5e-3)[0])]
groups += [(o, "all", np.where(S.order.values == o)[0]) for o in orders]
print("%d species; %d orders with n >= %d" % (len(S), len(orders), cfg.MIN_ORDER_N))

rows = []
for spec in ("c52", "c52nolong", "c60", "c52cell"):
    cols = [c for c in S.columns if c.startswith(spec + "|")]
    for grp, subset, ii in groups:
        Cg, xg = C[np.ix_(ii, ii)], x[ii]
        out = []
        for c in cols:
            y = S[c].values[ii]
            f = phylo.pgls(y, xg, Cg)
            lo, hi = (f.b[0] + f.b[1] * np.log10(t) for t in (8e-4, 8e-3))
            out.append(dict(spectrum=spec, group=grp, subset=subset, n=len(ii),
                            cls=c[len(spec) + 1:], mean_share=y.mean(), lam=f.lam,
                            intercept=f.b[0], slope=f.b[1], se=f.se[1], p=f.p[1], r=f.r[1],
                            rel=f.b[1] / y.mean(),
                            log2fc=np.log2(hi / lo) if lo > 0 and hi > 0 else np.nan))
        out = pd.DataFrame(out)
        out["q"] = phylo.bh(out.p.values)
        rows.append(out)
    print("  %s done" % spec, flush=True)
T = pd.concat(rows, ignore_index=True)
T.to_csv(cfg.out("theta_pgls.csv"), index=False)

O = T[(T.subset == "all") & (T.group != "All species")]
sg = O.groupby(["spectrum", "cls"]).slope.agg(orders_neg=lambda s: int((s < 0).sum()), orders_n="size").reset_index()
sg["sign_p"] = [binomtest(a, b).pvalue for a, b in zip(sg.orders_neg, sg.orders_n)]
sg.to_csv(cfg.out("theta_pgls_order_signs.csv"), index=False)

A = T[(T.group == "All species") & (T.subset == "all")]
for spec, g in A.groupby("spectrum", sort=False):
    s = g[g.q < 0.05]
    print("%-10s %d of %d significant at q < 0.05 (%d fall, %d rise with theta)"
          % (spec, len(s), len(g), (s.slope < 0).sum(), (s.slope > 0).sum()))
g = A[A.spectrum == "c60"]
lg = g[g.cls.str.endswith("|long")]
print("long boundary parts: %d of %d significant, all negative: %s"
      % ((lg.q < 0.05).sum(), len(lg), bool((lg.slope < 0).all())))
