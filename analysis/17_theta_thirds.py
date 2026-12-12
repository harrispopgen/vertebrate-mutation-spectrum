"""The 52-class theta regressions refitted within each third of species by theta.

False heterozygous calls are a share of SNVs that falls in proportion to theta, so an
error-driven trend would be confined to the low-diversity third. Fold changes are over
a tenfold increase in theta centered on the subset's median. `--equal-width` splits the log theta
range into three equal intervals instead of thirds of species.

Output: results/theta_pgls_thirds.csv
"""
import _path  # noqa: F401
import sys
import numpy as np
import pandas as pd
import config as cfg
from mutspec import phylo

S = pd.read_csv(cfg.out("spectra.csv"))
C = phylo.covariance(S.species, cfg.TREE)
x = S.log10_theta.values
cuts = (np.linspace(x.min(), x.max(), 4)[1:-1] if "--equal-width" in sys.argv
        else np.quantile(x, [1 / 3, 2 / 3]))
third = np.digitize(x, cuts)
A = pd.read_csv(cfg.out("theta_pgls.csv"))
A = A[(A.spectrum == "c52") & (A.group == "All species") & (A.subset == "all")].set_index("cls")
out = []
for k in range(3):
    ii = np.where(third == k)[0]
    xm = np.median(x[ii])
    rows = []
    for c in [c for c in S.columns if c.startswith("c52|")]:
        f = phylo.pgls(S[c].values[ii], x[ii], C[np.ix_(ii, ii)])
        lo, hi = f.b[0] + f.b[1] * (xm - 0.5), f.b[0] + f.b[1] * (xm + 0.5)
        rows.append(dict(third=k + 1, n=len(ii), theta_lo=10 ** x[ii].min(), theta_hi=10 ** x[ii].max(),
                         cls=c[4:], lam=f.lam, slope=f.b[1], se=f.se[1], p=f.p[1],
                         log2fc=np.log2(hi / lo) if lo > 0 and hi > 0 else np.nan))
    rows = pd.DataFrame(rows)
    rows["q"] = phylo.bh(rows.p.values)
    out.append(rows)
    r = np.corrcoef(rows.slope, A.slope.reindex(rows.cls))[0, 1]
    print("third %d: n %d, theta %.1e-%.1e, %d classes q < 0.05, slope correlation with all-species fit %.2f"
          % (k + 1, len(ii), rows.theta_lo[0], rows.theta_hi[0], (rows.q < 0.05).sum(), r))
suffix = "_equalwidth" if "--equal-width" in sys.argv else ""
pd.concat(out).to_csv(cfg.out("theta_pgls_thirds%s.csv" % suffix), index=False)
