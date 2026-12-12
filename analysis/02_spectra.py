"""Humanized spectra for every panel species.

Reads the subsampled count tables and writes, per species, the shares of
  * the 52 unpolarized triplet classes ('c52|<class>'), triplet-level correction;
  * the same with long boundary SNVs removed ('c52nolong|...');
  * the 60-part extended spectrum ('c60|<class>' and 'c60|<class>|long'), in which the
    8 boundary classes are split at tract length k >= cfg.K_LONG, cell-level correction;
  * the 52 classes re-pooled from the 60 parts ('c52cell|...'), for comparisons that
    isolate the effect of the split.

Output: results/spectra.csv
"""
import _path  # noqa: F401
import pandas as pd
import config as cfg
from mutspec import io, spectrum as sp

P = io.panel()
hum = io.hg38_triplets()
hc = io.human_cells(hum)
rows = []
for i, bs in enumerate(P.biosample):
    d = io.read_counts(bs, "sub")
    a3 = sp.triplet_factors(d, hum)
    diag = {}
    ac = sp.cell_factors(d, hum, hc, diag)
    r = {"biosample": bs}
    r.update({"c52|" + k: v for k, v in sp.shares(d, a3).items()})
    r.update({"c52nolong|" + k: v for k, v in sp.shares(d, a3, drop_long=True).items()})
    r.update({"c60|" + k: v for k, v in sp.shares(d, ac, split_long=True).items()})
    r.update({"c52cell|" + k: v for k, v in sp.shares(d, ac).items()})
    r.update(diag)
    rows.append(r)
    if i % 100 == 0:
        print("  %d / %d" % (i, len(P)), flush=True)
S = P[["biosample", "species", "class_group", "order", "theta", "log10_theta"]].merge(
    pd.DataFrame(rows).fillna(0.0), on="biosample")
for pre, n in (("c52|", 52), ("c52nolong|", 52), ("c60|", 60), ("c52cell|", 52)):
    assert sum(c.startswith(pre) for c in S.columns) == n, pre
S.to_csv(cfg.out("spectra.csv"), index=False)
print("wrote spectra for %d species; human boundary mass routed through pools: median %.1e, max %.1e"
      % (len(S), S.pooled_frac.median(), S.pooled_frac.max()))
