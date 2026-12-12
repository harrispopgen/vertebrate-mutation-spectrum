"""Do long boundary SNVs make up more of the somatic mutations of tissues whose stem
cells divide more often?

Eleven human normal-tissue samples (Moore et al. 2021; Abascal et al. 2021, donors pooled
per tissue) with a published stem-cell division rate (Tomasetti & Vogelstein 2015,
Table S1; neurons set to 0). For each: the share of SNVs that are boundary extensions
in tracts of k >= cfg.K_LONG (m >= 2), and the share that are CpG C>T, the established
division clock. Spearman correlations with divisions per year, and partial Spearman
correlations of each share holding the other fixed. Intervals are exact binomial.

Output: results/tissue_division_clock.csv, results/tissue_division_clock_stats.csv
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, beta
import config as cfg


def exact_ci(k, n):
    return (beta.ppf(.025, k, n - k + 1) if k > 0 else 0.0,
            beta.ppf(.975, k + 1, n - k) if k < n else 1.0)


def partial(x, y, z):
    rxy, rxz, ryz = spearmanr(x, y)[0], spearmanr(x, z)[0], spearmanr(y, z)[0]
    return (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))


T = pd.read_csv(cfg.data("somatic", "human_tissues.tsv"), sep="\t")
for name, col in (("long_boundary", "n_long_boundary"), ("cpg_ct", "n_cpg_ct")):
    T[name + "_share"] = T[col] / T.n_snv
    ci = [exact_ci(int(k), int(n)) for k, n in zip(T[col], T.n_snv)]
    T[name + "_lo"], T[name + "_hi"] = [c[0] for c in ci], [c[1] for c in ci]
T.to_csv(cfg.out("tissue_division_clock.csv"), index=False)

d, a, b = T.divisions_per_year, T.long_boundary_share, T.cpg_ct_share
rows = []
for name, y, other in (("long boundary SNVs", a, b), ("CpG C>T", b, a)):
    r = spearmanr(d, y)
    nz = d > 0
    rows.append(dict(share=name, n=len(T), rho=r.correlation, p=r.pvalue,
                     partial_rho_given_other=partial(y, d, other),
                     rho_dividing_tissues_only=spearmanr(d[nz], y[nz]).correlation,
                     min_share=y.min(), max_share=y.max()))
R = pd.DataFrame(rows)
R.to_csv(cfg.out("tissue_division_clock_stats.csv"), index=False)
print(R.to_string(index=False, float_format=lambda v: "%.3g" % v))
