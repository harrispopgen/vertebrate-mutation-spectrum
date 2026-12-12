"""Does mismatch-repair deficiency raise the share of long boundary SNVs in tumors?

98 colorectal tumors (Kim et al. 2026) are classed from their own calls, because the
question is about the mutational process and clinical MSI testing reads a handful of
loci: by the ratio of indels to SNVs, the standard genomic signature of mismatch-repair
loss, and by SNV burden per Mb (SNVs / 3,000 Mb):

    indel:SNV >= 1.0                MSI-high
    0.4 <= indel:SNV < 1.0          MSI-intermediate
    below 0.4, >= 100 SNVs per Mb   POLE-like (polymerase proofreading hypermutation)
    below 0.4, 10-100 SNVs per Mb   uniform-burden group, excluded: 28 tumors with
                                    near-identical burdens and boundary shares, which
                                    looks technical rather than biological
    otherwise                       MSS

Every threshold falls in an empty gap of the cohort's distribution. Classes are compared
by Kruskal-Wallis and by two-sided Mann-Whitney tests against MSS.

Output: results/crc_classes.csv, results/crc_long_boundary_by_class.csv
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
import config as cfg

GENOME_MB = 3000.0
ORDER = ["MSS", "MSI-int", "MSI-high", "POLE-like"]

T = pd.read_csv(cfg.data("somatic", "crc_tumors.tsv"), sep="\t")
T["indel_snv_ratio"] = T.n_indel_calls / T.n_snv_calls
T["snv_per_mb"] = T.n_snv_calls / GENOME_MB
T["cls"] = np.where(T.indel_snv_ratio >= 1.0, "MSI-high",
           np.where(T.indel_snv_ratio >= 0.4, "MSI-int",
           np.where(T.snv_per_mb >= 100, "POLE-like",
           np.where(T.snv_per_mb >= 10, "uniform-burden (excluded)", "MSS"))))
T["long_boundary_share"] = T.n_long_boundary / T.n_snv
T.to_csv(cfg.out("crc_classes.csv"), index=False)

u = T[T.cls == "uniform-burden (excluded)"]
print("%d tumors; excluded uniform-burden group: %d, %.0f-%.0f SNVs per Mb, long boundary share "
      "%.2f +- %.2f%%, %d clinically MSS"
      % (len(T), len(u), u.snv_per_mb.min(), u.snv_per_mb.max(), 100 * u.long_boundary_share.mean(),
         100 * u.long_boundary_share.std(), (u.clinical_msi == "MSS").sum()))
K = T[T.cls.isin(ORDER)]
groups = [K.long_boundary_share[K.cls == c].values for c in ORDER]
H, pk = kruskal(*groups)
rows = []
for c, g in zip(ORDER, groups):
    rows.append(dict(cls=c, n=len(g), median_share=np.median(g),
                     max_indel_snv_ratio=K.indel_snv_ratio[K.cls == c].max(),
                     clinically_msi_h=int((K.clinical_msi[K.cls == c] == "MSI-H").sum()),
                     p_vs_mss=np.nan if c == "MSS" else
                     mannwhitneyu(g, groups[0], alternative="two-sided").pvalue))
R = pd.DataFrame(rows)
R["kruskal_p"] = pk
R.to_csv(cfg.out("crc_long_boundary_by_class.csv"), index=False)
print("%d tumors compared; Kruskal-Wallis H %.1f, p %.1e" % (len(K), H, pk))
print(R.drop(columns="kruskal_p").to_string(index=False, float_format=lambda v: "%.3g" % v))
