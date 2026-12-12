"""Per-tissue SNV counts for the division-rate analysis (analysis/14_tissue_division_clock.py).

Input, one CSV per tissue with columns chrom, pos (1-based, hg19), ref, alt, named
<Dataset>_<tissue>.csv:
  Moore_*    Moore et al. 2021 (Nature 597:381), laser-capture microdissected clones,
             Supplementary Table of substitutions, split by tissue
  Abascal_*  Abascal et al. 2021 (Nature 593:405), NanoSeq duplex calls, Supplementary
             Table 4, split by cell type
and hg19 as one FASTA (UCSC hg19.fa.gz). Donors and clones are pooled within a tissue.

Only tissues with a stem-cell division rate in Tomasetti & Vogelstein 2015 (Science
347:78, Table S1; the cancer type whose cell of origin matches is given) are counted.
Post-mitotic neurons are assigned 0. Counted per tissue: SNVs whose REF matches hg19,
those that are CpG C>T, and those that are boundary extensions with n + m >= 8, m >= 2
(a call at a position where both flanking runs qualify is counted once).

Usage: python prep/human_tissue_counts.py <dir of tissue CSVs> <hg19.fa.gz> [out.tsv]
"""
import os
import sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg                                                     # noqa: E402
from prep.boundary_annotation import annotate_calls                      # noqa: E402

DIVISIONS = {   # file stem: (Tomasetti & Vogelstein row, stem-cell divisions per year)
    "Abascal_coloniccryptM": ("colorectal", 73), "Abascal_coloniccryptS": ("colorectal", 73),
    "Moore_colon": ("colorectal", 73), "Moore_colon_lower": ("colorectal", 73),
    "Moore_small_bowel": ("small intestine adenoca", 36),
    "Moore_oesophagus": ("esophageal squamous", 17.4),
    "Abascal_grans": ("hematopoietic (AML/CLL)", 12),
    "Moore_skin": ("epidermal basal (BCC)", 7.6),
    "Moore_pancreas": ("pancreatic ductal", 1),
    "Abascal_neuronsFC": ("neural stem (GBM)", 0), "Abascal_neuronsFC-AD": ("neural stem (GBM)", 0),
}

src, fasta = sys.argv[1:3]
out = sys.argv[3] if len(sys.argv) > 3 else cfg.data("somatic", "human_tissues.tsv")
calls = pd.concat([pd.read_csv(os.path.join(src, s + ".csv")).assign(stem=s) for s in DIVISIONS],
                  ignore_index=True)
d = annotate_calls(calls, fasta, kmin=cfg.K_LONG)
d["stem"] = calls.stem.reindex(d.index)
d = d[d.ref_ok]
g = d.groupby("stem", sort=False)
T = pd.DataFrame(dict(n_snv=g.size(), n_long_boundary=g.long_boundary.sum(), n_cpg_ct=g.cpg_ct.sum()))
T = T.reindex(list(DIVISIONS)).reset_index()
T.insert(0, "sample", T.stem.str.split("_", 1).str[1])
T.insert(1, "dataset", T.stem.str.split("_", 1).str[0])
T.insert(2, "division_source_row", [DIVISIONS[s][0] for s in T.stem])
T.insert(3, "divisions_per_year", [float(DIVISIONS[s][1]) for s in T.stem])
T.drop(columns="stem").to_csv(out, sep="\t", index=False)
print(T.drop(columns="stem").to_string(index=False))
