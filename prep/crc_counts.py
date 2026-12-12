"""Per-tumor call counts for the colorectal cohort (analysis/15_crc_msi.py).

Input: the 98 somatic VCFs of Kim et al. 2026 (Sci Data; European Variation Archive
project PRJEB/ERP183697), <sample>.mutation.vcf.gz, GRCh38 with contig names without
"chr", each the consensus of calls made by two of three callers; the UCSC hg38 FASTA;
and optionally the cohort's clinical table (CSV with columns sample, msi_clin).

Counted per tumor: SNV and indel records (n_snv_calls, n_indel_calls: what the MSI
classification uses), SNVs whose REF matches hg38 (n_snv), and those that are boundary
extensions with n + m >= 8, m >= 2 (n_long_boundary).

Usage: python prep/crc_counts.py <dir of VCFs> <hg38.fa.gz> [clinical.csv] [out.tsv]
"""
import os
import sys
import glob
import gzip
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg                                                     # noqa: E402
from prep.boundary_annotation import annotate_calls                      # noqa: E402

src, fasta = sys.argv[1:3]
clinical = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else None
out = sys.argv[4] if len(sys.argv) > 4 else cfg.data("somatic", "crc_tumors.tsv")

rows, n_indel = [], {}
for f in sorted(glob.glob(os.path.join(src, "*.mutation.vcf.gz"))):
    s = os.path.basename(f).split(".")[0]
    try:
        with gzip.open(f, "rt") as fh:
            lines = [x for x in fh if x[0] != "#"]
    except (EOFError, OSError) as e:                 # an incomplete download: leave the tumor out
        sys.stderr.write("SKIPPED %s (%s)\n" % (os.path.basename(f), e))
        continue
    n_indel[s] = 0
    for line in lines:
        c, p, _, ref, alt = line.split("\t", 5)[:5]
        for a in alt.split(","):
            if len(ref) == 1 and len(a) == 1:
                rows.append((s, c, int(p), ref, a))
            elif len(ref) != len(a):
                n_indel[s] += 1
calls = pd.DataFrame(rows, columns=["sample", "chrom", "pos", "ref", "alt"])
d = annotate_calls(calls, fasta, kmin=cfg.K_LONG)
d["sample"] = calls["sample"].reindex(d.index)
ok = d[d.ref_ok].groupby("sample")
T = pd.DataFrame(dict(n_snv_calls=calls.groupby("sample").size(), n_indel_calls=pd.Series(n_indel),
                      n_snv=ok.size(), n_long_boundary=ok.long_boundary.sum()))
if clinical:
    T["clinical_msi"] = pd.read_csv(clinical).set_index("sample").msi_clin.reindex(T.index)
T.to_csv(out, sep="\t", index_label="sample")
print("%d tumors, %d SNVs, %d long boundary extensions" % (len(T), T.n_snv.sum(), T.n_long_boundary.sum()))
