"""AUTHOR-SIDE ONLY. Fills data/somatic/ and data/hprc/ from the working sandbox, so the
analysis layer (analysis/12-15) can be run and checked without repeating the heavy
prep/ scans. Every table written here is what the named prep/ script produces.
"""
import os
_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # before any chdir
import numpy as np
import pandas as pd

R = os.path.expanduser("~/hprc_theta4e4_cleared/results_recall")
A = os.path.expanduser("~/hprc_analysis/results")
D = os.path.join(_HERE, "data")
for d in ("somatic/cagan_soma", "somatic/cagan_germline_extra", "hprc"):
    os.makedirs(os.path.join(D, d), exist_ok=True)

# ---- Cagan colon crypts (prep/cagan_counts.py): callable-weighted targets, analyzed crypts
PARTNERS = [  # soma, partner species, shared rank, source, key
    ("human", "Homo sapiens", "species", "panel", "SAMN17861653"),
    ("cat", "Puma concolor", "subfamily", "panel", "SAMN30567381"),
    ("lion", "Panthera leo", "species", "panel", "SAMN40727535"),
    ("tiger", "Panthera onca", "genus", "panel", "SAMN44524170"),
    ("dog", "Canis lupus", "species", "panel", "SAMN46796784"),
    ("ferret", "Neogale vison", "family", "panel", "SAMEA112468126"),
    ("rat", "Arvicanthis niloticus", "subfamily", "panel", "SAMN12611849"),
    ("naked_mole_rat", "Erethizon dorsatum", "infraorder", "panel", "SAMN32359106"),
    ("colobus", "Chlorocebus sabaeus", "family", "panel", "SAMN43048320"),
    ("ring_tailed_lemur", "Lemur catta", "species", "panel", "SAMN12621102"),
    ("horse", "Equus caballus", "species", "panel", "SAMN39296386"),
    ("rabbit", "Lepus timidus", "family", "panel", "SAMN41430840"),
    ("harbor_porpoise", "Phocoena phocoena", "species", "panel", "SAMEA111380536"),
    ("mouse", "Mus musculus", "species", "extra", "Mouse_B6NJ_vs_DBA2J"),
    ("cow", "Bos taurus", "species", "extra", "BosTauNR"),
]
P = pd.DataFrame(PARTNERS, columns=["soma", "partner_species", "shared_rank", "source", "key"])
P.sort_values("soma").to_csv(D + "/somatic/cagan_partners.tsv", sep="\t", index=False)
for sp in P.soma:
    pd.read_csv("%s/cagan_callable/cagan_triplet_counts_%s.csv" % (A, sp)).to_csv(
        "%s/somatic/cagan_soma/%s.tsv" % (D, sp), sep="\t", index=False)
for lab in P.key[P.source == "extra"]:
    pd.read_csv("%s/vgp_triplet_counts_%s.csv" % (R, lab)).to_csv(
        "%s/somatic/cagan_germline_extra/%s.tsv" % (D, lab), sep="\t", index=False)

# ---- human tissues (prep/human_tissue_counts.py)
T = pd.read_csv(R + "/division_rate_vs_clocks.csv")
T = T.rename(columns={"div": "divisions_per_year", "n_total": "n_snv", "n_j": "n_long_boundary",
                      "n_cpg_ti": "n_cpg_ct", "tv_row": "division_source_row"})
T[["sample", "dataset", "division_source_row", "divisions_per_year", "n_snv", "n_long_boundary",
   "n_cpg_ct"]].to_csv(D + "/somatic/human_tissues.tsv", sep="\t", index=False)

# ---- colorectal tumors (prep/crc_counts.py)
B = pd.read_csv(R + "/crc_korean_burden.csv").set_index("sample")
K = pd.read_csv(R + "/crc_k8_share_per_tumor.csv").set_index("sample")
C = pd.read_csv(R + "/crc_korean_clinical.csv").set_index("sample")
X = pd.DataFrame(dict(n_snv_calls=B.snv, n_indel_calls=B.indel, n_snv=K.snv, n_long_boundary=K.k8,
                      clinical_msi=C.msi_clin.reindex(B.index)))
X.to_csv(D + "/somatic/crc_tumors.tsv", sep="\t", index_label="sample")

# ---- HPRC (prep/hprc_boundary_table.py); row order of the capped table is kept, because
# the cell bootstrap of analysis/12 resamples rows
t = pd.read_csv(R + "/species_junction_HPRCdedup.csv")
h = pd.read_csv(R + "/junction_heterozygosity_HPRCdedup.csv")
t = t.merge(h[["grp", "dir", "n", "m", "H_sum"]], on=["grp", "dir", "n", "m"], how="left")
t["H_sum"] = t.H_sum.fillna(0.0)
t.rename(columns={"anchors": "boundaries", "ext": "n_var"})[
    ["grp", "dir", "n", "m", "boundaries", "n_var", "H_sum"]].to_csv(
    D + "/hprc/boundary_cells.tsv", sep="\t", index=False)
u = pd.read_csv(R + "/junction_heterozygosity_HPRCdedup_uncapped.csv")
u.rename(columns={"anchors": "boundaries"}).to_csv(D + "/hprc/boundary_cells_uncapped.tsv",
                                                    sep="\t", index=False)
pd.read_csv(R + "/sfs_counts.csv").to_csv(D + "/hprc/boundary_sfs.tsv", sep="\t", index=False)
pd.read_csv(R + "/sfs_background.csv").to_csv(D + "/hprc/background_sfs.tsv", sep="\t", index=False)
print("done")

# ---- HPRC alignment-column spectra (analysis/19): substitutions and 1 bp length changes
# of the receding run, pooled over replication-timing terciles, with each cell's mean
# number of haplotypes covering a boundary
def maf_sfs():
    cell = ["grp", "dir", "n", "m"]
    an = pd.read_csv(R + "/maf2_sfs_an.csv")
    an["w"] = an["count"] * an.sites
    g = an.groupby(cell)[["w", "sites"]].sum()
    mean_an = (g.w / g.sites.clip(lower=1)).rename("mean_an").reset_index()
    out = []
    for src, kind in (("sub", "snv"), ("del", "del"), ("ins", "ins")):
        d = pd.read_csv("%s/maf2_sfs_%s.csv" % (R, src))
        d = d.groupby(cell + ["count"], as_index=False).sites.sum().merge(mean_an, on=cell)
        d.insert(0, "kind", kind)
        out.append(d.rename(columns={"count": "allele_count", "sites": "boundaries"}))
    pd.concat(out).to_csv(D + "/hprc/boundary_maf_sfs.tsv", sep="\t", index=False)


maf_sfs()
print("maf sfs done")
