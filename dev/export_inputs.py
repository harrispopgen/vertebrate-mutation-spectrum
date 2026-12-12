"""AUTHOR-SIDE ONLY. Assembles data/ from the working sandbox the paper was developed in.

Not part of the reproducible pipeline: it imports the original exploratory scripts to
dump their inputs in the flat layout documented in data/README.md. Kept so the
provenance of every file in data/ is on record.
"""
import os, sys, shutil, glob, json
_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # before chdir
SB = os.path.expanduser("~/hprc_theta4e4_cleared")
os.environ.update(PI_FLOOR="1e-4", THETA_FLOOR="4e-4", AGES="timetree",
                  HPRC_OUT=SB + "/results_recall",
                  HP_BUNDLE=os.path.expanduser("~/hp_bundle_recall_sub"),
                  HP_BUNDLE_FULL=os.path.expanduser("~/homopolymer_mutation_analysis_bundle_recall_full"))
os.chdir(SB); sys.path.insert(0, SB + "/scripts")
import numpy as np, pandas as pd
from Bio import Phylo
import bundle_branch_lasso as L
import hp_parent_triplet_vs_ne as HPT
import fig_slippage_sigmoid as S
D = os.path.join(_HERE, "data")
R = os.environ["HPRC_OUT"]
for d in ("counts_full", "counts_sub", "tree", "reference", "traits"):
    os.makedirs(D + "/" + d, exist_ok=True)

# ---- genomes table
M = pd.read_csv(R + "/bundle_cpg_ratio_vs_pi.csv")
G = pd.read_csv(R + "/bundle_pi_genomewide.csv")
P = pd.read_csv(R + "/panel_dedup_species.csv")
Rn = pd.read_csv(os.environ["HP_BUNDLE"] + "/data/Runyang_table.csv", low_memory=False)
Rn.columns = [c.strip().lstrip("﻿") for c in Rn.columns]
T = G.merge(M[["biosample", "scientific_name_species_level", "class", "order", "family", "cls",
               "pi_junction"]], on="biosample", how="left")
q = ["contig_n50_pri", "contig_n50_alt", "assembly_span_pri", "assembly_span_alt",
     "assembly_name_pri", "submitter", "hifi"]
T = T.merge(Rn[["assembly_bio_sample_accession"] + q].drop_duplicates("assembly_bio_sample_accession"),
            left_on="biosample", right_on="assembly_bio_sample_accession", how="left").drop(
            columns="assembly_bio_sample_accession")
T = T.rename(columns={"scientific_name_species_level": "species", "pi_gw": "theta",
                      "cls": "class_group", "pi_junction": "short_boundary_het"})
from excluded_species import excluded
ex = excluded()
why = []
for r in T.itertuples():
    if not isinstance(r.species, str): why.append("no assembly metadata")
    elif r.species in ex: why.append("data-use restriction")
    elif r.theta >= 4e-4 and r.biosample not in set(P.biosample):
        why.append("incomplete variant calls" if r.short_boundary_het < 7e-5 else
                   "short-boundary heterozygosity <= 1e-4 (legacy filter; to be revisited)")
    else: why.append("")
T["exclude_reason"] = why
T.to_csv(D + "/genomes.tsv", sep="\t", index=False)
print(T.exclude_reason.value_counts())

# ---- counts (symlinks; replace with copies for deposition)
for kind, env in (("counts_full", "HP_BUNDLE_FULL"), ("counts_sub", "HP_BUNDLE")):
    for f in glob.glob(os.environ[env] + "/data/pipeline_results/mutations/*_motif_targets.tsv"):
        dst = "%s/%s/%s.tsv" % (D, kind, os.path.basename(f).split("_motif")[0])
        if os.path.lexists(dst): os.remove(dst)
        os.symlink(os.path.realpath(f), dst)

# ---- tree inputs. The topology and node-age table are what prep/open_tree_topology.py and
# prep/timetree_node_ages.py produce (checked identical); this copies the curated
# species -> OTT id table and the query caches so neither script has to hit the network.
ott = json.load(open(R + "/bundle_species_ott.json"))
H = pd.read_csv(R + "/bundle_tree_names.csv").set_index("name")
pd.DataFrame([dict(species=s, ott_id=i, assigned="curated (%s): %s" % (H.tier[s], H.why[s])
                   if s in H.index else "exact name match") for s, i in sorted(ott.items())]).to_csv(
    D + "/tree/species_ott.tsv", sep="\t", index=False)
os.makedirs(D + "/raw_tree", exist_ok=True)
shutil.copy(R + "/ncbi_taxid_cache.json", D + "/raw_tree/ncbi_taxid.json")
json.dump({k: (v["age"] if v else None) for k, v in json.load(open(R + "/timetree_pair_cache.json")).items()},
          open(D + "/raw_tree/timetree_pairs.json", "w"))

# ---- reference composition
shutil.copy(R + "/hg38_triplet32.csv", D + "/reference/hg38_triplet32.csv")
print("done")
