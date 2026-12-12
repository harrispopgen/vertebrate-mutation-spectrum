"""AUTHOR-SIDE ONLY. Fills data/windows/ and data/hprc/rt_* from sandbox intermediates,
using the release prep code on them (so the collapse and binning logic is the code in
prep/, only the heavy first stage is reused):
  * per-window arrays results/vgp_window_spectra/<code>.npz (vgp_window_spectra.py, which
    prep/window_counts.windows() ports) -> data/windows/gc_deciles.tsv, genomes.tsv
  * hg38 as per-chromosome arrays + the HPRC SNV table + the Repli-seq track
    -> data/hprc/rt_hg38.csv, rt_bin_counts.npz
"""
import json
import os
import shutil
import sys
_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "prep"))
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402
import config as cfg                                                     # noqa: E402
import window_counts as WC                                               # noqa: E402
import hprc_rt_bin_counts as RB                                          # noqa: E402

SB = os.path.expanduser("~/hprc_theta4e4_cleared")
os.makedirs(cfg.data("windows"), exist_ok=True)
os.makedirs(cfg.data("hprc"), exist_ok=True)

S = pd.read_csv(SB + "/results/linked_selection_gc_test_species.csv")
names = json.load(open(SB + "/results_recall/species_latin_names.json"))
tabs = []
for sp in sorted(f[:-4] for f in os.listdir(SB + "/results/vgp_window_spectra") if f.endswith(".npz")):
    T = WC.gc_deciles(sp, np.load(SB + "/results/vgp_window_spectra/%s.npz" % sp, allow_pickle=True))
    if T is not None:
        tabs.append(T)
T = pd.concat(tabs)
T.to_csv(cfg.data("windows", "gc_deciles.tsv"), sep="\t", index=False)
G = pd.DataFrame({"genome": sorted(T.genome.unique())})
G["species"] = G.genome.map(names)
G["group"] = G.genome.map(S.set_index("sp").group)
G.to_csv(cfg.data("windows", "genomes.tsv"), sep="\t", index=False)
print("%d genomes in gc_deciles.tsv; groups: %s" % (len(G), G.group.value_counts().to_dict()))

if "--human" in sys.argv:
    shutil.copy(SB + "/results/rt_hg38.csv", cfg.data("hprc", "rt_hg38.csv"))
    V = pd.read_csv(SB + "/pangenome/hprc-v1.1-mc-grch38.snvs_ac.tsv.gz", sep="\t", dtype={"chrom": str})
    RT = pd.read_csv(cfg.data("hprc", "rt_hg38.csv"))
    chroms = (("chr%d" % c, RB.CODE[np.load("%s/hg38_npy/chr%d.npy" % (SB, c))]) for c in range(1, 23))
    np.savez_compressed(cfg.data("hprc", "rt_bin_counts.npz"), **RB.bin_counts(chroms, V, RT))
