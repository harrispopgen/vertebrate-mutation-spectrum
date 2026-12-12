"""Paths and the constants that define the analysis. Nothing else is configurable.

    VMS_DATA   input directory   (default: <repo>/data; layout in data/README.md)
    VMS_OUT    output directory  (default: <repo>/results)
    VMS_TREE   dated (default) or grafen; see TREE below
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.expanduser(os.environ.get("VMS_DATA", os.path.join(ROOT, "data"))))
OUT = os.path.abspath(os.path.expanduser(os.environ.get("VMS_OUT", os.path.join(ROOT, "results"))))
os.makedirs(OUT, exist_ok=True)

THETA_MIN = 4e-4          # minimum genome-wide heterozygosity for the panel
N_SUBSAMPLE = 223220      # SNVs drawn per genome (the panel minimum)
SUBSAMPLE_SEED = 1
K_LONG = 8                # tract length n + m at/above which a boundary SNV is "long"
HUMAN_BIOSAMPLE = "SAMN17861653"   # HPRC genome supplying human (n, m) cell composition
CELL_MIN_TARGETS = 1000   # mirror pairs with fewer own targets are pooled
K_BINS = [(3, 7), (8, 11), (12, 15), (16, 23), (24, 10 ** 6)]   # pooling bins; none straddles K_LONG
MIN_ORDER_N = 10          # orders fitted separately
LOGISTIC_K = (3, 18)      # tract lengths fitted by the logistic
LOGISTIC_MIN_TARGETS = 500
N_BOOT = 200
# Tree behind every phylogenetic covariance: "dated" (TimeTree-dated chronogram of the panel,
# prep/date_tree.py; the paper's choice) or "grafen" (Grafen branch lengths on the undated
# topology; rerun with VMS_TREE=grafen and a separate VMS_OUT for the robustness check).
TREE = os.environ.get("VMS_TREE", "dated")
assert TREE in ("dated", "grafen"), TREE


def out(*parts):
    return os.path.join(OUT, *parts)


def data(*parts):
    return os.path.join(DATA, *parts)
