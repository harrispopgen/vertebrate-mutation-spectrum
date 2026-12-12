"""COSMIC SBS signatures (v3.4, GRCh38) folded into the 52 unpolarized classes.

COSMIC's 96 channels are probabilities on human genome composition; summing the two
mirror channels of a class gives the signature's share of that class, on the same
composition as the humanized species spectra.
"""
import pandas as pd
import config as cfg
from . import io
from .classes import het_class

# signatures COSMIC flags as possible sequencing artifacts
ARTEFACT = {"SBS27", "SBS43", "SBS95"} | {"SBS%d" % i for i in range(45, 61)}


def load():
    """DataFrame: 52 classes x signatures."""
    C = pd.read_csv(io.need("reference", "COSMIC_v3.4_SBS_GRCh38.txt"), sep="\t").set_index("Type")
    fold = [het_class(x[0] + x[2] + x[6], x[2:5]) for x in C.index]      # 'A[C>A]A' -> ('ACA', 'C>A')
    return C.groupby(fold).sum()


def human_baseline(S, prefix="c52|"):
    """The human germline spectrum from the panel (shares of the 52 classes)."""
    cols = [c for c in S.columns if c.startswith(prefix)]
    b = pd.Series(S.loc[S.species == "Homo sapiens", cols].values.ravel(), index=[c[len(prefix):] for c in cols])
    return b / b.sum()
