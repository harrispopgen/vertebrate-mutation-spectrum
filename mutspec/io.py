"""Input tables. See data/README.md for the layout.

Per-genome count table (one per biosample), tab-separated:
    mutation_type  triplet  category  n  m  targets  observed
`category` is 'baseline' (one row per channel; `targets` = count of the triplet) or
'homopolymer' (one row per (channel, n, m) cell of the 12 boundary channels X[Y>X]Y:
the SNV extends an X run of length n into a Y run of length m >= 1; `targets` = number
of such boundaries). Every SNV is in exactly one row.
"""
import os
import numpy as np
import pandas as pd
import config as cfg

CELL = ["triplet", "mutation_type", "n", "m"]


def read_counts(biosample, kind="sub"):
    """kind: 'sub' (subsampled to cfg.N_SUBSAMPLE SNVs) or 'full'."""
    d = pd.read_csv(cfg.data("counts_" + kind, biosample + ".tsv"), sep="\t")
    d["n"] = pd.to_numeric(d.n, errors="coerce")
    d["m"] = pd.to_numeric(d.m, errors="coerce")
    return d


def triplet_targets(d):
    b = d[d.category == "baseline"]
    return b.drop_duplicates("triplet").set_index("triplet").targets.astype(float)


def genomes():
    g = pd.read_csv(cfg.data("genomes.tsv"), sep="\t")
    g["exclude_reason"] = g.exclude_reason.fillna("")
    return g


def panel():
    """One genome per species (written by analysis/01_panel.py)."""
    return pd.read_csv(cfg.out("panel.csv"))


def hg38_triplets():
    """hg38 autosomal counts of the 32 C/A-centered triplets (both strands folded)."""
    return pd.read_csv(cfg.data("reference", "hg38_triplet32.csv"), index_col=0).iloc[:, 0].astype(float)


def human_cells(hum):
    """Human targets of every homopolymer (channel, n, m) cell: the HPRC genome's cell
    counts, rescaled per triplet so each channel's total matches hg38."""
    d = read_counts(cfg.HUMAN_BIOSAMPLE, "full")
    tg = triplet_targets(d)
    h = d[d.category == "homopolymer"]
    ht = h.targets.astype(float).values * hum.reindex(h.triplet).values / tg.reindex(h.triplet).values
    return pd.Series(ht, index=pd.MultiIndex.from_frame(h[CELL]))


def need(*parts):
    """Path of an input that is not shipped with the repository; says how to get it if absent."""
    import os
    p = cfg.data(*parts)
    if not os.path.exists(p):
        raise SystemExit("missing %s: see 'Files to obtain separately' in data/README.md" % os.path.join("data", *parts))
    return p
