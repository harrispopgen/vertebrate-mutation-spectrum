"""Draw the same number of SNVs from every genome.

Spectra built from more SNVs are less noisy, and SNV counts scale with theta and genome
size, so precision would otherwise covary with the predictor. Each genome's count table
is thinned to cfg.N_SUBSAMPLE SNVs by one multivariate hypergeometric draw over its rows
(seeded per genome, so the result does not depend on processing order). Targets are
unchanged. Genomes with fewer SNVs than that are copied unchanged; they fall below the
theta threshold and are not analyzed.

Reads data/counts_full/, writes data/counts_sub/. The deposited data/counts_sub/ holds
the draws used in the paper; rerunning this script gives an equivalent, not identical,
set (the original draws were made before the seeding scheme here was fixed).
"""
import os
import sys
import zlib
import glob
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg                                                     # noqa: E402
from mutspec import spectrum as sp                                       # noqa: E402

dst = cfg.data(sys.argv[1] if len(sys.argv) > 1 else "counts_sub")
os.makedirs(dst, exist_ok=True)
for f in sorted(glob.glob(cfg.data("counts_full", "*.tsv"))):
    bs = os.path.basename(f)[:-4]
    d = pd.read_csv(f, sep="\t")
    if d.observed.sum() > cfg.N_SUBSAMPLE:
        rng = np.random.default_rng([cfg.SUBSAMPLE_SEED, zlib.crc32(bs.encode())])
        d = sp.subsample(d, cfg.N_SUBSAMPLE, rng)
    d.to_csv(os.path.join(dst, bs + ".tsv"), sep="\t", index=False, na_rep="NA")
