"""Per-genome logistic fits of boundary-SNV rate against tract length.

Uses the FULL (unsubsampled) counts of every genome that passes the panel filters
(all genomes of a species, not only its panel representative; species values are
medians over genomes downstream). Counts are cell-level humanized, so each genome's
curve is a mean of (n, m) cell rates weighted by human boundary composition.
`--raw` fits each genome on its own composition instead (results/slippage_fits_raw.csv).

Restart-safe: genomes already in the output are skipped.
Output: results/slippage_fits.csv
"""
import _path  # noqa: F401
import os
import sys
from multiprocessing import Pool
import pandas as pd
import config as cfg
from mutspec import io, spectrum as sp, slippage

RAW = "--raw" in sys.argv
OUT = cfg.out("slippage_fits_raw.csv" if RAW else "slippage_fits.csv")
_G = {}


def init():
    hum = io.hg38_triplets()
    _G.update(hum=hum, hc=io.human_cells(hum))


def one(bs):
    d = io.read_counts(bs, "full")
    a = None if RAW else sp.cell_factors(d, _G["hum"], _G["hc"])
    return slippage.fit_genome(bs, *slippage.cells(d, a))


if __name__ == "__main__":
    G = io.genomes()
    want = list(G.biosample[(G.theta >= cfg.THETA_MIN) & (G.exclude_reason == "")])
    done = set(pd.read_csv(OUT).biosample) if os.path.exists(OUT) else set()
    todo = [b for b in want if b not in done]
    print("%d genomes, %d to fit" % (len(want), len(todo)), flush=True)
    rows = []
    with Pool(int(os.environ.get("NPROC", 8)), initializer=init) as pool:
        for i, r in enumerate(pool.imap_unordered(one, todo, chunksize=2)):
            rows.append(r)
            if len(rows) >= 20 or i == len(todo) - 1:
                pd.DataFrame(rows).to_csv(OUT, mode="a" if os.path.exists(OUT) else "w",
                                          header=not os.path.exists(OUT), index=False)
                rows = []
                print("  %d / %d" % (i + 1, len(todo)), flush=True)
