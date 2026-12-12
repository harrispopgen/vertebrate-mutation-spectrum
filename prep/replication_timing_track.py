"""GM12878 replication timing on hg38, in 50 kb bins.

Input (data/raw_replication/): the six ENCODE GM12878 Repli-seq phase tracks on hg19
(wgEncodeUwRepliSeqGm12878{G1b,S1,S2,S3,S4,G2}PctSignalRep1.bigWig, saved as
<phase>.bigWig) and UCSC's hg19ToHg38.over.chain.gz. ENCODE released these on hg19
only, so the phases are combined on hg19 into the standard weighted average (Hansen et
al. 2010; higher = earlier) and bin midpoints are lifted to hg38. Replication domains
are megabase-scale, so lifting midpoints loses nothing; bins without a forward-strand
chain block on the same chromosome are dropped.

Output: data/hprc/rt_hg38.csv (chrom, pos_hg38, rt). Needs pyBigWig.
"""
import gzip
import os
import sys
from collections import defaultdict
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg                                                     # noqa: E402

BIN = 50_000
WEIGHT = {"G1b": 0.917, "S1": 0.750, "S2": 0.583, "S3": 0.417, "S4": 0.250, "G2": 0.0}


def load_chain(path):
    """hg19 -> hg38 forward-strand blocks per source chromosome."""
    blocks = defaultdict(list)
    with gzip.open(path, "rt") as f:
        tName = None
        for line in f:
            p = line.split()
            if not p:
                continue
            if p[0] == "chain":
                tName, tPos = p[2], int(p[5])
                qName, qStrand, qPos = p[7], p[9], int(p[10])
            elif tName is not None:
                size = int(p[0])
                if qStrand == "+":
                    blocks[tName].append((tPos, tPos + size, qPos, qName))
                if len(p) >= 3:
                    tPos += size + int(p[1])
                    qPos += size + int(p[2])
                else:
                    tName = None
    out = {}
    for c, v in blocks.items():
        v.sort()
        out[c] = tuple(np.array([x[i] for x in v], dtype=object if i == 3 else np.int64) for i in range(4))
    return out


if __name__ == "__main__":
    import pyBigWig
    rd = cfg.data("raw_replication")
    bws = {ph: pyBigWig.open(os.path.join(rd, ph + ".bigWig")) for ph in WEIGHT}
    chain = load_chain(os.path.join(rd, "hg19ToHg38.over.chain.gz"))
    rows = []
    for c in ["chr%d" % i for i in range(1, 23)]:
        nb = bws["G1b"].chroms()[c] // BIN
        vals = {ph: np.nan_to_num(np.array(bw.stats(c, 0, nb * BIN, type="mean", nBins=nb), dtype=float))
                for ph, bw in bws.items()}
        tot = sum(vals.values())
        ok = tot > 0
        wa = np.where(ok, sum(WEIGHT[ph] * vals[ph] for ph in WEIGHT) / np.where(ok, tot, 1), np.nan)
        mid = np.arange(nb, dtype=np.int64) * BIN + BIN // 2
        ts, te, qs, qn = chain[c]
        j = np.clip(np.searchsorted(ts, mid, side="right") - 1, 0, len(ts) - 1)
        keep = (mid < te[j]) & (mid >= ts[j]) & (qn[j] == c) & ok
        rows += [(c, int(qs[j[i]] + mid[i] - ts[j[i]]), float(wa[i])) for i in np.flatnonzero(keep)]
    d = pd.DataFrame(rows, columns=["chrom", "pos_hg38", "rt"]).sort_values(["chrom", "pos_hg38"])
    d.to_csv(cfg.data("hprc", "rt_hg38.csv"), index=False)
    print("wrote %d bins" % len(d))
