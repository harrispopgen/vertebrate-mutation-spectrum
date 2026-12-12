"""Human SNV spectra and triplet targets per 50 kb bin, labeled by replication timing.

Feeds the simulation of what linked selection alone would do to a heterozygosity
spectrum (analysis/18_linked_selection.py, Supplementary Fig. 1A). Bins, not totals,
are stored because the uncertainty that matters is region-to-region variation of the
spectrum, which a block bootstrap over bins captures.

Inputs
  data/raw_hprc/hprc-v1.1-mc-grch38.snvs_ac.tsv.gz   chrom pos ref alt ac an: every
      single-base substitution of the HPRC v1.1 Minigraph-Cactus GRCh38 VCF
      (hprc-v1.1-mc-grch38.raw.vcf.gz), multi-allelic sites split, one row per
      distinct variant:
        bcftools query -f '%CHROM\t%POS\t%REF\t%ALT\t%AC\t%AN\n' <vcf> | (split ALT/AC
        on commas; keep single-base ACGT REF and ALT) | sort -u
  data/raw_hprc/hg38.fa.gz                            GRCh38 (chr1..chr22 are used)
  data/hprc/rt_hg38.csv                               prep/replication_timing_track.py

Each SNV at a site with at least 40 called haplotypes is weighted by its
heterozygosity H = 2p(1-p) AN/(AN-1), since the species spectra are heterozygous sites
of single diploids. Triplets are folded to C/A centers. Bins are assigned to thirds of
replication timing (0 late, 1 middle, 2 early).

Output: data/hprc/rt_bin_counts.npz
  stratum (bins,)  targets (bins, 32)  H (bins, 128 = 32 triplets x 4 alt bases)  triplets (32,)
"""
import os
import subprocess
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg                                                     # noqa: E402

BIN, AN_MIN, B = 50_000, 40, "ACGT"
CODE = np.full(256, 4, np.int64)
for _i, _ch in enumerate(B):
    CODE[ord(_ch)] = CODE[ord(_ch.lower())] = _i


def fold_maps():
    """64 triplet codes (16a + 4b + c) -> index of the folded triplet, and whether it
    was reverse-complemented."""
    name, flip = [], []
    for t in range(64):
        a, b, c = t // 16, (t // 4) % 4, t % 4
        flip.append(b in (2, 3))
        name.append(B[3 - c] + B[3 - b] + B[3 - a] if b in (2, 3) else B[a] + B[b] + B[c])
    tri32 = sorted(set(name))
    return tri32, np.array([tri32.index(n) for n in name]), np.array(flip)


def fasta_chroms(path, want):
    p = subprocess.Popen(["gzip", "-dc", path], stdout=subprocess.PIPE, bufsize=1 << 22)
    name, buf = None, []
    for line in p.stdout:
        if line.startswith(b">"):
            if name in want:
                yield name, CODE[np.frombuffer(b"".join(buf), np.uint8)]
            name, buf = line[1:].split()[0].decode(), []
        elif name in want:
            buf.append(line.rstrip())
    if name in want:
        yield name, CODE[np.frombuffer(b"".join(buf), np.uint8)]


def bin_counts(chroms, V, RT):
    """chroms: iterable of (name, base codes 0-3, 4 = other). V: SNV table. RT: track."""
    tri32, map64, flip = fold_maps()
    q1, q2 = np.nanpercentile(RT.rt, [100 / 3, 200 / 3])
    RT = RT.assign(stratum=np.where(RT.rt < q1, 0, np.where(RT.rt < q2, 1, 2)),
                   bin=(RT.pos_hg38 // BIN).astype(int))
    strat = {c: g.set_index("bin").stratum for c, g in RT.groupby("chrom")}
    V = V[(V.an >= AN_MIN) & (V.ac > 0)]
    p = V.ac / V.an
    V = V.assign(h=2 * p * (1 - p) * V.an / (V.an - 1))
    byc = dict(tuple(V.groupby("chrom")))
    TB, HB, SB = [], [], []
    for ch, seq in chroms:
        if ch not in strat:
            continue
        n, st = len(seq), strat[ch]
        nb = n // BIN + 1
        sb = np.full(nb, -1)
        k = st.index.values < nb
        sb[st.index.values[k]] = st.values[k]
        pos = np.arange(1, n - 1)
        ok = (seq[:-2] < 4) & (seq[1:-1] < 4) & (seq[2:] < 4)
        tcode = 16 * seq[:-2] + 4 * seq[1:-1] + seq[2:]
        m = ok & (sb[pos // BIN] >= 0)
        TB.append(np.bincount((pos // BIN)[m] * 32 + map64[tcode[m]], minlength=nb * 32).reshape(nb, 32))
        v = byc[ch]
        p0 = v.pos.values - 1
        good = (p0 >= 1) & (p0 < n - 1)
        v, p0 = v[good], p0[good]
        a, b_, c_ = seq[p0 - 1], seq[p0], seq[p0 + 1]
        alt = CODE[np.frombuffer(v.alt.str.cat().encode(), np.uint8)]
        ref = CODE[np.frombuffer(v.ref.str.cat().encode(), np.uint8)]
        k = (b_ == ref) & (a < 4) & (b_ < 4) & (c_ < 4) & (alt < 4) & (sb[p0 // BIN] >= 0)
        tc, alt = (16 * a + 4 * b_ + c_)[k], alt[k]
        alt = np.where(flip[tc], 3 - alt, alt)
        HB.append(np.bincount((p0[k] // BIN) * 128 + map64[tc] * 4 + alt, weights=v.h.values[k],
                              minlength=nb * 128).reshape(nb, 128))
        SB.append(sb)
        sys.stderr.write("  %s\n" % ch)
    TB, HB, SB = np.vstack(TB), np.vstack(HB), np.concatenate(SB)
    use = SB >= 0
    return dict(stratum=SB[use].astype(np.int8), targets=TB[use].astype(np.int32), H=HB[use],
                triplets=np.array(tri32))


if __name__ == "__main__":
    raw = cfg.data("raw_hprc")
    V = pd.read_csv(os.path.join(raw, "hprc-v1.1-mc-grch38.snvs_ac.tsv.gz"), sep="\t", dtype={"chrom": str})
    RT = pd.read_csv(cfg.data("hprc", "rt_hg38.csv"))
    want = {"chr%d" % i for i in range(1, 23)}
    out = bin_counts(fasta_chroms(os.path.join(raw, "hg38.fa.gz"), want), V, RT)
    np.savez_compressed(cfg.data("hprc", "rt_bin_counts.npz"), **out)
