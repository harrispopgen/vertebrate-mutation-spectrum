"""Heterozygous SNV spectra by regional GC content, for the linked-selection test.

Background selection removes more neutral diversity from GC-rich, gene-dense DNA, and
more so in large populations. Testing whether that produces the theta signature needs
diversity and spectra resolved by region, which the per-genome count tables cannot
give. For each genome this script tabulates 100 kb windows of the reference haplotype
(callable bases, G+C, 32 triplet targets, 96 SNV channels) and collapses them into
deciles of window GC content, each holding a tenth of the callable sequence.

Per genome (from the variant-calling pipeline of Lou et al. 2026):
  <pri.fa.gz>      reference-haplotype assembly
  <sorted.paf.gz>  minimap2 alignment of the alternate haplotype to it, sorted by target
  <hets.tsv.gz>    heterozygous SNVs: columns chrom, pos (1-based), ref, alt

CALLABLE follows paftools.js call: alignments shorter than l or with mapq < 5 are
skipped, as are secondary and inversion records; a stretch is callable where exactly
one alignment of block length >= L covers it. The default thresholds (l 10000, L 50000)
are used unless they drop more than 1% of the SNVs, in which case the permissive
setting (50, 50) the calls were made with is used. An SNV outside the mask, with a
non-ACGT triplet, or whose REF disagrees with the assembly is dropped; the script
aborts if REF agreement is below 0.95 (which means the contig names do not match).

Usage:  window_counts.py <genome> <pri.fa.gz> <sorted.paf.gz> <hets.tsv.gz>
Output: data/raw_windows/<genome>.npz (per window) and that genome's 10 rows in
        data/windows/gc_deciles.tsv
"""
import os
import subprocess
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg                                                     # noqa: E402

WIN = 100_000
MIN_CALLABLE = 20_000     # windows with less callable sequence are ignored
MIN_WINDOWS = 100         # genomes with fewer usable windows are skipped
B = "ACGT"
CODE = np.full(256, 4, np.uint8)
for _i, _ch in enumerate(B):
    CODE[ord(_ch)] = CODE[ord(_ch.lower())] = _i
COMP = np.array([3, 2, 1, 0, 4], np.uint8)
TRI32 = [a + c + b for c in "AC" for a in B for b in B]
CH96 = [(t, t[1] + ">" + x) for t in TRI32 for x in B if x != t[1]]
TCOLS = ["t_" + t for t in TRI32]
HCOLS = ["h_%s_%s" % c for c in CH96]


def _fold_index():
    m = np.full(64, -1, np.int16)
    for code in range(64):
        s = B[code // 16] + B[(code // 4) % 4] + B[code % 4]
        if s[1] not in "AC":
            s = "".join(B[3 - B.index(ch)] for ch in reversed(s))
        m[code] = TRI32.index(s)
    return m


FOLD = _fold_index()


def cov1_regions(paf, l, L, q=5):
    """Regions covered by exactly one long alignment: {contig: [(start, end), ...]}."""
    reg = {}
    ctg0, s0, e0, counted = None, 0, 0, False
    p = subprocess.Popen(["gzip", "-dc", paf], stdout=subprocess.PIPE, bufsize=1 << 20)
    for raw in p.stdout:
        t = raw.split(b"\t", 12)
        if len(t) < 12 or t[5] == b"*":
            continue
        blen, mapq = int(t[10]), int(t[11])
        if blen < l or mapq < q:
            continue
        rest = t[12] if len(t) > 12 else b""
        i = rest.find(b"tp:A:")
        if (b"s1:i:" in rest and b"s2:i:" not in rest) or (i >= 0 and rest[i + 5:i + 6] in (b"S", b"i")):
            continue
        ctg, x, end = t[5].decode(), int(t[7]), int(t[8])
        if ctg != ctg0 or x >= e0:
            if counted and e0 > s0:
                reg.setdefault(ctg0, []).append((s0, e0))
            ctg0, s0, e0, counted = ctg, x, end, blen >= L
        elif end > e0:
            if counted and x > s0:
                reg.setdefault(ctg0, []).append((s0, x))
            s0, e0, counted = e0, end, blen >= L
        elif end > s0:
            if counted and x > s0:
                reg.setdefault(ctg0, []).append((s0, x))
            s0 = end
    if counted and e0 > s0:
        reg.setdefault(ctg0, []).append((s0, e0))
    p.wait()
    return reg


def fasta_iter(fa):
    p = subprocess.Popen(["gzip", "-dc", fa], stdout=subprocess.PIPE, bufsize=1 << 22)
    name, buf = None, []
    for line in p.stdout:
        if line.startswith(b">"):
            if name is not None:
                yield name, CODE[np.frombuffer(b"".join(buf), np.uint8)]
            name, buf = line[1:].split()[0].decode(), []
        else:
            buf.append(line.rstrip())
    if name is not None:
        yield name, CODE[np.frombuffer(b"".join(buf), np.uint8)]
    p.wait()


def windows(fa, paf, hets):
    """Per-window arrays for one genome (dict of contig, start, callable, gc, tri, het)."""
    H = pd.read_csv(hets, sep="\t", dtype={"chrom": str})
    H = H[(H.ref.str.len() == 1) & (H.alt.str.len() == 1)]
    by = {c: g.sort_values("pos") for c, g in H.groupby("chrom")}
    regs = {"default": cov1_regions(paf, 10000, 50000), "permissive": cov1_regions(paf, 50, 50)}
    rows = {k: [] for k in regs}
    nin = {k: 0 for k in regs}
    agree = [0, 0]
    for name, s in fasta_iter(fa):
        n = len(s)
        if n < 3:
            continue
        code = np.full(n, -1, np.int16)
        ok = (s[:-2] < 4) & (s[1:-1] < 4) & (s[2:] < 4)
        code[1:-1] = np.where(ok, FOLD[np.minimum(16 * s[:-2].astype(np.int16) + 4 * s[1:-1] + s[2:], 63)], -1)
        w = np.arange(n, dtype=np.int32) // WIN
        nw = int(w[-1]) + 1
        g = by.get(name)
        for k, reg in regs.items():
            d = np.zeros(n + 1, np.int32)
            for a, b in reg.get(name, []):
                d[a] += 1
                d[min(b, n)] -= 1
            m = np.cumsum(d[:-1]) > 0
            if not m.any():
                continue
            call = np.bincount(w[m], minlength=nw)
            gc = np.bincount(w[m], weights=((s == 1) | (s == 2))[m], minlength=nw)
            valid = m & (code >= 0)
            tri = np.zeros((nw, 32), np.int64)
            np.add.at(tri, (w[valid], code[valid]), 1)
            het = np.zeros((nw, 96), np.int64)
            if g is not None:
                pos = g.pos.values - 1
                inb = (pos >= 1) & (pos < n - 1)
                pos = pos[inb]
                rb = CODE[np.frombuffer("".join(g.ref.values[inb]).encode(), np.uint8)]
                ab = CODE[np.frombuffer("".join(g.alt.values[inb]).encode(), np.uint8)]
                if k == "default":
                    agree[0] += int((s[pos] == rb).sum())
                    agree[1] += len(pos)
                keep = m[pos] & (code[pos] >= 0) & (s[pos] == rb) & (ab < 4) & (ab != rb)
                pos, ab = pos[keep], ab[keep]
                nin[k] += len(pos)
                cen = s[pos]
                flip = cen >= 2
                ab2, cc = np.where(flip, COMP[ab], ab), np.where(flip, COMP[cen], cen)
                np.add.at(het, (w[pos], code[pos].astype(np.int64) * 3 + ab2 - (ab2 > cc)), 1)
            idx = np.nonzero(call > 0)[0]
            rows[k].append(dict(contig=np.full(len(idx), name, object), start=idx * WIN,
                                callable=call[idx], gc=gc[idx], tri=tri[idx], het=het[idx]))
    if agree[0] < 0.95 * max(agree[1], 1):
        raise SystemExit("REF agreement %.4f: contig names or assembly version do not match"
                         % (agree[0] / max(agree[1], 1)))
    use = "default" if 1 - nin["default"] / max(nin["permissive"], 1) <= 0.01 else "permissive"
    R = rows[use]
    return {k: (np.vstack if k in ("tri", "het") else np.concatenate)([r[k] for r in R])
            for k in ("contig", "start", "callable", "gc", "tri", "het")}


def gc_deciles(genome, W):
    """Collapse windows into 10 bins of window GC holding equal callable sequence.
    Returns None if the genome has too few usable windows."""
    keep = W["callable"] >= MIN_CALLABLE
    if keep.sum() < MIN_WINDOWS:
        return None
    call = W["callable"][keep].astype(float)
    gc, het, tri = W["gc"][keep], W["het"][keep], W["tri"][keep]
    o = np.argsort(gc / call)
    dec = np.empty(len(o), int)
    dec[o] = np.minimum((np.cumsum(call[o]) / call.sum() * 10).astype(int), 9)
    rows = []
    for k in range(10):
        m = dec == k
        r = dict(genome=genome, decile=k, n_windows=int(m.sum()), callable=call[m].sum(), gc=gc[m].sum())
        r.update(zip(TCOLS, tri[m].sum(0)))
        r.update(zip(HCOLS, het[m].sum(0)))
        rows.append(r)
    return pd.DataFrame(rows)


def append(table):
    out = cfg.data("windows", "gc_deciles.tsv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    old = pd.read_csv(out, sep="\t") if os.path.exists(out) else None
    if old is not None:
        table = pd.concat([old[~old.genome.isin(table.genome)], table])
    table.sort_values(["genome", "decile"]).to_csv(out, sep="\t", index=False)


if __name__ == "__main__":
    genome, fa, paf, hets = sys.argv[1:5]
    W = windows(fa, paf, hets)
    os.makedirs(cfg.data("raw_windows"), exist_ok=True)
    np.savez_compressed(cfg.data("raw_windows", genome + ".npz"), **{k: (v.astype(str) if k == "contig" else v)
                                                                      for k, v in W.items()})
    T = gc_deciles(genome, W)
    if T is None:
        raise SystemExit("%s: fewer than %d windows with >= %d callable bases" % (genome, MIN_WINDOWS, MIN_CALLABLE))
    append(T)
