"""Homopolymer boundaries of a sequence, and which SNV calls are boundary extensions.

A boundary is two adjacent homopolymer runs X^n Y^m (X != Y) and the event of interest
is an extension, X^n Y^m -> X^(n+1) Y^(m-1): the first base of the receding run changes
to the base of the extending run. Each pair of adjacent runs gives two boundaries, one
per run that could extend. A boundary is labeled on the strand where the extending
base X is A or G: type XY in AC, AG, AT, GA, GC, GT (Y the receding base), and direction
3prime if on that strand the receding run lies 3' of the extending run (X^n Y^m), 5prime
if it lies 5' (Y^m X^n). n is always the extending arm and m the receding arm.

Every boundary table in the paper (the 550 genomes, HPRC, the somatic sets) comes from
boundary_table() so that they share its rules:
  * arms longer than NMAX are skipped (set NMAX = NCAP large for an uncapped table);
  * boundaries with n + m < KEEP_ALL are sampled 1 in SUBSAMPLE by position and carry
    weight SUBSAMPLE, which keeps genome-wide tables small. Target counts are therefore
    weighted while mutations must be counted exactly: use classify() for calls;
  * gap fills are masked: a receding run of 1 flanked by the extending base on its
    other side (X^n Y X) would merge two runs, a different event with a higher rate;
  * CpG transitions are masked (C>T before G, G>A after C), so deamination is not
    counted as an extension.

Run this file for a self-test of the rules on small sequences.
"""
import gzip
import numpy as np

NMAX, NCAP = 20, 20
KEEP_ALL, SUBSAMPLE = 5, 50
HALF = 60                      # classify() window; far beyond the reach of NMAX-long arms
A, C, G, T = (ord(x) for x in "ACGT")
BASES = [A, C, G, T]
GROUPS = ["AC", "AG", "AT", "GA", "GC", "GT"]
DIRS = ["3prime", "5prime"]
CMP = np.zeros(256, np.uint8)
CMP[[A, C, G, T]] = [T, G, C, A]
BASE_LUT = np.zeros(256, bool)
BASE_LUT[BASES] = True
GRP_LUT = np.full((256, 256), 255, np.uint8)
DIR_LUT = np.zeros((256, 256), np.uint8)
for _x in BASES:
    for _y in BASES:
        if _x != _y:
            _fwd = chr(_x) in "AG"
            _lab = chr(_x) + chr(_y) if _fwd else chr(CMP[_x]) + chr(CMP[_y])
            GRP_LUT[_x, _y] = GROUPS.index(_lab) if _lab in GROUPS else 255
            DIR_LUT[_x, _y] = 0 if _fwd else 1


def boundary_table(a):
    """a: uint8 array of upper-case ASCII bases. Returns None or arrays
    (pos, type index, direction index, n, m, extending base, reference base, weight),
    one entry per boundary, pos being the 0-based position that mutates."""
    L = len(a)
    chg = np.flatnonzero(a[1:] != a[:-1]) + 1
    st = np.concatenate(([0], chg)); en = np.concatenate((chg, [L]))
    bs = a[st]; rl = en - st
    b1, b2 = bs[:-1], bs[1:]
    l1, l2 = rl[:-1], rl[1:]
    pf, pl = st[1:], en[:-1] - 1
    valid = (BASE_LUT[b1] & BASE_LUT[b2] & (b1 != b2)
             & (l1 <= NMAX) & (l2 <= NMAX) & (pl >= 3) & (pf + l2 + 2 < L))
    idx = np.flatnonzero(valid)
    if not len(idx):
        return None
    P, Q, L1, L2, PF, PL = (b1[idx], b2[idx], l1[idx], l2[idx], pf[idx], pl[idx])
    out = []
    for fs in (0, 1):
        if fs == 0:                      # left run extends into the first base of the right run
            pos, X, Y, nf, ns = PF, P, Q, L1, L2
            beyond = a[np.minimum(PF + L2, L - 1)]
            gap = (L2 == 1) & (beyond == P)
            extb, refb = P, Q
        else:                            # right run extends into the last base of the left run
            pos, X, Y, nf, ns = PL, CMP[Q], CMP[P], L2, L1
            beyond = a[np.maximum(PL - L1, 0)]
            gap = (L1 == 1) & (beyond == Q)
            extb, refb = Q, P
        # subsample before masking: the criteria are independent, and 91% of boundaries are short
        nn_all = np.minimum(nf, NCAP)
        mm_all = np.minimum(ns, NCAP)
        short_all = (nn_all.astype(np.int32) + mm_all) < KEEP_ALL
        pi_ = np.flatnonzero((~short_all) | ((pos % SUBSAMPLE) == 0))
        if not len(pi_):
            continue
        pos_, X_, Y_ = pos[pi_], X[pi_], Y[pi_]
        extb_, refb_, gap_ = extb[pi_], refb[pi_], gap[pi_]
        nn = nn_all[pi_].astype(np.int16); mm = mm_all[pi_].astype(np.int16)
        short = short_all[pi_]
        nxt = a[np.minimum(pos_ + 1, L - 1)]; prv = a[np.maximum(pos_ - 1, 0)]
        cpg = (((refb_ == C) & (extb_ == T) & (nxt == G)) |
               ((refb_ == G) & (extb_ == A) & (prv == C)))
        k = np.flatnonzero((~gap_) & (~cpg) & (GRP_LUT[X_, Y_] != 255))
        if not len(k):
            continue
        w = np.ones(len(k), np.int32)
        w[short[k]] = SUBSAMPLE
        out.append((pos_[k], GRP_LUT[X_[k], Y_[k]], DIR_LUT[X_[k], Y_[k]], nn[k], mm[k],
                    extb_[k], refb_[k], w))
    if not out:
        return None
    return tuple(np.concatenate([o[i] for o in out]) for i in range(8))


def classify(a, positions):
    """Boundaries at specific 0-based positions of `a`, without subsampling: a list of
    (index into positions, type, direction, n, m, extending base). The table is built on
    a +-HALF window around each position rather than on the whole sequence. A position
    can be the mutating base of two boundaries (the run on each side could extend)."""
    global SUBSAMPLE
    keep, SUBSAMPLE = SUBSAMPLE, 1
    try:
        out, L = [], len(a)
        for i, p in enumerate(positions):
            if p < 0 or p >= L:
                continue
            lo = max(0, p - HALF)
            bt = boundary_table(a[lo:min(L, p + HALF + 1)])
            if bt is None:
                continue
            pos, gi, di, nn, mm, extb = bt[:6]
            for s in np.flatnonzero(pos == (p - lo)):
                out.append((i, GROUPS[int(gi[s])], DIRS[int(di[s])],
                            int(nn[s]), int(mm[s]), int(extb[s])))
        return out
    finally:
        SUBSAMPLE = keep


def contigs(path):
    """(name, sequence) for each record of a FASTA, gzipped or not."""
    name, parts = None, []
    with (gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)) as f:
        for line in f:
            if line[0] == ">":
                if name:
                    yield name, "".join(parts)
                name, parts = line[1:].split()[0], []
            else:
                parts.append(line.strip())
    if name:
        yield name, "".join(parts)


def encode(seq):
    return np.frombuffer(seq.upper().encode("ascii", "replace"), np.uint8)


def annotate_calls(calls, fasta, kmin=8, mmin=2, min_ref_agreement=0.95):
    """Per-call flags for a table of SNVs (chrom, pos 1-based, ref, alt) on `fasta`:
    ref_ok (REF equals the assembly base), cpg_ct (C>T at CpG, either strand) and
    long_boundary (extension at a boundary with n + m >= kmin, m >= mmin). Contig names
    are matched with or without a "chr" prefix. A wrong build or coordinate offset would
    not crash, it would silently empty the boundary counts, so REF agreement is enforced."""
    import pandas as pd
    d = calls[["chrom", "pos", "ref", "alt"]].copy()
    d["chrom"] = d.chrom.astype(str)
    d["ref"], d["alt"] = d.ref.astype(str).str.upper(), d.alt.astype(str).str.upper()
    d = d[d.ref.isin(list("ACGT")) & d.alt.isin(list("ACGT")) & (d.ref != d.alt)]
    for c in ("ref_ok", "cpg_ct", "long_boundary"):
        d[c] = False
    byc = {c: g.index.values for c, g in d.groupby("chrom")}
    seen = np.zeros(len(d), bool)
    loc = pd.Series(np.arange(len(d)), index=d.index)
    flags = np.zeros((len(d), 3), bool)
    for name, seq in contigs(fasta):
        key = name if name in byc else (name[3:] if name.startswith("chr") and name[3:] in byc
                                        else ("chr" + name if "chr" + name in byc else None))
        if key is None:
            continue
        a = encode(seq)
        ix = loc[byc[key]].values
        p0 = d.pos.values[ix].astype(np.int64) - 1
        ok = (p0 >= 0) & (p0 < len(a))
        ix, p0 = ix[ok], p0[ok]
        ref = np.frombuffer("".join(d.ref.values[ix]).encode(), np.uint8)
        alt = np.frombuffer("".join(d.alt.values[ix]).encode(), np.uint8)
        seen[ix] = True
        good = a[p0] == ref
        nxt = a[np.minimum(p0 + 1, len(a) - 1)]; prv = a[np.maximum(p0 - 1, 0)]
        flags[ix, 0] = good
        flags[ix, 1] = good & (((ref == C) & (alt == T) & (nxt == G)) |
                               ((ref == G) & (alt == A) & (prv == C)))
        for i, g, dr, n, m, extb in classify(a, p0):
            if good[i] and alt[i] == extb and n + m >= kmin and m >= mmin:
                flags[ix[i], 2] = True
    agree = flags[seen, 0].mean() if seen.any() else 0.0
    if agree < min_ref_agreement:
        raise SystemExit("REF agreement %.4f on %s: wrong build, coordinates or contig names"
                         % (agree, fasta))
    d["ref_ok"], d["cpg_ct"], d["long_boundary"] = flags[:, 0], flags[:, 1], flags[:, 2]
    return d


def _selftest():
    def ev(s):
        bt = boundary_table(encode(s))
        return set() if bt is None else {
            (int(p), GROUPS[g] + DIRS[d][0], int(n), int(m), chr(e))
            for p, g, d, n, m, e, r, w in zip(*bt)}
    pad = "CAGTCAGT"
    # A^6 C^3: A extends into the first C; C extends into the last A, which on the other
    # strand is G^3 extending into T^6 lying 3' of it
    assert {x for x in ev(pad + "AAAAAACCC" + "TGACTGAC") if x[2] + x[3] == 9} == \
        {(14, "AC3", 6, 3, "A"), (13, "GT3", 3, 6, "C")}
    # gap fill A^5 C A^5: neither A run may extend into the lone C
    assert not [x for x in ev(pad + "AAAAACAAAAA" + "TGTCTGAC") if x[0] == 13]
    # CpG: T run extending into the C of a CG is masked, the reverse (C into T) is kept
    e = ev(pad + "TTTTTTCGATCA" + "GTCAGTCA")
    assert not [x for x in e if x[0] == 14] and [x for x in e if x[0] == 13]
    # classify agrees with the full table at k >= KEEP_ALL on a random sequence
    rng = np.random.default_rng(0)
    a = encode("".join(rng.choice(list("ACGT"), 20000, p=[.4, .1, .1, .4])))
    bt = boundary_table(a)
    full = sorted((int(p), GROUPS[g], DIRS[d], int(n), int(m)) for p, g, d, n, m in zip(*bt[:5])
                  if n + m >= KEEP_ALL and 200 < p < 19800)
    got = sorted((int(p), g, dr, n, m) for i, g, dr, n, m, e in
                 classify(a, np.arange(201, 19800)) if n + m >= KEEP_ALL
                 for p in [201 + i])
    assert full == got and len(full) > 1000
    print("boundary_annotation self-test passed (%d boundaries compared)" % len(full))


if __name__ == "__main__":
    _selftest()
