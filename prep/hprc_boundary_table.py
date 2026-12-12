"""Boundary heterozygosity of the HPRC haplotypes (data/hprc/, analysis/12_human_length_curve.py).

Inputs
  * UCSC hg38.fa.gz
  * a table of single-base alleles (chrom, pos, ref, alt, ac, an; header line) from the HPRC
    year-1 Minigraph-Cactus VCF on GRCh38 (hprc-v1.1-mc-grch38.raw.vcf.gz, 44 samples plus
    CHM13), one row per alternate allele with single-base REF and ALT:

      bcftools query -f '%CHROM\\t%POS\\t%REF\\t%ALT\\t%AC\\t%AN\\n' hprc-v1.1-mc-grch38.raw.vcf.gz \\
        | awk -F'\\t' '{n=split($4,A,","); split($5,C,",");
                       if ($3 !~ /^[ACGT]$/) next;
                       for (i=1;i<=n;i++) if (A[i] ~ /^[ACGT]$/) print $1"\\t"$2"\\t"$3"\\t"A[i]"\\t"C[i]"\\t"$6}' \\
        | LC_ALL=C sort -u

For each boundary cell (type, direction, n, m) of hg38: `boundaries`, the number of
boundaries (those with n + m < 5 counted 1 in 50, weight 50), and over sites with AN >= 40,
H_sum, the summed probability that two haplotypes drawn at random differ with one carrying
the extension allele and the other not: with e the extension-allele frequency and s the
summed frequency of all alternates at the site, H = 1 - (1-s)^2 - e^2 - (s-e)^2. Only the
extension allele counts, so a site is scored like one diploid genome compared between its
haplotypes, the quantity measured in the other species. H2_sum (for SEs) and n_var
(extension alleles observed) are also written.

Arms are not capped: boundary_cells_uncapped.tsv has every cell, boundary_cells.tsv the
cells with both arms <= 20 bp, the range tabulated for the other 549 genomes. The genome is
scanned in 5 Mb chunks so that the run arrays of one chromosome never exist at once.

Usage: python prep/hprc_boundary_table.py <hg38.fa.gz> <alleles.tsv.gz> [outdir] [contig ...]
"""
import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg                                                     # noqa: E402
from prep import boundary_annotation as ba                               # noqa: E402

AN_MIN, CAP = 40, 20
CHUNK, PAD = 5_000_000, 5_000
SUB, KEEP_ALL = ba.SUBSAMPLE, ba.KEEP_ALL
assert CHUNK % SUB == 0 and PAD % SUB == 0

fasta, alleles = sys.argv[1:3]
outdir = sys.argv[3] if len(sys.argv) > 3 else cfg.data("hprc")
only = set(sys.argv[4:])

V = pd.read_csv(alleles, sep="\t", dtype={"chrom": str})
V = V[(V.an >= AN_MIN) & (V.ac > 0)].dropna(subset=["pos"])
V["pos"] = V.pos.astype(np.int64)
bychrom = {c: g for c, g in V.groupby("chrom")}
ba.NMAX = ba.NCAP = 100000            # no cap; every boundary is tabulated and weights
ba.SUBSAMPLE = 1                      # are applied below, so that variants at unsampled
anc, num, ok, bad = [], [], 0, 0      # short boundaries are not attached to them

for name, seq in ba.contigs(fasta):
    if only and name not in only:
        continue
    a = ba.encode(seq)
    L = len(a)
    t = bychrom.get(name)
    vp = np.empty(0, np.int64)
    if t is not None and len(t):
        p0 = t.pos.values - 1
        inb = (p0 >= 0) & (p0 < L)
        ref = np.frombuffer(t.ref.str.cat().encode(), np.uint8)
        alt = np.frombuffer(t.alt.str.cat().encode(), np.uint8)
        ok += int((a[p0[inb]] == ref[inb]).sum()); bad += int((a[p0[inb]] != ref[inb]).sum())
        fr = t.ac.values / t.an.values
        inv = np.unique(p0, return_inverse=True)[1]
        tot = np.bincount(inv, weights=fr)[inv]             # all alternates at the site
        o = np.argsort(p0, kind="stable")
        vp, valt, vfr, vs = p0[o], alt[o], fr[o], tot[o]
    for s in range(0, L, CHUNK):
        lo = max(0, s - PAD)
        bt = ba.boundary_table(a[lo:min(L, s + CHUNK + PAD)])
        if bt is None:
            continue
        pos = bt[0].astype(np.int64) + lo
        core = (pos >= s) & (pos < min(L, s + CHUNK))
        pos, gi, di, extb = pos[core], bt[1][core], bt[2][core], bt[5][core]
        nn, mm = bt[3][core].astype(np.int64), bt[4][core].astype(np.int64)
        if len(nn) and max(nn.max(), mm.max()) >= PAD - 100:
            raise SystemExit("a run reaches the chunk pad on %s" % name)
        w = np.where(nn + mm < KEEP_ALL, np.where(pos % SUB == 0, SUB, 0), 1)
        sel = w > 0
        anc.append(pd.DataFrame(dict(g=gi[sel], d=di[sel], n=nn[sel], m=mm[sel], w=w[sel])))
        if not len(vp):
            continue
        ro = np.argsort(pos, kind="stable")                 # join alleles to boundaries by position
        rp = pos[ro]
        a0 = np.searchsorted(rp, vp, "left")
        cnt = np.searchsorted(rp, vp, "right") - a0
        if not cnt.any():
            continue
        vi = np.repeat(np.arange(len(vp)), cnt)
        ri = ro[np.repeat(a0, cnt) + np.arange(len(vi)) - np.repeat(np.cumsum(cnt) - cnt, cnt)]
        ext = valt[vi] == extb[ri]
        vi, ri = vi[ext], ri[ext]
        sv, pe = np.minimum(vs[vi], 1.0), np.minimum(vfr[vi], 1.0)
        H = np.maximum(1.0 - (1.0 - sv) ** 2 - pe ** 2 - np.maximum(sv - pe, 0.0) ** 2, 0.0)
        num.append(pd.DataFrame(dict(g=gi[ri], d=di[ri], n=nn[ri], m=mm[ri], H=H, H2=H * H, one=1)))
    sys.stderr.write("  %s\n" % name)

agree = ok / max(ok + bad, 1)
if agree < 0.95:
    raise SystemExit("REF agreement %.4f: the allele table is not on this assembly" % agree)
A = pd.concat(anc).groupby(["g", "d", "n", "m"]).w.sum().rename("boundaries")
N = (pd.concat(num).groupby(["g", "d", "n", "m"])[["H", "H2", "one"]].sum()
     .rename(columns=dict(H="H_sum", H2="H2_sum", one="n_var")))
T = A.to_frame().join(N, how="left").fillna(0.0).reset_index()
T["grp"] = [ba.GROUPS[int(x)] for x in T.g]
T["dir"] = [ba.DIRS[int(x)] for x in T.d]
T["n_var"] = T.n_var.astype(int)
T = T.sort_values(["grp", "dir", "n", "m"]).reset_index(drop=True)
T[["grp", "dir", "n", "m", "boundaries", "H_sum", "H2_sum", "n_var"]].to_csv(
    os.path.join(outdir, "boundary_cells_uncapped.tsv"), sep="\t", index=False)
T[(T.n <= CAP) & (T.m <= CAP)][["grp", "dir", "n", "m", "boundaries", "n_var", "H_sum"]].to_csv(
    os.path.join(outdir, "boundary_cells.tsv"), sep="\t", index=False)
print("REF agreement %.4f; %d cells, %d with both arms <= %d" %
      (agree, len(T), ((T.n <= CAP) & (T.m <= CAP)).sum(), CAP))
