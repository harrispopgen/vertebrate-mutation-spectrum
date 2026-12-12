"""Are hypermutable homopolymer boundaries real mutations or errors? (Supplementary Fig. 4)

The two explanations predict opposite frequency spectra. A spurious allele from a
mis-assembled or mis-aligned haplotype is private, so a class enriched for errors has
an excess of singletons. A class that really mutates fast is hit repeatedly on
independent lineages, so its singletons are depleted. Boundary classes ((X, Y, n, m)
cells) are therefore binned by their own heterozygosity, on a log scale shared by
boundary SNVs and 1 bp length changes of the receding run, and the folded spectrum and
singleton proportion are computed per bin. The genome-wide SNV spectrum, folded the
same way, shows what an ordinary spectrum looks like in this sample.

Spectra are folded on the minor allele at AN = 88 haplotypes. Folding caps the derived
frequency at AN/2, so it understates the singleton depletion of a recurrently mutating
class. Cell heterozygosity is the mean minor-allele count per boundary divided by the
cell's mean number of covered haplotypes.

Input: data/hprc/boundary_maf_sfs.tsv. Alleles were read directly from the columns of
the HPRC Minigraph-Cactus multiple alignment at every X^n Y^m boundary of GRCh38, with
no variant caller: a substitution is a haplotype carrying the extending base at the
first base of the receding run, and a 1 bp deletion or insertion is a haplotype whose
receding run, counted in non-gap characters across the tract, is one base shorter or
longer than the reference's (so gap placement within the run does not matter).
Boundaries of total length below 5 were sampled 1 in 50 and weighted by 50. The
alignment scanner that made this table is not part of this repository; the genome-wide
baseline (data/hprc/background_sfs.tsv) is from prep/hprc_boundary_table.py.

Output: results/boundary_sfs_by_mutability.csv  folded spectrum per kind and bin (long format)
        results/boundary_sfs_by_mutability_summary.csv  per kind and bin: singleton proportion
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
import config as cfg

AN, NBIN, MIN_POLY = 88, 6, 400
CELL = ["grp", "dir", "n", "m"]

S = pd.read_csv(cfg.data("hprc", "boundary_maf_sfs.tsv"), sep="\t")
S["mac"] = np.minimum(S.allele_count, AN - S.allele_count).clip(lower=0)   # counts above AN are not folded
S["poly"] = S.boundaries * (S.mac >= 1)
S["sing"] = S.boundaries * (S.mac == 1)
S["mac_sum"] = S.boundaries * S.mac
S["an_sum"] = S.boundaries * S.mean_an
C = S.groupby(["kind"] + CELL, as_index=False)[["poly", "sing", "mac_sum", "an_sum"]].sum()
C["het"] = C.mac_sum / C.an_sum.clip(lower=1)
C = C[(C.poly >= MIN_POLY) & (C.het > 0)].copy()
edges = np.geomspace(np.percentile(C.het, 1), np.percentile(C.het, 99), NBIN + 1)
C["bin"] = np.clip(np.digitize(C.het, edges) - 1, 0, NBIN - 1)


def fold(mac, w):
    h = np.bincount(mac, weights=w, minlength=AN // 2 + 1)[1:]
    return h / h.sum()


bg = pd.read_csv(cfg.data("hprc", "background_sfs.tsv"), sep="\t")
BG = fold(np.minimum(bg.ac, AN - bg.ac).clip(lower=0).values, bg["count"].values)
x = np.arange(1, AN // 2 + 1)
spec = [pd.DataFrame(dict(kind="genome-wide SNVs", bin=-1, minor_allele_count=x, proportion=BG))]
summ = [dict(kind="genome-wide SNVs", bin=-1, singleton_frac=BG[0])]
P = S[S.mac >= 1].merge(C[["kind"] + CELL + ["bin"]], on=["kind"] + CELL)
for (kind, b), c in C.groupby(["kind", "bin"]):
    n = c.poly.sum()
    if n < MIN_POLY:
        continue
    p = P[(P.kind == kind) & (P.bin == b)]
    spec.append(pd.DataFrame(dict(kind=kind, bin=b, minor_allele_count=x,
                                  proportion=fold(p.mac.values, p.boundaries.values))))
    f = c.sing.sum() / n
    summ.append(dict(kind=kind, bin=b, het_lo=edges[b], het_hi=edges[b + 1],
                     het_mid=np.sqrt(edges[b] * edges[b + 1]), cells=len(c), polymorphic=int(n),
                     singleton_frac=f, singleton_se=np.sqrt(f * (1 - f) / n)))
pd.concat(spec).to_csv(cfg.out("boundary_sfs_by_mutability.csv"), index=False)
O = pd.DataFrame(summ)
O.to_csv(cfg.out("boundary_sfs_by_mutability_summary.csv"), index=False)
print(O.to_string(index=False, float_format=lambda v: "%.4g" % v))
