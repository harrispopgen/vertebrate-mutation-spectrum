"""Triplet SNV counts for colon crypts of one species of Cagan et al. 2022
(data/somatic/cagan_soma/, analysis/13_soma_germline_match.py).

Inputs (Cagan et al. 2022, Nature 604:517; calls and callable regions are in the paper's
code and data release, github.com/baezortega/CrossSpecies2021 and its Zenodo archive):
  <calls dir>      FinalCalls_Subs_<crypt>.txt, one per crypt (columns Chr, Start, End, Ref, Alt, ...)
  <reference>      the assembly the species was called on, one FASTA
  <masks dir>      <crypt>.bed.gz, the callable regions of each analyzed crypt (0-based,
                   half-open), exported from CallableGenome.RData
  <manifest>       TSV with columns sample (crypt) and species

Three choices follow the original study rather than the raw files. Only crypts with a
callable mask are used: those are the 208 the authors analyzed after dropping polyclonal
and abnormal-burden crypts, and the 41 others hold 14% of all calls. A call found in
several crypts of an individual is counted once, since it is one mutation in a shared
ancestor. And a reference triplet counts as a target in proportion to the fraction of the
species' crypts in which its center base is callable, so that targets have the
composition of where calls could be made; CpG sites are 1-3 points less callable than
average, so whole-genome targets would understate CpG rates.

Output columns: triplet (center A or C), mutation_type, observed, targets.

Usage: python prep/cagan_counts.py <species> <calls dir> <reference.fa.gz> <masks dir> <manifest.tsv> [out.tsv]
"""
import os
import sys
import glob
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg                                                     # noqa: E402
from prep.boundary_annotation import contigs                             # noqa: E402

sp, calls_dir, fasta, masks, manifest = sys.argv[1:6]
out = sys.argv[6] if len(sys.argv) > 6 else cfg.data("somatic", "cagan_soma", sp + ".tsv")
CODE = np.full(256, 4, np.uint8)
for _i, _b in enumerate("ACGT"):
    CODE[ord(_b)] = CODE[ord(_b.lower())] = _i
COMP = str.maketrans("ACGT", "TGCA")

m = pd.read_csv(manifest, sep="\t")
crypts = list(m.loc[m.species == sp, "sample"])
if not crypts:
    raise SystemExit("no callable masks for " + sp)

# calls of the analyzed crypts, identical calls collapsed
d = pd.concat([pd.read_csv(f, sep="\t", usecols=[0, 1, 3, 4], names=["chrom", "pos", "ref", "alt"],
                           header=0, dtype={0: str}, low_memory=False)
               for f in sorted(glob.glob(os.path.join(calls_dir, "*")))
               if os.path.basename(f)[len("FinalCalls_Subs_"):-4] in crypts], ignore_index=True)
d["ref"], d["alt"] = d.ref.astype(str).str.upper(), d.alt.astype(str).str.upper()
d = d[d.ref.str.len().eq(1) & d.alt.str.len().eq(1)]
d["pos"] = pd.to_numeric(d.pos, errors="coerce")
d = d.dropna(subset=["pos"]).astype({"pos": np.int64}).drop_duplicates(["chrom", "pos", "ref", "alt"])
calls = {c: g for c, g in d.groupby("chrom")}

# callable depth per contig as +1/-1 events at interval starts/ends
ev = {}
for s in crypts:
    b = pd.read_csv(os.path.join(masks, s + ".bed.gz"), sep="\t", header=None, names=["c", "s", "e"],
                    dtype={"c": str, "s": np.int64, "e": np.int64})
    for c, g in b.groupby("c", sort=False):
        ev.setdefault(c, []).append((g.s.values, g.e.values))


def pick(name, table):
    return name if name in table else (name[3:] if name.startswith("chr") and name[3:] in table else None)


def callable_fraction(name, L):
    w = np.zeros(L + 1, np.float32)
    key = pick(name, ev)
    if key is not None:
        for st, en in ev[key]:
            np.add.at(w, np.minimum(st, L), 1)
            np.add.at(w, np.minimum(en, L), -1)
    return np.cumsum(w, dtype=np.float32)[:L] / len(crypts)


tot = np.zeros(125)
mut, ok, bad = {}, 0, 0
for name, seq in contigs(fasta):
    a = CODE[np.frombuffer(seq.encode("ascii", "replace"), np.uint8)]
    if len(a) < 3:
        continue
    w = callable_fraction(name, len(a))[1:-1]
    idx = a[:-2].astype(np.int16) * 25 + a[1:-1] * 5 + a[2:]
    for i in range(0, len(idx), 20_000_000):               # float64 weights in chunks
        tot += np.bincount(idx[i:i + 20_000_000], weights=w[i:i + 20_000_000].astype(np.float64),
                           minlength=125)
    key = pick(name, calls)
    if key is None:
        continue
    t = calls[key]
    p = t.pos.values - 1
    inb = (p >= 1) & (p < len(a) - 1)
    for pp, r, al in zip(p[inb], t.ref.values[inb], t.alt.values[inb]):
        x, y, z = a[pp - 1], a[pp], a[pp + 1]
        if 4 in (x, y, z):
            continue
        if "ACGT"[y] != r:
            bad += 1
            continue
        ok += 1
        tri = "ACGT"[x] + r + "ACGT"[z]
        if r in "GT":
            tri, r, al = tri.translate(COMP)[::-1], r.translate(COMP), al.translate(COMP)
        mut[(tri, r + ">" + al)] = mut.get((tri, r + ">" + al), 0) + 1
if ok / max(ok + bad, 1) < 0.95:
    raise SystemExit("%s: REF agreement %.4f, wrong assembly or contig names" % (sp, ok / max(ok + bad, 1)))

tg = {}
for i in np.flatnonzero(tot):
    x, y, z = i // 25, (i // 5) % 5, i % 5
    if 4 in (x, y, z):
        continue
    tri = "ACGT"[x] + "ACGT"[y] + "ACGT"[z]
    tri = tri.translate(COMP)[::-1] if tri[1] in "GT" else tri
    tg[tri] = tg.get(tri, 0.0) + tot[i]
rows = [(tri, "%s>%s" % (tri[1], al), mut.get((tri, "%s>%s" % (tri[1], al)), 0), round(tg[tri], 3))
        for tri in sorted(tg) for al in "ACGT" if al != tri[1]]
pd.DataFrame(rows, columns=["triplet", "mutation_type", "observed", "targets"]).to_csv(out, sep="\t", index=False)
print("%s: %d crypts, %d SNVs, REF agreement %.4f" % (sp, len(crypts), ok, ok / (ok + bad)))
