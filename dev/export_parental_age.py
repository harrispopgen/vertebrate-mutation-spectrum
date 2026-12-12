"""AUTHOR-SIDE ONLY. Per-trio de novo mutation counts by mutation class, for
analysis/11_parental_age.py.

Human: Halldorsson et al. 2019 (Science 363:eaau1043), Data S5 (DNMs; GRCh38) and Data S7
(parental ages at conception). Each SNV was annotated with its reference trinucleotide
from hg38; rows whose stored reference base disagrees with hg38 are dropped, as are
probands without both parental ages.
Dog: Zhang et al. 2025 (Genome Biology 26:305), the per-DNM table with pedigree and
parental ages (days; converted to years here).

Each DNM is assigned to one of the 52 unpolarized classes (DNMs are polarized, but the
species spectra are not, so the same fold is applied). Output: one row per trio with
father_age, mother_age (years) and 52 counts. Trios are numbered in the sort order of
their original identifiers, which are not carried over.

    data/external/decode_trio_class_counts.tsv
    data/external/dog_trio_class_counts.tsv
"""
import os
import sys
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mutspec.classes import het_class                                      # noqa: E402

DECODE = os.path.expanduser("~/Dropbox/DECODE_muts")
DOG = os.path.expanduser("~/dog10k_spectra/dnm/.dnms_with_ped.tsv")
OUT = os.path.join(ROOT, "data", "external")
os.makedirs(OUT, exist_ok=True)


def human():
    d = pd.read_csv(DECODE + "/aau1043_datas5_with_context.tsv", sep="\t", comment="#", low_memory=False)
    a = (pd.read_csv(DECODE + "/aau1043_datas7.tsv", sep="\t", comment="#")
         .dropna(subset=["Father_age", "Mother_age"]).drop_duplicates("Proband_id").set_index("Proband_id"))
    d = d[d.Proband_id.isin(a.index) & d.Trinuc.str.len().eq(3)]
    d = d[d.Trinuc.str[1] == d.Ref]
    return pd.DataFrame({"trio": d.Proband_id.values,
                         "cls": [het_class(t, r + ">" + x) for t, r, x in zip(d.Trinuc, d.Ref, d.Alt)],
                         "father_age": d.Proband_id.map(a.Father_age).values,
                         "mother_age": d.Proband_id.map(a.Mother_age).values})


def dog():
    d = pd.read_csv(DOG, sep="\t")
    d = d[d.ctx.str.len().eq(7)]                       # SNVs, written like A[T>C]C
    return pd.DataFrame({"trio": d.child.values,
                         "cls": [het_class(c[0] + c[2] + c[6], c[2:5]) for c in d.ctx],
                         "father_age": d.father_age.values / 365.25,
                         "mother_age": d.mother_age.values / 365.25})


for name, d in (("decode", human()), ("dog", dog())):
    n = d.groupby(["trio", "cls"]).size().unstack(fill_value=0).sort_index()
    assert n.shape[1] == 52, n.shape
    ages = d.groupby("trio")[["father_age", "mother_age"]].first().reindex(n.index)
    assert (d.groupby("trio").father_age.nunique() == 1).all()
    T = pd.concat([ages, n], axis=1).reset_index(drop=True)
    T.index.name = "trio"
    T.to_csv("%s/%s_trio_class_counts.tsv" % (OUT, name), sep="\t", float_format="%.10g")
    print("%s: %d DNMs in %d trios" % (name, int(n.values.sum()), len(T)))
