"""Mutation classes.

The input tables use 96 strand-folded channels with C- or A-centered triplets
(`triplet`, `mutation_type` such as ACG, C>T). Heterozygous sites are unpolarized: the
reference haplotype's allele is arbitrary, so a channel and its mirror (ACG C>T and
ATG T>C, the latter stored as CAT A>G) record the same events. Pooling mirrors leaves
52 classes: 16 C<>T, 16 C<>A, 10 C<>G, 10 T<>A.
"""
from functools import lru_cache

_COMP = dict(zip("ACGT", "TGCA"))


def revcomp(s):
    return "".join(_COMP[c] for c in reversed(s))


@lru_cache(maxsize=None)
def het_class(triplet, mutation_type):
    """Label of the unpolarized class, e.g. ('CAT', 'A>G') -> 'A[C>T]G'.

    Of the four equivalent descriptions (two strands x two polarities) the label is the
    one with reference center C, or T>A for the A:T<>T:A classes; ties go to the
    alphabetically first label."""
    a = triplet
    b = triplet[0] + mutation_type[2] + triplet[2]
    best = None
    for x, y in ((a, b), (b, a), (revcomp(a), revcomp(b)), (revcomp(b), revcomp(a))):
        if x[1] == "C":
            rank = 0
        elif x[1] == "T" and y[1] == "A":
            rank = 1
        else:
            continue
        key = (rank, "%s[%s>%s]%s" % (x[0], x[1], y[1], x[2]))
        best = key if best is None or key < best else best
    return best[1]


TYPES = ["CpG", "Ts", "CA", "CG", "TA"]
TYPE_LABEL = {"CpG": "CpG transitions", "Ts": "non-CpG transitions", "CA": "C↔A / T↔G",
              "CG": "C↔G", "TA": "T↔A"}


def class_type(label):
    """One of the five display types for a 52-class label such as 'A[C>T]G'."""
    mt = label[2:5]
    if mt == "C>T":
        return "CpG" if label[6] == "G" else "Ts"
    return {"C>A": "CA", "C>G": "CG", "T>A": "TA"}[mt]


def is_boundary_class(label):
    """True for the 8 classes X[Y>X]Y / X[X>Y]Y that a double-slippage event can produce."""
    l, ref, alt, r = label[0], label[2], label[4], label[6]
    return (alt == l and ref == r) or (ref == l and alt == r)
