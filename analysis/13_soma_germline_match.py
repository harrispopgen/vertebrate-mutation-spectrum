"""Is a species' colon somatic spectrum closer to its own germline spectrum than to
other species' germline spectra?

Fifteen mammals have colon-crypt SNVs (Cagan et al. 2022). Each is paired with a
germline spectrum: the same species where the panel (or a dedicated assembly pair) has
one, otherwise the closest relative (data/somatic/cagan_partners.tsv). Both spectra are
built the same way: per-channel rate with a pseudocount of 0.5, over the triplet counts
of the genome the SNVs were called on (for the crypts, weighted by the fraction of
crypts in which each site was callable), rescaled to hg38 composition, folded to the 52
classes, CLR transformed. The statistic is the mean Aitchison distance between each
soma and its own partner; the null permutes partners among the 15 somata.

`--sub` takes germline partners from the subsampled count tables instead of the full ones.

Output: results/soma_germline_distances.csv (15 x 15), results/soma_germline_match.csv
"""
import _path  # noqa: F401
import sys
import numpy as np
import pandas as pd
import config as cfg
from mutspec import io
from mutspec.classes import het_class
from mutspec.spectrum import clr

NPERM, PSEUDO = 20000, 0.5
KIND = "sub" if "--sub" in sys.argv else "full"
hum = io.hg38_triplets()


def spectrum(d):
    """52-class humanized shares from a (triplet, mutation_type, observed, targets) table."""
    tg = d.drop_duplicates("triplet").set_index("triplet").targets.astype(float)
    ch = d.groupby(["triplet", "mutation_type"])["observed"].sum().reset_index()
    w = (ch["observed"] + PSEUDO) / tg.reindex(ch.triplet).values * hum.reindex(ch.triplet).values
    s = w.groupby([het_class(t, m) for t, m in zip(ch.triplet, ch.mutation_type)]).sum()
    return s / s.sum()


P = pd.read_csv(cfg.data("somatic", "cagan_partners.tsv"), sep="\t").sort_values("soma")
soma, germ, nsnv = {}, {}, {}
for r in P.itertuples():
    d = pd.read_csv(cfg.data("somatic", "cagan_soma", r.soma + ".tsv"), sep="\t")
    soma[r.soma], nsnv[r.soma] = spectrum(d), int(d.observed.sum())
    if r.source == "panel":
        g = io.read_counts(r.key, KIND)
        tg = io.triplet_targets(g)
        g = g.assign(targets=tg.reindex(g.triplet).values)     # cell targets -> triplet targets
    else:
        g = pd.read_csv(cfg.data("somatic", "cagan_germline_extra", r.key + ".tsv"), sep="\t")
    germ[r.soma] = spectrum(g)
sps = list(P.soma)
cls = sorted(soma[sps[0]].index)
assert len(cls) == 52
S = clr(np.array([soma[s].reindex(cls).values for s in sps]))
G = clr(np.array([germ[s].reindex(cls).values for s in sps]))
D = np.sqrt(((S[:, None, :] - G[None, :, :]) ** 2).sum(-1))
pd.DataFrame(D, index=sps, columns=sps).rename_axis("soma").to_csv(cfg.out("soma_germline_distances.csv"))


def test(ii, rng):
    Dm = D[np.ix_(ii, ii)]
    n = len(ii)
    own = np.trace(Dm) / n
    null = np.array([Dm[np.arange(n), rng.permutation(n)].mean() for _ in range(NPERM)])
    return dict(n=n, own_dist=own, permuted_dist=null.mean(), p=(null <= own).mean(),
                closer_than_average=int(((Dm.mean(1) - np.diag(Dm)) > 0).sum()),
                mean_rank_of_own=np.mean([(Dm[i] < Dm[i, i]).sum() + 1 for i in range(n)]))


rng = np.random.default_rng(7)
same = (P.shared_rank == "species").values
T = pd.DataFrame([dict(subset="all pairs", **test(np.arange(len(sps)), rng)),
                  dict(subset="same-species partners", **test(np.where(same)[0], rng))])
T.to_csv(cfg.out("soma_germline_match.csv"), index=False)
print("somatic SNVs per species: %d to %d, %d in total" % (min(nsnv.values()), max(nsnv.values()),
                                                           sum(nsnv.values())))
print(T.to_string(index=False, float_format=lambda v: "%.4g" % v))
