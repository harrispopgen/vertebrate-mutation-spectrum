"""Spectrum distance between every pair of species, against divergence time and
diversity (Fig. 2A-C).

Distance is the Aitchison distance (Euclidean distance between CLR vectors) of the
humanized 52-class spectra, on the subsampled counts so every species carries the same
counting noise. Divergence time is the age of the pair's MRCA on the chronogram.

  A  mean distance per time bin (12 log-spaced bins from the 0.1% quantile of pair
     ages; bins with < 25 pairs are not reported), all pairs and within each class;
     Mantel test of distance against time (species labels permuted).
  B  the half of pairs most alike in diversity (|d log10 theta| below its median),
     split into quintiles of the pair's mean log10 theta.
  C  all pairs split into quintiles of |d log10 theta|.
Quintile edges are set once on the whole pair distribution.

Output: results/pairs.csv.gz, results/pair_bins.csv, results/pair_mantel.csv
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
import config as cfg
from mutspec import io, pairs

NBIN, NQ, MINCELL, NPERM = 12, 5, 25, 999

P = io.panel()
hum = io.hg38_triplets()
tree, age = pairs.chronogram()
sp_ = [t.name for t in tree.get_terminals()]
P = P.set_index("species").loc[sp_].reset_index()
X = np.array([pairs.clr_and_noise(b, hum, "sub")[0].values for b in P.biosample])
D = squareform(pdist(X))
T = pairs.mrca_ages(tree, age, sp_)
th = P.log10_theta.values
cls = pairs.clade_class(P)
i, j = np.triu_indices(len(P), 1)
Q = pd.DataFrame(dict(sp_i=P.species.values[i], sp_j=P.species.values[j], time=T[i, j],
                      dist=D[i, j], theta_mean=0.5 * (th[i] + th[j]),
                      theta_absdiff=np.abs(th[i] - th[j]),
                      cls=np.where((cls[i] == cls[j]) & (cls[i] != "?"), cls[i], "mixed")))
Q.to_csv(cfg.out("pairs.csv.gz"), index=False)

edges = np.geomspace(Q.time.quantile(0.001), Q.time.max() * 1.001, NBIN + 1)
Q["bin"] = np.digitize(Q.time, edges) - 1
print("%d species, %d pairs; time bins from %.0f to %.0f Myr; %d pairs below the first edge"
      % (len(P), len(Q), edges[0], edges[-1], (Q.bin < 0).sum()))


def binned(Z, panel, band, lo=np.nan, hi=np.nan):
    g = Z[Z.bin >= 0].groupby("bin").dist.agg(["size", "mean", "sem"]).reset_index()
    g = g[g["size"] >= MINCELL]
    return g.assign(panel=panel, band=band, band_lo=lo, band_hi=hi,
                    t_lo=edges[g.bin.values], t_hi=edges[g.bin.values + 1],
                    t_mid=np.sqrt(edges[g.bin.values] * edges[g.bin.values + 1])).rename(columns={"size": "n"})


rows = [binned(Q, "A", "all")]
rows += [binned(g, "A", c) for c, g in Q[Q.cls != "mixed"].groupby("cls") if len(g) >= 200]
alike = Q[Q.theta_absdiff <= Q.theta_absdiff.median()]
for panel, Z, col in (("B", alike, "theta_mean"), ("C", Q, "theta_absdiff")):
    q = np.quantile(Z[col], np.linspace(0, 1, NQ + 1))
    for k in range(NQ):
        m = (Z[col] >= (q[k] if k else -np.inf)) & (Z[col] < (q[k + 1] if k < NQ - 1 else np.inf))
        rows.append(binned(Z[m], panel, "Q%d" % (k + 1), q[k], q[k + 1]))
B = pd.concat(rows, ignore_index=True)
B.to_csv(cfg.out("pair_bins.csv"), index=False)
print("similar-diversity half: |d log10 theta| <= %.2f" % Q.theta_absdiff.median())
for panel in ("B", "C"):
    b = B[B.panel == panel]
    w = b.pivot(index="bin", columns="band", values="mean").dropna()
    print("panel %s: Q5 - Q1 mean distance, per time bin: %s"
          % (panel, " ".join("%+.3f" % v for v in (w.Q5 - w.Q1))))

# Mantel: Pearson r of distance with time, species labels permuted on the distance matrix
rng = np.random.default_rng(1)
tv = T[i, j]
r0 = np.corrcoef(tv, D[i, j])[0, 1]
perm = []
for _ in range(NPERM):
    p = rng.permutation(len(P))
    perm.append(np.corrcoef(tv, D[np.ix_(p, p)][i, j])[0, 1])
pm = (1 + np.sum(np.array(perm) >= r0)) / (NPERM + 1.0)
pd.DataFrame([dict(r=r0, p=pm, n_perm=NPERM, n_species=len(P), n_pairs=len(Q))]).to_csv(
    cfg.out("pair_mantel.csv"), index=False)
print("Mantel: r = %.3f, p = %.3g (%d permutations)" % (r0, pm, NPERM))
