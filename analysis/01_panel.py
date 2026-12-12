"""The species panel: one genome per species.

A genome enters if its genome-wide heterozygosity theta is at least cfg.THETA_MIN and
it carries no exclusion flag in data/genomes.tsv (incomplete variant calls and the
like; reasons are listed there per genome). Where a species has several such
genomes the one with the highest theta is kept: sequencing errors are most diluted in
it, and failures of the haplotype comparison remove heterozygous sites rather than add
them. Species absent from the phylogeny are dropped.

Output: results/panel.csv
"""
import _path  # noqa: F401
import numpy as np
import config as cfg
from mutspec import io, phylo

G = io.genomes()
ok = (G.theta >= cfg.THETA_MIN) & (G.exclude_reason == "")
print("%d genomes, %d species; %d below theta %.0e; %d excluded for cause"
      % (len(G), G.species.nunique(), (G.theta < cfg.THETA_MIN).sum(), cfg.THETA_MIN,
         ((G.theta >= cfg.THETA_MIN) & (G.exclude_reason != "")).sum()))
P = G[ok].copy()
P["n_genomes"] = P.groupby("species").biosample.transform("size")
P = P.loc[P.groupby("species").theta.idxmax()]
on_tree = {t.name for t in phylo.load_tree("topology").get_terminals()}
print("not on the tree:", sorted(set(P.species) - on_tree))
P = P[P.species.isin(on_tree)].sort_values("biosample").reset_index(drop=True)
P["log10_theta"] = np.log10(P.theta)
P.drop(columns=["exclude_reason"]).to_csv(cfg.out("panel.csv"), index=False)
print("panel: %d species (%d chosen among several genomes); theta %.2e to %.2e (%.1f-fold), median %.2e"
      % (len(P), (P.n_genomes > 1).sum(), P.theta.min(), P.theta.max(),
         P.theta.max() / P.theta.min(), P.theta.median()))
