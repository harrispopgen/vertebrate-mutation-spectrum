"""Supplementary Figure 5. Site frequency spectra of boundary SNVs and homopolymer indels.

A  folded spectra of boundary SNVs, boundary classes binned by their heterozygosity
B  the same for 1 bp deletions and insertions of the receding run
Black: all HPRC SNVs. Tables from 19_boundary_sfs.py.
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.lines import Line2D
import config as cfg
from mutspec import plotting as pl

RAMP = ["#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08306b"]   # light = low heterozygosity
S = pd.read_csv(cfg.out("boundary_sfs_by_mutability.csv"))
S.loc[S.proportion == 0, "proportion"] = np.nan          # empty count classes: gap, not a drop to zero
M = pd.read_csv(cfg.out("boundary_sfs_by_mutability_summary.csv"))
bg = S[S.bin == -1]
edges = np.r_[M.het_lo.min(), np.sort(M.het_hi.dropna().unique())]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, gridspec_kw=dict(wspace=0.08))
panels = [("A", "Boundary SNVs", [("snv", "-")]),
          ("B", "1 bp indels in homopolymers", [("del", "-"), ("ins", "--")])]
for ax, (letter, text, kinds) in zip(axes, panels):
    for kind, ls in kinds:
        for b, g in S[S.kind == kind].groupby("bin"):
            ax.plot(g.minor_allele_count, g.proportion, ls, lw=1.6, color=RAMP[b], zorder=3)
    ax.plot(bg.minor_allele_count, bg.proportion, "-", lw=2.4, color=pl.INK, zorder=5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 44])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "44"])
    ax.set_xlabel("Minor allele count (of 88 haplotypes)", color=pl.INK2)
    pl.style(ax, grid="both")
    pl.title(ax, letter, text)
axes[0].set_ylabel("Proportion of polymorphic sites", color=pl.INK2)
axes[0].legend([Line2D([], [], color=pl.INK, lw=2.4)], ["all SNVs"], frameon=False, fontsize=8, loc="lower left")
axes[1].legend([Line2D([], [], color=pl.INK2, lw=1.6), Line2D([], [], color=pl.INK2, lw=1.6, ls="--"),
                Line2D([], [], color=pl.INK, lw=2.4)], ["deletions", "insertions", "all SNVs"],
               frameon=False, fontsize=8, loc="lower left")
sm = plt.cm.ScalarMappable(cmap=ListedColormap(RAMP), norm=LogNorm(edges[0], edges[-1]))
cb = fig.colorbar(sm, ax=axes, orientation="vertical", fraction=0.025, pad=0.02)
cb.set_label("Heterozygosity of the boundary class", color=pl.INK2)
cb.outline.set_visible(False)
pl.save(fig, "FigureS5")
