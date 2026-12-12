"""Supplementary Figure 2. The theta response of the spectrum within thirds of the panel.

The volcano of Figure 2D refitted within the highest (A), middle (B) and lowest (C)
third of species by heterozygosity (17_theta_thirds.py). Fold changes are per tenfold
increase in theta at the third's mean share; each third spans far less than tenfold.
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config as cfg
from mutspec import plotting as pl

T = pd.read_csv(cfg.out("theta_pgls_thirds.csv"))
fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharex=True, sharey=True)
for ax, letter, third, name in zip(axes, "ABC", (3, 2, 1), ("Highest", "Middle", "Lowest")):
    g = T[T.third == third]
    pl.volcano(ax, g, label_q=0.05)
    ax.set_xticks([0.5, 0.7, 1, 1.4, 2])
    ax.set_xticklabels(["0.5", "0.7", "1", "1.4", "2"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    pl.title(ax, letter, r"%s third: $\theta$ %.1f–%.1f ×10$^{-3}$ (n = %d)"
             % (name, g.theta_lo.iloc[0] * 1e3, g.theta_hi.iloc[0] * 1e3, g.n.iloc[0]))
    ax.set_xlabel(r"Fold change in share per tenfold increase in $\theta$", color=pl.INK2)
axes[0].set_ylabel(r"$-\log_{10}$ Benjamini–Hochberg q", color=pl.INK2)
axes[0].legend(frameon=False, fontsize=7.5, loc="lower left")
fig.tight_layout()
pl.scale_text(fig, 1.35)
for ax in axes:
    pl.spread_labels(fig, ax)
pl.save(fig, "FigureS2")
