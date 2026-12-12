"""Supplementary Figure 7. Boundary SNVs in long motifs and the theta response.

A  the order heatmap of Figure 2E for the 60-part spectrum, in which the eight boundary
   classes X[Y<>X]Y are split into SNVs at motifs of k >= 8 ('long', bold) and the rest
B  the volcano of Figure 2D with an arrow from each boundary class to where it lands
   once SNVs in long motifs are removed from the spectrum (03_theta_regressions.py)
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config as cfg
from mutspec import plotting as pl, io
from mutspec.classes import class_type

T = pd.read_csv(cfg.out("theta_pgls.csv"))
T = T[T.subset == "all"]
fig = plt.figure(figsize=(13, 12.5))
gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1], hspace=0.42)

# ---------------------------------------------------------------- A
C = T[T.spectrum == "c60"]
A = C[C.group == "All species"]
sig = A[A.q < 0.05]
cols = list(sig[sig.slope < 0].sort_values("q").cls) + list(sig[sig.slope > 0].sort_values("q", ascending=False).cls)
nneg = int((sig.slope < 0).sum())
rows, rcol = pl.order_rows(C, io.panel())
ax = fig.add_subplot(gs[0])
xs, ys = pl.class_heatmap(fig, ax, C, rows, cols, rcol, gap_after=nneg,
                          label=r"correlation with log$_{10}\theta$ within row (PGLS)")
ax.set_title(r"$\bf{A.}$ Correlation with diversity within orders, boundary classes split at $k$ = %d" % cfg.K_LONG,
             loc="left", fontsize=10, y=1.25)

# ---------------------------------------------------------------- B
W = T[(T.spectrum == "c52") & (T.group == "All species")].set_index("cls")
N = T[(T.spectrum == "c52nolong") & (T.group == "All species")].set_index("cls")
split = [c[:-5] for c in A.cls if c.endswith("|long")]
ax = fig.add_subplot(gs[1])
pl.volcano(ax, W.reset_index(), label_q=1e-12)
for c in split:
    ax.annotate("", (2 ** N.log2fc[c], -np.log10(N.q[c])), (2 ** W.log2fc[c], -np.log10(W.q[c])),
                arrowprops=dict(arrowstyle="-|>", color=pl.TYPE_COLOR[class_type(c)], lw=1.2), zorder=4)
    ax.annotate(pl.pretty(c), (2 ** N.log2fc[c], -np.log10(N.q[c])), xytext=(4, -9),
                textcoords="offset points", fontsize=7, color=pl.INK2)
ax.set_xticks([0.7, 0.8, 0.9, 1, 1.1, 1.2])
ax.set_xticklabels(["0.7", "0.8", "0.9", "1", "1.1", "1.2"])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xlabel(r"Fold change in share, $\theta$ = 8×10$^{-4}$ to 8×10$^{-3}$", color=pl.INK2)
ax.set_ylabel(r"$-\log_{10}$ Benjamini–Hochberg q", color=pl.INK2)
ax.legend(frameon=False, fontsize=7.5, loc="upper center")
pl.title(ax, "B", r"Removing SNVs at long motifs (arrows) weakens the negative responses of boundary classes")
pl.scale_text(fig, 1.6)
pl.spread_labels(fig, ax, avoid_points=True)
pl.save(fig, "FigureS7")
