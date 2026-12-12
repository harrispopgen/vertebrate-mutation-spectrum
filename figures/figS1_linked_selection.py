"""Supplementary Figure 1. Linked selection does not produce the theta signature.

A  diversity in the GC-richest fifth of 100 kb windows relative to the GC-poorest,
   against theta, in the vertebrate genomes with regional data
B  theta-signature score of each genome, raw (open gray) and after equalizing
   diversity across GC deciles (filled)
C  as B, for the GC-context axis
D  simulated response of each class to theta if Ne acted only by removing diversity
   from early-replicating DNA: fold change per tenfold theta against bootstrap q
Lines in A, B and C are the PGLS fits on the dated tree (18_linked_selection.py). Only
genomes whose species is in the tree, and not under a data-use restriction, are drawn.

The observed gradient (A) comes first because the simulation (D) takes its strength from
it. Drawn at page width (7.2 in) so the text is not shrunk when the figure is placed.
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config as cfg
from mutspec import plotting as pl

VERTEBRATE = {"mammal": "Mammalia", "bird": "Aves", "reptile": "Lepidosauria", "amphibian": "other",
              "fish": "Actinopteri"}                       # group -> color key
G = pd.read_csv(cfg.out("linked_selection_gc_genomes.csv"))
G = G[G.group.isin(VERTEBRATE) & (G.theta >= cfg.THETA_MIN) & ~G.restricted].dropna(subset=["S_raw", "S_std", "tree_species"])
F = pd.read_csv(cfg.out("linked_selection_gc_fits.csv")).set_index("response")
R = pd.read_csv(cfg.out("linked_selection_rt_simulation.csv"))
col = G.group.map(lambda g: pl.GROUP_COLOR[VERTEBRATE[g]])


def fit_line(ax, y, **kw):
    x = np.array([G.log10_theta.min(), G.log10_theta.max()])
    ax.plot(x, F.intercept[y] + F.slope[y] * x, **kw)


fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.6))
ax_gc, ax_s, ax_g, ax_sim = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
ax = ax_sim
# at page width only the strongest classes can be labeled without overlap
pl.volcano(ax, R.rename(columns={"sim_q": "q", "sim_log2fc": "log2fc"}), label_q=1e-60)
big = 2 ** np.abs(R.sim_log2fc).max()
ax.set_xlim(1 / big ** 1.6, big ** 1.6)
ax.set_xticks([0.99, 1, 1.01])
ax.set_xticklabels(["0.99", "1", "1.01"])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_ylim(top=158)                                    # headroom for the note, clear of the labels
ax.set_yticks(range(0, 121, 20))
ax.set_xlabel(r"Simulated fold change per tenfold increase in $\theta$", color=pl.INK2)
ax.set_ylabel(r"$-\log_{10}$ q (bootstrap over 50 kb bins)", color=pl.INK2)
ax.text(0.03, 0.97, "largest simulated change %.1f%%\nlargest observed %.0f%%\nr(simulated, observed) = %.2f"
        % (100 * (big - 1), 100 * (2 ** np.abs(R.obs_log2fc).max() - 1), np.corrcoef(R.sim_log2fc, R.obs_log2fc)[0, 1]),
        transform=ax.transAxes, va="top", fontsize=8, color=pl.INK2)
pl.title(ax, "D", "Simulated linked selection")

ax = ax_gc
ax.scatter(G.log10_theta, G.log10_ratio_gc, s=20, color=col, edgecolor="white", lw=0.4, zorder=3)
fit_line(ax, "log10_ratio_gc", color=pl.INK, lw=1)
ax.set_ylabel(r"log$_{10}$ diversity, GC-richest / GC-poorest", color=pl.INK2)
ax.text(0.03, 0.97, "PGLS slope %.3f ± %.3f, p = %.2g\n%d genomes" % (tuple(F.loc["log10_ratio_gc", ["slope", "se", "p"]]) + (len(G),)),
        transform=ax.transAxes, ha="left", va="top", fontsize=8, color=pl.INK2)
ax.set_ylim(bottom=-0.36, top=G.log10_ratio_gc.max() + 0.2)   # bands for the key below and the note above
pl.title(ax, "A", "GC-rich diversity falls with $\\theta$")

for ax, letter, s, name in ((ax_s, "B", "S", r"$\theta$-signature score"),
                            (ax_g, "C", "G", "GC-context axis")):
    ax.scatter(G.log10_theta, G[s + "_raw"], s=20, facecolor="none", edgecolor="#9a9a9a", lw=1, zorder=2)
    ax.scatter(G.log10_theta, G[s + "_std"], s=20, color=col, edgecolor="white", lw=0.4, zorder=3)
    fit_line(ax, s + "_raw", color="#9a9a9a", lw=1, ls="--")
    fit_line(ax, s + "_std", color=pl.INK, lw=1)
    r = F.loc["%s: standardized / raw slope" % s]
    ax.text(0.03, 0.03 if s == "G" else 0.97, "slope raw %.2f, standardized %.2f\nratio %.2f (95%% interval %.2f to %.2f)"
            % (F.slope[s + "_raw"], F.slope[s + "_std"], r.slope, r.ci_lo, r.ci_hi),
            transform=ax.transAxes, va="bottom" if s == "G" else "top", fontsize=8, color=pl.INK2)
    ax.set_ylabel(name, color=pl.INK2)
    if s == "G":
        ax.set_ylim(bottom=-1.12)                       # a band under the points for the note
    pl.title(ax, letter, name[0].upper() + name[1:] + ", GC-standardized")
for ax in (ax_gc, ax_s, ax_g):
    pl.theta_ticks(ax, "x", (5e-4, 1e-3, 2e-3, 5e-3, 1e-2))
    ax.set_xlabel(r"Heterozygosity ($\theta$)", color=pl.INK2)
    pl.style(ax)
ax_gc.legend(handles=[plt.Line2D([], [], marker="o", ls="", ms=4.5, color=pl.GROUP_COLOR[v], label=k)
                      for k, v in VERTEBRATE.items()], frameon=False, fontsize=8, loc="lower left",
             ncol=3, columnspacing=0.8, labelspacing=0.25, handletextpad=0.1, borderaxespad=0.2)
fig.tight_layout(w_pad=1.6, h_pad=1.6)
pl.save(fig, "FigureS1")
