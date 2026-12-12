"""Supplementary Figure 9: slippage amplitude against heterozygosity within orders.

Each facet repeats Figure 4C's cloud in gray with the all-species quadratic (dotted, the
same curve in every facet) and highlights two or three orders, each with its own
within-order PGLS line. The point is that the decline of amplitude with theta is not
carried by differences between clades. Slopes and p values are those of
analysis/16_slippage_vs_theta.py (results/slippage_vs_theta_orders.csv), which is also
the source of the supplementary table of within-order slopes.

Output: results/FigureS9.{png,pdf}
"""
import _path  # noqa: F401
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                          # noqa: E402
import config as cfg                                                     # noqa: E402
from mutspec import order_facets as of                                   # noqa: E402

S, T, O, Q = of.load()
x, y = S.log10_theta.values, S.A.values
quad = of.curve(x, y, Q.loc[("A ~ theta + theta^2", "theta"), "coef"], Q.loc[("A ~ theta + theta^2", "theta^2"), "coef"])

fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.3), dpi=300, sharex=True, sharey=True)
fig.patch.set_facecolor(of.SURF)
fig.subplots_adjust(left=0.115, right=0.99, top=0.945, bottom=0.10, wspace=0.07, hspace=0.20)
a5 = list(axs.flat[:5])
of.facets(a5, S, "A", O, quad, human_offset=(-9, -11))
for ax in a5:
    of.set_log_ticks(ax, "y", [15, 30, 50, 100], of.fold_fmt)
yl = axs[0, 0].get_ylim()
for ax in a5:
    ax.set_ylim(yl[0], yl[1] + 0.34 * (yl[1] - yl[0]))        # headroom for the three-line keys
axs[0, 2].tick_params(labelbottom=True)                        # nothing under it but the key cell
for ax in list(axs[1, :2]) + [axs[0, 2]]:
    ax.set_xlabel(r"Heterozygosity ($\theta$)", color=of.INK2, fontsize=of.FS_LAB)
for ax in axs[:, 0]:
    ax.set_ylabel("Slippage amplitude ($A$)", color=of.INK2, fontsize=of.FS_LAB)
k = axs[1, 2]
k.axis("off")
k.legend(handles=of.facet_key_handles(), loc="center left", bbox_to_anchor=(0.05, 0.50), fontsize=of.FS_LAB - 0.5,
         frameon=False, labelcolor=of.INK2, handlelength=2.0, labelspacing=0.7)
of.fit_keys(fig, a5)
fig.savefig(cfg.out("FigureS9.png"), dpi=300, facecolor=of.SURF)
fig.savefig(cfg.out("FigureS9.pdf"), facecolor=of.SURF)
f = O.loc["A"]
print("%d species; within-order A ~ theta slopes negative in %d of %d orders, p < 0.05 in %d"
      % (len(S), (f.slope < 0).sum(), len(f), (f.p < 0.05).sum()))
