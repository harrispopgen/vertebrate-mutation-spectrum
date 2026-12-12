"""Supplementary Figure 10. How the colorectal tumors were sorted into repair classes.

A  indel-to-SNV ratio against SNV burden, the two quantities the classes are cut on,
   with the thresholds drawn, so the reader can judge how well separated the groups are
B  long boundary SNV share against SNV burden: the excluded uniform-burden group is a
   tight knot in both burden and share, which is why it was set aside as technical
Ringed points were called MSI-high clinically. Table from 15_crc_msi.py.
"""
import _path  # noqa: F401
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import config as cfg
from mutspec import plotting as pl

EXCL = "uniform-burden (excluded)"
ORDER = ["MSS", "MSI-int", "MSI-high", "POLE-like", EXCL]
NAME = {"MSS": "MSS", "MSI-int": "MSI-intermediate", "MSI-high": "MSI-high", "POLE-like": "POLE-like",
        EXCL: "uniform burden (excluded)"}
COLOR = {"MSS": "#0072B2", "MSI-int": "#E69F00", "MSI-high": "#D55E00", "POLE-like": "#009E73", EXCL: "#8c8b85"}
MARKER = {"MSS": "o", "MSI-int": "s", "MSI-high": "^", "POLE-like": "D", EXCL: "x"}

T = pd.read_csv(cfg.out("crc_classes.csv"))
T["share_pct"] = 100 * T.long_boundary_share

# Drawn at page width (7.2 in) so the 9 pt text is not shrunk when the figure is placed.
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharex=True, gridspec_kw=dict(wspace=0.32))
for ax, ycol in zip(axes, ["indel_snv_ratio", "share_pct"]):
    for c in ORDER:
        g = T[T.cls == c]
        kw = dict(lw=1.1) if c == EXCL else dict(edgecolor="white", lw=0.4)
        ax.scatter(g.snv_per_mb, g[ycol], s=20, marker=MARKER[c], color=COLOR[c], zorder=3, **kw)
    h = T[T.clinical_msi == "MSI-H"]
    ax.scatter(h.snv_per_mb, h[ycol], s=60, facecolor="none", edgecolor=pl.INK, lw=0.8, zorder=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("SNVs per Mb", color=pl.INK2)
    ax.set_xticks([0.1, 1, 10, 100, 1000])
    ax.set_xticklabels(["0.1", "1", "10", "100", "1000"])
    pl.style(ax, grid="both")

ax = axes[0]
xlo, xhi = ax.get_xlim()
ylo, yhi = ax.get_ylim()
for y in (0.4, 1.0):                                   # indel:SNV cuts apply at every burden
    ax.axhline(y, color=pl.INK2, lw=0.8, ls="--", zorder=2)
for x in (10, 100):                                    # burden cuts apply only below a ratio of 0.4
    ax.plot([x, x], [ylo, 0.4], color=pl.INK2, lw=0.8, ls="--", zorder=2)
ax.set_xlim(xlo, xhi)
ax.set_ylim(ylo, yhi)
ax.set_yticks([0.01, 0.1, 1])
ax.set_yticklabels(["0.01", "0.1", "1"])
ax.set_ylabel("Indel-to-SNV ratio", color=pl.INK2)
pl.title(ax, "A", "Quantities used to assign class")

ax = axes[1]
ax.set_yticks([0.5, 1, 2, 5])
ax.set_yticklabels(["0.5", "1", "2", "5"])
ax.set_ylabel("Long boundary SNVs, % of SNVs", color=pl.INK2)
pl.title(ax, "B", "Boundary SNV share by burden")

handles = [Line2D([], [], ls="", marker=MARKER[c], color=COLOR[c], markersize=5.5,
                  markeredgecolor=COLOR[c] if c == EXCL else "white",
                  label="%s (n = %d)" % (NAME[c], (T.cls == c).sum())) for c in ORDER]
handles.append(Line2D([], [], ls="", marker="o", markersize=8, markerfacecolor="none", markeredgecolor=pl.INK,
                      markeredgewidth=0.8, label="clinically MSI-high (n = %d)" % (T.clinical_msi == "MSI-H").sum()))
fig.legend(handles=handles, frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.0),
           columnspacing=1.6, handletextpad=0.4)
pl.save(fig, "FigureS10")
