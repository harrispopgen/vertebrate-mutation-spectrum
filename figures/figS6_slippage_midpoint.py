"""Supplementary Figure 6: the slippage curve's steepness and midpoint against heterozygosity.

Each species' curve is a logistic in tract length k, b + A / (1 + exp(-s (k - h))), so s
is a rate (larger is steeper) and h is the tract length at half rise.

  A  steepness s against theta, one point per species, with the all-species linear PGLS
     fit. A small labeled logistic in the corner says what b, A, h and s are; it is a
     drawing with round values near the panel medians, not a fit, and it sits under the
     points so that it does not take a band of the panel away from the data.
  B  midpoint h against theta, same species, with the all-species fit that D repeats.
     The curve is linear unless the quadratic term is significant (p < 0.05); the
     printed rho and p are for the linear fit in either case.
  C  A against h after the theta trend is taken out of each (A's quadratic, h's curve
     from B). Along theta the two fall together, but at a given theta they move in
     opposite directions, which single-parameter panels cannot show. The printed rho
     and p are for A's coefficient in the PGLS model h ~ theta + theta^2 + A, so they
     account for the tree; the points themselves are not tree-corrected.
  D  h against theta within the orders with at least cfg.MIN_ORDER_N species.

rho is the correlation implied by the PGLS t statistic, so rho and p describe the same
fit as the line drawn. All statistics are read from analysis/16_slippage_vs_theta.py's
tables; nothing is fitted here.

Output: results/FigureS6.{png,pdf}
"""
import _path  # noqa: F401
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                          # noqa: E402
from matplotlib.lines import Line2D                                      # noqa: E402
import config as cfg                                                     # noqa: E402
from mutspec import order_facets as of                                   # noqa: E402

INK, INK2, SURF = of.INK, of.INK2, of.SURF
FS_TICK, FS_LAB, FS_NOTE = of.FS_TICK, of.FS_LAB, of.FS_NOTE
FW, FH = 7.2, 8.70                    # inches
TOP_PAD = 0.65                        # room above the top row for its titles (up to three lines)
TOP_H, FACET_TOP = 1.80, 3.27         # top-row height; distance from the figure top to the facets

S, T, O, Q = of.load()
x = S.log10_theta.values
cl = of.display_class(S)


def theta_scatter(ax, col, line, test, ylabel, headroom=0.0, footroom=0.0):
    """One parameter against theta for every species, colored by class, with its
    all-species curve and the linear PGLS rho and p."""
    y = S[col].values
    of.style(ax)
    for name, c, mk in of.CLASSES[::-1]:
        m = cl == name
        ax.scatter(x[m], y[m], s=8, marker=mk, color=c, alpha=0.7, lw=0, zorder=2 if name == "Other" else 3)
    xq = np.linspace(x.min(), x.max(), 200)
    ax.plot(xq, line(xq), zorder=5, **of.DOTTED)
    of.set_log_ticks(ax, "x", [1e-3, 3e-3, 1e-2], of.theta_fmt)
    span = y.max() - y.min()
    pad = 0.04 * span
    ax.set_ylim(y.min() - pad - footroom * span, y.max() + pad + headroom * span)   # headroom keeps the statistic off the points
    ax.set_xlabel(r"Heterozygosity ($\theta$)", color=INK2, fontsize=FS_LAB)
    ax.set_ylabel(ylabel, color=INK2, fontsize=FS_LAB - 0.8)
    ax.text(0.97, 0.96, of.stat_note(T.loc[test, "r"], T.loc[test, "p"]), transform=ax.transAxes, ha="right", va="top",
            fontsize=FS_NOTE - 0.6, color=INK2, linespacing=1.25)


def schematic(ax, rect):
    """A small labeled logistic (h = 9, s = 1, A = 1) in the corner of a panel."""
    ix = ax.inset_axes(rect)
    ix.set_facecolor("white")               # hides the panel's grid lines behind the drawing
    ix.set_zorder(1.6)                       # above the grid, below the species points (zorder 2 and 3)
    for sp_ in ("top", "right"):
        ix.spines[sp_].set_visible(False)
    for sp_ in ("left", "bottom"):
        ix.spines[sp_].set_color("#8f8d86")
        ix.spines[sp_].set_linewidth(0.6)
    ix.set_xticks([])
    ix.set_yticks([])
    h0, s0, a0 = 9.0, 1.0, 1.0
    k = np.linspace(3, 17, 200)
    ix.plot(k, a0 / (1 + np.exp(-s0 * (k - h0))), color=INK, lw=1.3, solid_capstyle="round", zorder=3)
    small = dict(fontsize=FS_NOTE - 1.3, color=INK, zorder=5)
    gray, dash = "#8f8d86", (0, (2, 2))
    ix.plot([3, 17], [0, 0], color=gray, lw=0.6, ls=dash, zorder=1)                       # b: the baseline
    ix.text(3.3, 0.07, "$b$", ha="left", va="bottom", **small)
    ix.plot([3, 17], [a0, a0], color=gray, lw=0.6, ls=dash, zorder=1)                     # A: baseline to plateau
    ix.annotate("", xy=(15.6, a0), xytext=(15.6, 0),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=0.7, shrinkA=0, shrinkB=0, mutation_scale=5))
    ix.text(15.2, 0.5 * a0, "$A$", ha="right", va="center", **small)
    ix.plot([h0, h0], [-0.12, 0.5 * a0], color=gray, lw=0.6, ls=dash, zorder=1)           # h: the midpoint
    ix.text(h0, -0.17, "$h$", ha="center", va="top", **small)
    d = 1.5                                                                               # s: slope at the midpoint (A s / 4 per bp)
    ix.plot([h0 - d, h0 + d], [0.5 * a0 - d * a0 * s0 / 4, 0.5 * a0 + d * a0 * s0 / 4], color="#D55E00", lw=1.0,
            zorder=4, solid_capstyle="round")
    ix.text(h0 - 0.7, 0.60 * a0, "$s$", ha="right", va="bottom", fontsize=FS_NOTE - 1.3, color="#D55E00", zorder=5)
    ix.set_xlim(3, 17)
    ix.set_ylim(-0.42, 1.22)
    ix.set_xlabel("tract length $k$", fontsize=FS_NOTE - 2.0, color=INK2, labelpad=1.0)
    ix.set_ylabel("log mutability", fontsize=FS_NOTE - 2.0, color=INK2, labelpad=1.5)


def residuals(ax, h_curve):
    """A against h, each as its distance from its own all-species theta trend."""
    a, h = S.A.values, S.h.values
    quad = of.curve(x, a, Q.loc[("A ~ theta + theta^2", "theta"), "coef"], Q.loc[("A ~ theta + theta^2", "theta^2"), "coef"])
    ra, rh = a - quad(x), h - h_curve(x)
    of.style(ax)
    ax.axhline(0, color="#c9c7bf", lw=0.8, zorder=1)
    ax.axvline(0, color="#c9c7bf", lw=0.8, zorder=1)
    for name, col, mk in of.CLASSES[::-1]:
        m = cl == name
        ax.scatter(ra[m], rh[m], s=9, marker=mk, color=col, alpha=0.7, lw=0, zorder=2 if name == "Other" else 3)
    ft = [0.5, 1.0, 2.0]                       # the panel is 1.7 in wide: three labels fit, five collide
    lim = max(abs(ra).max(), np.log10(2.0)) * 1.06
    ax.set_xlim(-lim, lim)
    ax.set_xticks([np.log10(v) for v in ft])
    ax.set_xticklabels(["%g×" % v for v in ft])
    yl = max(abs(rh).max() * 1.06, 1.0)
    ax.set_ylim(-yl, yl)
    ax.set_yticks([v for v in (-1, 0, 1) if -yl <= v <= yl])
    ax.set_xlabel(r"$A$ relative to $\theta$ trend", color=INK2, fontsize=FS_LAB)
    ax.set_ylabel(r"$h$ relative to $\theta$ trend (bp)", color=INK2, fontsize=FS_LAB - 0.8, labelpad=1)
    t = "h ~ theta + theta^2 + A: A term"
    ax.text(0.04, 0.03, of.stat_note(T.loc[t, "r"], T.loc[t, "p"]), transform=ax.transAxes, ha="left", va="bottom",
            fontsize=FS_NOTE - 0.6, color=INK2, linespacing=1.25)
    return [Line2D([], [], color=col, marker=mk, ms=3.3, lw=0, label="%s (%d)" % (name, (cl == name).sum()))
            for name, col, mk in of.CLASSES]


def title(ax, letter, text):
    ax.set_title(letter + "   " + text, loc="left", fontsize=FS_LAB, color=INK, fontweight="bold", pad=4)


hq = T.loc["h ~ theta + theta^2: theta^2 term"]
h_curve = of.curve(x, S.h.values, T.loc["h ~ theta", "slope"])
if hq.p < 0.05:
    h_curve = of.curve(x, S.h.values, T.loc["h ~ theta + theta^2: theta term", "slope"], hq.slope)
s_curve = of.curve(x, S.s.values, T.loc["s ~ theta", "slope"])

fig = plt.figure(figsize=(FW, FH), dpi=300)
fig.patch.set_facecolor(SURF)
L_, R_ = 0.115, 0.99
g1 = fig.add_gridspec(1, 3, left=L_, right=R_, top=1 - TOP_PAD / FH, bottom=1 - (TOP_PAD + TOP_H) / FH, wspace=0.46)
ax_a, ax_b, ax_c = (fig.add_subplot(g1[i]) for i in range(3))
theta_scatter(ax_a, "s", s_curve, "s ~ theta", "Slippage steepness $s$ (per bp)", headroom=0.26, footroom=0.20)
ax_a.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4])
schematic(ax_a, [0.47, 0.080, 0.50, 0.29])
theta_scatter(ax_b, "h", h_curve, "h ~ theta", "Slippage midpoint $h$ (bp)")
class_handles = residuals(ax_c, h_curve)
title(ax_a, "A", "Steeper growth $s$ at\nhigh " + r"$\theta$" + ", low $A$")
title(ax_b, "B", "Later midpoint $h$ at\nlow " + r"$\theta$" + ", high $A$")
title(ax_c, "C", "Earlier midpoint $h$\nwhen $A$ is high\nrelative to " + r"$\theta$")

g2 = fig.add_gridspec(2, 3, left=L_, right=R_, top=1 - FACET_TOP / FH, bottom=0.50 / FH, wspace=0.07, hspace=0.20)
axs = g2.subplots(sharex=True, sharey=True)
a5 = list(axs.flat[:5])
of.facets(a5, S, "h", O, h_curve, human_offset=(-13, 11), title_weight="normal")
lo, hi = S.h.min(), S.h.max()
pad = 0.04 * (hi - lo)
for ax in a5:
    ax.set_ylim(lo - pad, hi + pad + 0.34 * (hi - lo + 2 * pad))      # headroom for the three-line keys
for ax in axs[1, :2]:
    ax.set_xlabel(r"Heterozygosity ($\theta$)", color=INK2, fontsize=FS_LAB)
axs[0, 2].tick_params(labelbottom=True)                        # nothing under it but the key cell
axs[0, 2].set_xlabel(r"Heterozygosity ($\theta$)", color=INK2, fontsize=FS_LAB)
for ax in axs[:, 0]:
    ax.set_ylabel("Slippage midpoint $h$ (bp)", color=INK2, fontsize=FS_LAB)
    ax.set_yticks([8, 9, 10, 11])
fig.text(L_, 1 - (FACET_TOP - 0.23) / FH, "D   Midpoint against " + r"$\theta$" + " within orders", ha="left", va="bottom",
         fontsize=FS_LAB, color=INK, fontweight="bold")
k = axs[1, 2]
k.axis("off")
lg1 = k.legend(handles=of.facet_key_handles(), loc="upper left", bbox_to_anchor=(0.06, 0.93), fontsize=FS_NOTE,
               frameon=False, labelcolor=INK2, handlelength=1.9, labelspacing=0.5, title="Panel D", title_fontsize=FS_NOTE)
lg1.get_title().set_color(INK)
lg1._legend_box.align = "left"       # this matplotlib has no alignment argument
k.add_artist(lg1)
lg2 = k.legend(handles=class_handles, loc="upper left", bbox_to_anchor=(0.06, 0.56), ncol=1, fontsize=FS_NOTE,
               frameon=False, handlelength=1.9, labelspacing=0.35, handletextpad=0.5, labelcolor=INK2,
               title="Class, panels A to C", title_fontsize=FS_NOTE)
lg2.get_title().set_color(INK)
lg2._legend_box.align = "left"
of.fit_keys(fig, a5)
fig.savefig(cfg.out("FigureS6.png"), dpi=300, facecolor=SURF)
fig.savefig(cfg.out("FigureS6.pdf"), facecolor=SURF)

f = O.loc["h"]
k90 = S.h + np.log(9) / S.s
print("%d species; medians: h %.2f bp, s %.2f per bp, k90 %.1f bp (range %.1f-%.1f)"
      % (len(S), S.h.median(), S.s.median(), k90.median(), k90.min(), k90.max()))
print("h curve drawn: %s (theta^2 term p %.2g)" % ("quadratic" if hq.p < 0.05 else "linear", hq.p))
print("within-order h ~ theta slopes negative in %d of %d orders, p < 0.05 in %d" % ((f.slope < 0).sum(), len(f), (f.p < 0.05).sum()))
print(T.loc[["s ~ theta", "h ~ theta", "k90 ~ theta", "h ~ theta + theta^2 + A: A term", "k90 ~ theta + theta^2 + A: A term"],
            ["n", "slope", "se", "r", "p"]].to_string(float_format=lambda v: "%.3g" % v))
