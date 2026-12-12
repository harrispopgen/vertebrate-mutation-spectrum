"""Figure 4. Boundary-SNV hypermutability and its dependence on diversity.

A  Human boundary-SNV heterozygosity H(k) against tract length k = n + m, with the fitted
   logistic log10 H(k) = b + A / (1 + exp(-s (k - h))) and its four parameters marked
   (12_human_length_curve.py). The glyph in the upper left shows the event itself
   (A^4 T^4 -> A^5 T^3). The quantity is written H(k) because theta means genome-wide
   heterozygosity everywhere else in the figure. Only the fitted range k = 3-18 is drawn:
   beyond it the unbalanced, low-rate cells pull the points below the plateau.
B  Fitted curves of every species in six clades, each relative to its own baseline
   (b removed), colored by species theta on one scale centered on the median, low theta
   drawn first so the flatter high-theta curves are not buried. Each cell shows only the
   p of the PGLS of amplitude A on log10 theta within the clade; slope, SE, n and lambda
   are written to slippage_clade_pgls.csv. Silhouettes are drawn when
   data/phylopic/<name>.png exists (see SILHOUETTE) and are skipped otherwise.
C  Amplitude against theta for all species (species medians, 16_slippage_vs_theta.py).
   One PGLS line per order with at least MIN_LINE_N species, drawn through the order's
   mean and UNDER translucent points: opaque lines stay readable through the cloud and
   the cloud is not striped by them. Orders outside B's clades are shades of gray and are
   named at the left end of their line, since nothing in B explains them. The all-species
   quadratic is bold and dotted because a solid black curve reads as one more order
   line (bats are black). It is drawn from the coefficients of slippage_curvature.csv,
   shifted to pass through the mean amplitude as the order lines are.
D  Fold change in share over a tenfold increase in theta (PGLS, 03_theta_regressions.py)
   for the eight boundary classes, each split at k >= K_LONG: filled marker = long part,
   open marker = rest of the class, tick = the unsplit class; faded markers have
   BH q >= 0.05 over the 60 parts. Row labels carry the color of their mutation type,
   which also keys the strip at the top: the range (tick: median) of the classes that
   have no boundary part, one line per type. CpG transitions have no boundary row, so
   their line is named directly. One row is spelled out with a long and a short example
   tract to show what the filled and open markers are.

The figure is laid out in inches at 13 in wide for printing at about 7.2 in, so no text is
below 13.5 pt, and it is saved at that page size rather than cropped.
"""
import _path  # noqa: F401
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgba
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from matplotlib.transforms import Affine2D, ScaledTranslation
import config as cfg
from mutspec import plotting as pl, phylo
from mutspec.classes import class_type

XA = 1e-3                 # lambda search tolerance of the amplitude fits (16_slippage_vs_theta.py)
MIN_LINE_N = 8            # orders with a line in C
DPI = 300
SURF, INK, INK2 = pl.SURF, pl.INK, pl.INK2

# page layout, inches
FW, LEFT, RIGHT = 13.0, 0.080, 0.985           # width; left and right margins as fractions
TOP_IN, TOP_H, ROW1_XLAB, GAP12 = 0.675, 4.35, 0.62, 0.15
R2_H, R2_TITLE, R2_XLAB = 2.85, 0.80, 0.95     # row 2: axes height, two-line titles, x labels
C_W, D_GUT, D_KEY = 4.2, 1.75, 0.50            # C's width; D's row-label gutter and right margin

# type sizes, points
FS_TITLE, FS_LAB, FS_TICK, FS_NOTE, FS_SMALL = 16.1, 15.7, 14.8, 14.5, 13.7
FS_MIN = 13.5

# B's clades: (label, column of slippage_species.csv, value), color, marker in C, silhouette
CLADES = [("Bony fish", "class_group", "Actinopteri"), ("Birds", "class_group", "Aves"),
          ("Squamata", "order", "Squamata"), ("Testudines", "order", "Testudines"),
          ("Rodents", "order", "Rodentia"), ("Bats", "order", "Chiroptera")]
CLADE_COLOR = {"Bony fish": "#0072B2", "Birds": "#56B4E9", "Squamata": "#009E73",
               "Testudines": "#E69F00", "Rodents": "#a8336b", "Bats": "#000000"}
CLADE_MARKER = {"Bony fish": "o", "Birds": "^", "Squamata": "s", "Testudines": "D", "Rodents": "P", "Bats": "X"}
SILHOUETTE = {"Bony fish": "Perciformes", "Birds": "Passeriformes", "Squamata": "Squamata",
              "Testudines": "Testudines", "Rodents": "Rodentia", "Bats": "Chiroptera_flight"}
SIL_H, SIL_W = 0.42, 0.85                      # silhouette height and width budgets, inches
# diverging theta ramp with a visible gray midpoint: thin lines vanish on a near-white one
RAMP = ["#2166ac", "#4393c3", "#92c5de", "#d1e5f0", "#c9c7bf", "#fddbc7", "#f4a582", "#d6604d", "#b2182b"]
K8_COLOR = "#cfcdc6"
# C: orders with a line but no clade color get one shade of gray each, for line, points and
# name; name offset in points and alignment where the default would collide
GRAY_SHADE = {"Anura": "#2f2e2b", "Carnivora": "#5c5a55", "Artiodactyla": "#85837c", "Primates": "#a9a7a0"}
GRAY_DEFAULT = "#8f8d86"
GRAY_LABEL = {"Carnivora": (-3, 3, "right"), "Artiodactyla": (-3, -2.5, "right"), "Primates": (-3, -2, "right")}
# Anura's line starts on top of Carnivora's, so its name goes to the empty upper left
# (theta, fold amplitude) with a leader
GRAY_LEADER = {"Anura": (3.3e-4, 68)}
RUN_COLOR = {"A": "#a8281e", "T": "#e0762b"}
FADE = 0.35
EXAMPLE = "A[C>A]C"                            # D's row that is spelled out with example tracts

plt.rcParams.update({"axes.linewidth": 0.9, "text.color": INK})


# ---------------------------------------------------------------- helpers
def title(ax, letter, text):
    ax.set_title(r"$\bf{%s.}$ %s" % (letter, text), loc="left", color=INK, fontsize=FS_TITLE,
                 fontweight="bold", pad=5)


def frame(ax, grid="y", lw=0.7):
    ax.set_facecolor(SURF)
    ax.grid(axis=grid, color=pl.GRID, lw=lw, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(pl.AXIS)


def log_ticks(ax, axis, values, fmt):
    """log10-scaled data on a linear axis: ticks at log10(values), labeled in natural units."""
    a = getattr(ax, axis + "axis")
    a.set_major_locator(FixedLocator(np.log10(values)))
    a.set_major_formatter(FuncFormatter(lambda v, _: fmt(10 ** v)))
    a.set_minor_locator(NullLocator())


def sci(p):
    m, e = ("%.0e" % p).split("e")
    return m, int(e)


def p_text(p):
    """B's cells: p = 1x10^-27."""
    return "$p$ = %.2f" % p if p >= 0.01 else "$p$ = %s$\\times$10$^{%d}$" % sci(p)


def p_math(p):
    return "%.3f" % p if p >= 0.001 else r"$%s\times10^{%d}$" % sci(p)


def theta_label(v):
    e = int(np.floor(v))
    return r"%d$\times$10$^{%d}$" % (round(10 ** (v - e)), e)


def motif(c):
    return c.replace(">", r"$\!\leftrightarrow\!$")


def silhouette(name, color, height, max_width):
    """data/phylopic/<name>.png recolored through its alpha channel, or None if the file
    (or Pillow) is absent. The zoom is in points per pixel, so the drawn size is the same in
    the PNG and the PDF."""
    path = cfg.data("phylopic", name + ".png")
    if not os.path.exists(path):
        return None
    try:
        from PIL import Image
    except ImportError:
        return None
    alpha = np.asarray(Image.open(path).convert("LA"), float)[..., 1] / 255.0
    rows, cols = (np.flatnonzero(alpha.max(axis=a) > 0.02) for a in (1, 0))
    if not len(rows) or not len(cols):
        return None
    alpha = alpha[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]      # the artist's margins vary
    rgba = np.zeros(alpha.shape + (4,))
    rgba[..., :3], rgba[..., 3] = to_rgba(color)[:3], alpha
    h, w = alpha.shape
    return OffsetImage(rgba, zoom=72.0 * min(height / h, max_width / w), interpolation="bilinear")


def points_from(ax, x, y):
    """Transform from points to display, with its origin at data (x, y)."""
    return Affine2D().scale(ax.figure.dpi / 72.0) + ScaledTranslation(x, y, ax.transData)


def renderer(fig):
    fig.canvas.draw()
    return fig.canvas.get_renderer()


# ---------------------------------------------------------------- A
def event_glyph(ax, x, y_top, y_bot, fs=16.9):
    """A^4 T^4 with the runs bracketed n and m, over A^5 T^3 with the converted base on a
    highlight, and an arrow joining the two copies of that base. Runs are separate texts
    so each can be measured; call after the axes limits are final."""
    ren = renderer(ax.figure)
    pt = 72.0 / ax.figure.dpi
    off = 0.0
    for run, lab in (("AAAA", "$n$"), ("TTTT", "$m$")):
        t = ax.annotate(run, (x, y_top), xytext=(off, 0), textcoords="offset points", fontsize=fs,
                        color=RUN_COLOR[run[0]], ha="left", va="baseline", fontweight="bold", zorder=9)
        bb = t.get_window_extent(ren)
        w, top = bb.width * pt, (bb.y1 - ax.transData.transform((x, y_top))[1]) * pt
        x0, x1, yb, tk = off + 1.2, off + w - 1.2, top + 3.0, 3.5
        ax.add_line(Line2D([x0, x0, x1, x1], [yb, yb + tk, yb + tk, yb], transform=points_from(ax, x, y_top),
                           color=INK2, lw=1.0, clip_on=False, zorder=9))
        ax.annotate(lab, (x, y_top), xytext=(off + w / 2, yb + tk + 1.5), textcoords="offset points",
                    fontsize=FS_MIN, color=INK, ha="center", va="bottom", zorder=9)
        off += w
    off, cw = 0.0, None
    for run, box in (("AAAA", False), ("A", True), ("TTT", False)):
        t = ax.annotate(run, (x, y_bot), xytext=(off, 0), textcoords="offset points", fontsize=fs,
                        color=RUN_COLOR[run[0]], ha="left", va="baseline", fontweight="bold", zorder=9,
                        bbox=dict(boxstyle="square,pad=0.08", fc="#fbe9a0", ec="none") if box else None)
        w = t.get_window_extent(ren).width * pt
        cw = cw or w / 4
        off += w
    ax.annotate("", xy=(4.5 * cw, 14.25), xycoords=points_from(ax, x, y_bot),
                xytext=(4.5 * cw, -4), textcoords=points_from(ax, x, y_top),
                arrowprops=dict(arrowstyle="-|>", lw=1.0, color=INK, mutation_scale=9, shrinkA=0, shrinkB=0),
                zorder=9)


def panel_a(ax):
    P = pd.read_csv(cfg.out("human_length_curve.csv"))
    P = P[P.fitted].set_index("k")
    f = pd.read_csv(cfg.out("human_length_curve_fit.csv")).iloc[0]
    b, A, s, h = f.b, f.A, f.s, f.h
    khi = int(P.index.max())
    lo, hi, mid = 10 ** b, 10 ** (b + A), 10 ** (b + A / 2)
    ylo, yhi = lo / 3.2, 1e-2
    halo = [pe.withStroke(linewidth=3.0, foreground=SURF)]
    dots = dict(color=INK, lw=0.6, ls=(0, (1, 1.5)), zorder=4)

    frame(ax)
    ax.set_yscale("log")
    ax.tick_params(colors=INK2, labelsize=FS_NOTE)
    ax.set_xlim(1.6, khi + 1.9)
    ax.set_ylim(ylo, yhi)
    ax.set_xticks(range(3, khi + 1, 3))
    # points above the curve and the tangent, which would cover them on the rise; 95%
    # intervals from the variance of summed heterozygosity
    half = 1.96 * P.rate_se
    ax.vlines(P.index, (P.rate - half).clip(lower=0.05 * P.rate), P.rate + half, color="#7a7974", lw=1.0, zorder=9)
    ax.plot(P.index, P.rate, "o", ms=4.6, color="#7a7974", mec=SURF, mew=0.8, zorder=10)
    kk = np.linspace(2.2, khi + 1.2, 300)
    ax.plot(kk, 10 ** (b + A / (1 + np.exp(-s * (kk - h)))), color=INK, lw=1.1, zorder=6)

    # b: lower asymptote
    ax.plot([2.2, 6.0], [lo, lo], **dots)
    ax.text(2.4, lo / 1.15, "$b$", fontsize=14.2, color=INK, ha="left", va="top", zorder=7, path_effects=halo)
    # A: plateau above baseline, right of the last point
    xa = khi + 1.2
    ax.plot([xa - 1.6, xa + 0.3], [lo, lo], **dots)
    ax.annotate("", (xa, hi), xytext=(xa, lo), zorder=7,
                arrowprops=dict(arrowstyle="<|-|>", lw=0.8, color=INK, mutation_scale=7, shrinkA=0, shrinkB=0))
    ax.text(xa - 0.45, 10 ** (b + 0.62 * A), "Slippage\namplitude $A$", fontsize=12.6, color=INK, ha="right",
            va="center", linespacing=1.2, zorder=7)
    # h: midpoint, dropped to the axis
    ax.plot([h, h], [ylo, mid], **dots)
    ax.plot([h], [mid], marker="o", ms=3.2, color=INK, zorder=8)
    ax.text(h + 0.3, ylo * 1.2, "$h$", fontsize=14.2, color=INK, ha="left", va="bottom", zorder=7, path_effects=halo)
    # s: tangent through the midpoint (slope s A / 4 in log10 per bp)
    dl, sl = 1.3, s * A / 4
    ax.plot([h - dl, h + dl], [10 ** (b + A / 2 - sl * dl), 10 ** (b + A / 2 + sl * dl)], color=INK, lw=1.8,
            solid_capstyle="butt", zorder=7, path_effects=[pe.withStroke(linewidth=3.4, foreground=SURF)])
    ax.annotate("$s$", (h - 0.4 * dl, 10 ** (b + A / 2 - sl * 0.4 * dl)), xytext=(h - 2.2, 10 ** (b + A / 2 + 0.30)),
                fontsize=14.2, color=INK, ha="right", va="center", zorder=7, path_effects=halo,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=INK, shrinkA=1, shrinkB=1))
    ax.text(0.955, 0.03, r"$\log_{10} H(k) = b + \dfrac{A}{1 + e^{-s\,(k-h)}}$", transform=ax.transAxes,
            fontsize=11.0, color=INK, ha="right", va="bottom")
    ax.set_xlabel("Tract length $k = n + m$ (bp)", fontsize=FS_SMALL, color=INK2)
    ax.set_ylabel("Human boundary SNV heterozygosity $H(k)$", fontsize=FS_SMALL, color=INK2)
    title(ax, "A", "Double slippage increases SNV\nrates at homopolymer boundaries")
    print("A: human fit b %.2f, A %.2f (%.1f-fold), s %.2f, h %.2f; k %d-%d"
          % (b, A, 10 ** A, s, h, P.index.min(), khi))


# ---------------------------------------------------------------- B
def theta_fit(S, C, name, members):
    """PGLS of A on log10 theta among `members` (boolean over S), lambda by maximum
    likelihood: the row of slippage_vs_theta_orders.csv where `name` is an order fitted
    there, otherwise the same fit made here."""
    if name in ORDERS.index and ORDERS.n[name] == members.sum():
        r = ORDERS.loc[name]
        return dict(n=int(r.n), slope=r.slope, se=r.se, p=r.p, **{"lambda": r.lam})
    ii = np.where(members)[0]
    f = phylo.pgls(S.A.values[ii], S.log10_theta.values[ii], C[np.ix_(ii, ii)], xatol=XA)
    return dict(n=len(ii), slope=f.b[1], se=f.se[1], p=f.p[1], **{"lambda": f.lam})


def panel_b(fig, cell, S, C):
    member = {lab: (S[col] == val).values for lab, col, val in CLADES}
    T = pd.DataFrame([dict(clade=lab, **theta_fit(S, C, val, member[lab])) for lab, _, val in CLADES])
    T.to_csv(cfg.out("slippage_clade_pgls.csv"), index=False)
    print(T.to_string(index=False, float_format=lambda v: "%.3g" % v))
    # one color scale for every fan: centered on the median of the species drawn,
    # half-width to the 2nd / 98th percentile
    x = np.concatenate([S.log10_theta.values[m] for m in member.values()])
    c0 = float(np.median(x))
    hw = max(c0 - np.percentile(x, 2), np.percentile(x, 98) - c0)
    norm, cm = Normalize(c0 - hw, c0 + hw), LinearSegmentedColormap.from_list("theta", RAMP)

    sub = cell.subgridspec(2, 3, hspace=0.16, wspace=0.08)
    kk = np.linspace(cfg.LOGISTIC_K[0], cfg.LOGISTIC_K[1], 200)
    axes, notes, names = [], [], []
    for i, (lab, _, _) in enumerate(CLADES):
        ax = fig.add_subplot(sub[i // 3, i % 3])
        axes.append(ax)
        frame(ax, lw=0.6)
        ax.tick_params(colors=INK2, labelsize=FS_SMALL, length=2.5, pad=1.5)
        for r in S[member[lab]].sort_values("log10_theta").itertuples():
            ax.plot(kk, r.A / (1.0 + np.exp(-r.s * (kk - r.h))), color=cm(norm(r.log10_theta)), lw=1.0, zorder=3,
                    solid_capstyle="round")
        ax.axvline(cfg.K_LONG, color=K8_COLOR, lw=1.6, zorder=0.6)
        ax.set_xlim(kk[0], kk[-1])
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels([] if i % 3 else ["1×", "10×", "100×"])
        ax.set_xticks([4, 8, 12, 16])
        if i < 3:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Tract length $k$ (bp)", fontsize=FS_NOTE, color=INK2, labelpad=2)
        names.append(ax.text(0.98, 0.05, lab, transform=ax.transAxes, fontsize=14.6, color=INK, fontweight="bold",
                             ha="right", va="bottom", zorder=6, bbox=dict(fc=SURF, ec="none", alpha=0.85, pad=1.0)))
        notes.append(ax.text(0.98, 0.975, "PGLS " + p_text(T.p[i]), transform=ax.transAxes, fontsize=FS_MIN,
                             color=INK2, ha="right", va="top", zorder=6,
                             bbox=dict(fc=SURF, ec="none", alpha=0.93, pad=1.0)))
    # the p notes take a band across the top of each cell; every cell's y range is raised by
    # one shared amount so the band clears the highest curve and all cells keep one scale
    ren = renderer(fig)
    bot, ymax = -0.08, max(S.A.values[m].max() for m in member.values())
    band = max((t.get_window_extent(ren).height + 1.8 * fig.dpi / 72) / ax.get_window_extent(ren).height + 0.025
               for ax, t in zip(axes, notes))
    for ax in axes:
        ax.set_ylim(bot, (ymax - band * bot) / (1 - band))
    ren = renderer(fig)
    for ax, t, (lab, _, _) in zip(axes, notes, CLADES):
        im = silhouette(SILHOUETTE[lab], CLADE_COLOR[lab], SIL_H, SIL_W)
        if im is not None:                    # just under the band, in the corner left of the rise
            yb = ax.transAxes.inverted().transform((0, t.get_window_extent(ren).y0))[1]
            ax.add_artist(AnnotationBbox(im, (0.035, yb - 0.03), xycoords="axes fraction", box_alignment=(0, 1),
                                         frameon=False, pad=0, zorder=5))
    # the gray line is labeled once, with an arrow so the label is not read as a tick value
    tr = axes[0].get_xaxis_transform()
    axes[0].annotate("$k$ = %d" % cfg.K_LONG, xy=(cfg.K_LONG, 0.60), xytext=(cfg.K_LONG - 1.0, 0.60), xycoords=tr,
                     textcoords=tr, fontsize=FS_NOTE, color="#7a7974", ha="right", va="center", zorder=6,
                     arrowprops=dict(arrowstyle="-|>", color="#7a7974", lw=0.7, shrinkA=1.5, shrinkB=0,
                                     mutation_scale=7))
    p0, p1 = axes[0].get_position(), axes[-1].get_position()
    fig.text(p0.x0 - 0.050, (p0.y1 + p1.y0) / 2, "Mutability relative to baseline", rotation=90, fontsize=14.9,
             color=INK2, ha="center", va="center")
    title(axes[0], "B", "Boundary mutability is highest in\nlow diversity species")

    # theta key in the right half of B's title band
    fh = fig.get_size_inches()[1]
    p = axes[2].get_position()
    wbar, x1, yc = 1.35 / FW, p.x1 - 0.55 / FW, p.y1 + 0.15 / fh
    cax = fig.add_axes([x1 - wbar, yc - 0.05 / fh, wbar, 0.10 / fh])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cm), cax=cax, orientation="horizontal")
    cb.outline.set_edgecolor(pl.AXIS)
    cb.outline.set_linewidth(0.6)
    cb.set_ticks([])
    kw = dict(fontsize=13.6, color=INK2, va="center")
    lo = fig.text(x1 - wbar - 0.06 / FW, yc, theta_label(c0 - hw), ha="right", **kw)
    fig.text(x1 + 0.06 / FW, yc, theta_label(c0 + hw), ha="left", **kw)
    bb = lo.get_window_extent(renderer(fig)).transformed(fig.transFigure.inverted())
    fig.text(bb.x0 - 0.10 / FW, yc, r"heterozygosity $\theta$", ha="right", **kw)
    fig.text(x1 - wbar, yc + 0.24 / fh, r"low $N_e$", ha="left", **kw)
    fig.text(x1, yc + 0.24 / fh, r"high $N_e$", ha="right", **kw)
    return member


# ---------------------------------------------------------------- C
def panel_c(ax, S, C, member):
    frame(ax, grid="both", lw=0.6)
    ax.tick_params(colors=INK2, labelsize=FS_TICK, length=2)
    x, y = S.log10_theta.values, S.A.values
    clade = np.array(["other"] * len(S), dtype=object)
    for lab, m in member.items():
        clade[m] = lab
    # no white edges on the points: they would whiten the lines beneath
    for g in ["other"] + list(member):
        m = clade == g
        ax.scatter(x[m], y[m], s=13 if g == "other" else 17, marker="o" if g == "other" else CLADE_MARKER[g],
                   color="#cfcdc5" if g == "other" else CLADE_COLOR[g], alpha=0.45 if g == "other" else 0.38,
                   lw=0, zorder=2)
    for o, c in GRAY_SHADE.items():
        m = (S.order.values == o) & (clade == "other")
        ax.scatter(x[m], y[m], s=13, marker="o", color=c, alpha=0.45, lw=0, zorder=2.5)
    for o, g in S.groupby("order"):
        if len(g) < MIN_LINE_N:
            continue
        m = (S.order == o).values
        slope = theta_fit(S, C, o, m)["slope"]
        lab = pd.Series(clade[m]).mode().iloc[0]
        col = GRAY_SHADE.get(o, GRAY_DEFAULT) if lab == "other" else CLADE_COLOR[lab]
        xs = np.linspace(x[m].min(), x[m].max(), 40)
        ys = y[m].mean() + slope * (xs - x[m].mean())
        ax.plot(xs, ys, color=col, lw=1.9, zorder=1.5, solid_capstyle="round")
        if lab != "other":
            continue
        kw = dict(fontsize=FS_SMALL, color=col, va="center", zorder=6)
        if o in GRAY_LEADER:
            ax.annotate(o, (xs[0], ys[0]), xytext=tuple(np.log10(GRAY_LEADER[o])), textcoords="data", ha="center",
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=0.6, shrinkA=1, shrinkB=3.5,
                                        mutation_scale=6), **kw)
        else:
            dx, dy, ha = GRAY_LABEL.get(o, (-3, 0, "right"))
            ax.annotate(o, (xs[0], ys[0]), xytext=(dx, dy), textcoords="offset points", ha=ha, **kw)
    # all-species quadratic: the table's coefficients are for theta centered on its mean
    Q = pd.read_csv(cfg.out("slippage_curvature.csv"))
    Q = Q[Q.model == "A ~ theta + theta^2"].set_index("term")
    assert Q.n.iloc[0] == len(S), "slippage_curvature.csv and slippage_species.csv differ in species"
    xc = x - x.mean()
    xs = np.linspace(xc.min(), xc.max(), 200)
    ax.plot(xs + x.mean(), y.mean() + Q.coef["theta"] * xs + Q.coef["theta^2"] * (xs ** 2 - (xc ** 2).mean()),
            color=INK, lw=3.6, zorder=5, ls=(0, (0.1, 1.7)), dash_capstyle="round")
    ax.set_xlim(left=np.log10(2.3e-4))        # room for the order names written before their lines
    log_ticks(ax, "x", [1e-3, 3e-3, 1e-2], lambda v: "%g" % float("%.1g" % v))
    log_ticks(ax, "y", [15, 30, 50, 100], lambda v: "%g×" % round(v))
    ax.set_xlabel(r"Heterozygosity ($\theta$)", color=INK2, fontsize=FS_LAB)
    ax.set_ylabel("Slippage amplitude ($A$)", color=INK2, fontsize=FS_LAB)
    ax.text(0.98, 0.97, r"$A \sim \theta$  $p$ = %s" "\n" r"$A \sim \theta^2$  $p$ = %s"
            % (p_math(Q.p["theta"]), p_math(Q.p["theta^2"])), transform=ax.transAxes, ha="right", va="top",
            fontsize=FS_NOTE, color=INK2, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
            zorder=6)
    title(ax, "C", "Boundary hypermutability decreases\nwith diversity across vertebrates")
    print("C: %d species; A ~ theta p %.1e, theta^2 p %.1e" % (len(S), Q.p["theta"], Q.p["theta^2"]))


# ---------------------------------------------------------------- D
def seq_label(fig, ax, seq, klab, x, y, target, col):
    """An example tract at (x, y), a bracket under it labeled with its k, and an arrow to the
    marker at `target`. The bracket is placed from the rendered text extent converted back
    to data coordinates; call only after the axes limits and position are final."""
    t = ax.text(x, y, seq, ha="center", va="center", fontsize=FS_NOTE, color=col, fontweight="bold", zorder=7)
    (x0, y0), (x1, y1) = ax.transData.inverted().transform(t.get_window_extent(renderer(fig)))
    top, bot = min(y0, y1), max(y0, y1)                 # the y axis is inverted
    h = bot - top
    yb = bot + 0.30 * h
    ax.plot([x0, x0, x1, x1], [yb - 0.22 * h, yb, yb, yb - 0.22 * h], color=col, lw=1.0, zorder=7,
            solid_joinstyle="miter", clip_on=False)
    ax.text((x0 + x1) / 2, yb + 0.12 * h, klab, ha="center", va="top", fontsize=13.9, color=col, zorder=7)
    xa = x0 + (0.25 if target[0] < x else 0.75) * (x1 - x0)
    ax.annotate("", xy=target, xytext=(xa, top), zorder=7,
                arrowprops=dict(arrowstyle="-|>", color=col, lw=0.9, shrinkA=1, shrinkB=6, mutation_scale=8))


def panel_d(fig, ax):
    T = pd.read_csv(cfg.out("theta_pgls.csv"))
    T = T[(T.group == "All species") & (T.subset == "all")]
    O = T[T.spectrum == "c60"].set_index("cls")                  # 60 parts
    W = T[T.spectrum == "c52cell"].set_index("cls")              # the same classes unsplit
    long_ = sorted([c for c in O.index if c.endswith("|long")], key=lambda c: O.log2fc[c])
    split = [c[:-5] for c in long_]
    rest = O.loc[[c for c in O.index if c not in long_ and c not in split]]
    rest_type = np.array([class_type(c) for c in rest.index])
    color, marker, sc, n, y_strip = pl.TYPE_COLOR, pl.TYPE_MARKER, 1.7, len(split), -1.1

    ax.set_facecolor(SURF)
    kinds = [k for k in ("CA", "CG", "Ts", "CpG", "TA") if (rest_type == k).any()]
    strip_y = {k: y_strip + (j - (len(kinds) - 1) / 2) * (0.78 / len(kinds)) for j, k in enumerate(kinds)}
    for k in kinds:
        v = rest.log2fc[rest_type == k]
        ax.plot([v.min(), v.max()], [strip_y[k]] * 2, color=color[k], lw=1.6 * sc, solid_capstyle="butt", zorder=3)
        ax.plot([v.median()] * 2, [strip_y[k] - 0.07, strip_y[k] + 0.07], color=INK, lw=0.8 * sc, zorder=4)
    ax.axhspan(y_strip - 0.45, y_strip + 0.45, color="#efeee9", zorder=0, lw=0)
    for i, (cl, c) in enumerate(zip(long_, split)):
        col, mk = color[class_type(c)], marker[class_type(c)]
        ax.plot([O.log2fc[cl], O.log2fc[c]], [i, i], color=col, lw=1.1 * sc, alpha=0.55, zorder=2,
                solid_capstyle="round")
        ax.plot([W.log2fc[c]] * 2, [i - 0.28, i + 0.28], color=INK, lw=1.0 * sc, zorder=4)
        ax.scatter([O.log2fc[cl]], [i], s=30 * sc ** 2, marker=mk, color=col, edgecolor=SURF, lw=0.6 * sc, zorder=5,
                   alpha=1.0 if O.q[cl] < 0.05 else FADE)
        # a nonsignificant remainder fades its outline only and keeps the opaque fill
        ax.scatter([O.log2fc[c]], [i], s=26 * sc ** 2, marker=mk, facecolor=SURF, lw=1.1 * sc, zorder=5,
                   edgecolor=col if O.q[c] < 0.05 else to_rgba(col, FADE))
    ax.axvline(0, color=pl.AXIS, lw=0.8 * sc, zorder=1)
    lo = min(O.log2fc.min(), W.log2fc.min()) - 0.12
    hi = max(O.log2fc.max(), W.log2fc.max()) + 0.12
    ax.set_xlim(lo, hi)
    ax.set_ylim(n + 0.45, y_strip - 0.6)                         # a band under the rows for the cues
    ticks = [v for v in (0.3, 0.4, 0.5, 0.7, 1.0, 1.2) if lo <= np.log2(v) <= hi]
    ax.set_xticks(np.log2(ticks))
    ax.set_xticklabels(["%g" % v for v in ticks])
    ax.set_yticks([y_strip] + list(range(n)))
    ax.set_yticklabels(["%d other classes" % len(rest)] + [motif(c) for c in split], fontsize=FS_TICK)
    ax.tick_params(colors=INK2, labelsize=FS_TICK, length=2 * sc, width=0.6 * sc)
    ax.tick_params(axis="y", length=0, pad=3 * sc)
    for lab, c in zip(ax.get_yticklabels()[1:], split):
        lab.set_color(color[class_type(c)])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(pl.AXIS)
    ax.grid(axis="x", color=pl.GRID, lw=0.5 * sc, zorder=0)
    ax.set_xlabel("Fold change in mutation share, $\\theta$ = 8×10$^{-4}$ to 8×10$^{-3}$", color=INK2,
                  fontsize=FS_LAB)
    ax.text(np.log2(0.97), n + 0.02, "$\\leftarrow$ falls with $\\theta$", ha="right", va="center",
            fontsize=FS_NOTE, color=INK2)
    ax.text(np.log2(1.03), n + 0.02, "rises with $\\theta$ $\\rightarrow$", ha="left", va="center",
            fontsize=FS_NOTE, color=INK2)
    hs = [Line2D([], [], ls="", marker="o", ms=4.5 * sc, color="#555", mec=SURF, label="$k\\geq$%d part" % cfg.K_LONG),
          Line2D([], [], ls="", marker="o", ms=4.2 * sc, mfc=SURF, mec="#555", mew=1.1 * sc, label="rest"),
          Line2D([], [], ls="", marker="|", ms=7 * sc, mew=1.0 * sc, color=INK, label="whole class")]
    ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.0, 0.12), frameon=False, fontsize=FS_NOTE,
              labelcolor=INK2, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.35)
    if "CpG" in kinds:
        ax.annotate(motif("CpG>TpG"), xy=(rest.log2fc[rest_type == "CpG"].min(), strip_y["CpG"]),
                    xytext=(np.log2(0.70), y_strip), ha="right", va="center", fontsize=FS_NOTE, color=color["CpG"],
                    zorder=6, arrowprops=dict(arrowstyle="-|>", color=color["CpG"], lw=0.9, shrinkA=2, shrinkB=1.5,
                                              mutation_scale=8))
    title(ax, "D", "Boundary SNVs drive the negative correlation\nof XXY" + r"$\leftrightarrow$"
          + "XYY frequencies with θ")
    row, col = split.index(EXAMPLE), color[class_type(EXAMPLE)]
    x_, y_ = EXAMPLE[0], EXAMPLE[2]
    # placed by fraction of the x range, in the gaps the rows below leave on either side
    seq_label(fig, ax, x_ * 5 + y_ * 3, "$k \\geq %d$" % cfg.K_LONG, lo + 0.155 * (hi - lo), row + 2.35,
              (O.log2fc[EXAMPLE + "|long"], row), col)
    seq_label(fig, ax, x_ * 2 + y_ * 2, "$k < %d$" % cfg.K_LONG, lo + 0.90 * (hi - lo), row + 0.95,
              (O.log2fc[EXAMPLE], row), col)
    for cl, c in zip(long_, split):
        print("D: %-8s long %.2f (q %.1g) | rest %.2f (q %.1g) | whole %.2f"
              % (c, 2 ** O.log2fc[cl], O.q[cl], 2 ** O.log2fc[c], O.q[c], 2 ** W.log2fc[c]))


# ---------------------------------------------------------------- figure
S = pd.read_csv(cfg.out("slippage_species.csv")).set_index("species")
ORDERS = pd.read_csv(cfg.out("slippage_vs_theta_orders.csv"))
ORDERS = ORDERS[ORDERS.parameter == "A"].set_index("order")
C = phylo.covariance(S.index)

y2 = R2_XLAB
y1 = y2 + R2_H + R2_TITLE + GAP12 + ROW1_XLAB
FH = y1 + TOP_H + TOP_IN
fig = plt.figure(figsize=(FW, FH), dpi=DPI)
fig.patch.set_facecolor(SURF)
width = FW * (RIGHT - LEFT)
top = fig.add_gridspec(1, 1, top=1 - TOP_IN / FH, bottom=y1 / FH, left=LEFT, right=RIGHT)[0].subgridspec(
    1, 2, width_ratios=[1, 2.1], wspace=0.78 / ((width - 0.78) / 2))
ax_a = fig.add_subplot(top[0])
panel_a(ax_a)
member = panel_b(fig, top[1], S, C)
xl, xd = FW * LEFT, FW * LEFT + C_W + D_GUT
panel_c(fig.add_axes([xl / FW, y2 / FH, C_W / FW, R2_H / FH]), S, C, member)
panel_d(fig, fig.add_axes([xd / FW, y2 / FH, (FW * RIGHT - D_KEY - xd) / FW, R2_H / FH]))
# the glyph sits at fixed heights of A's axes, in the empty upper left
glyph_y = [10 ** np.interp(f, [0, 1], np.log10(ax_a.get_ylim())) for f in (0.880, 0.744)]
event_glyph(ax_a, 2.3, *glyph_y)
for ext in ("png", "pdf"):
    fig.savefig(cfg.out("Figure4." + ext), dpi=DPI, facecolor=SURF)
plt.close(fig)
