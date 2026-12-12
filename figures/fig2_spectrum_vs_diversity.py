"""Figure 2. Mutation spectra vary with phylogeny and with genetic diversity.

A  Aitchison distance between the spectra of every species pair against divergence time
   (a random 30,000 of the pairs, jittered 2% in time), with the binned mean of all pairs
   and of the pairs within each class (05_pair_distances.py, pair_bins.csv panel A).
   Per-class curves are drawn because the pooled curve changes composition along the
   axis (mammals and birds at recent times, ray-finned fish at deep ones); it is dashed
   so the class curve under it stays visible.
B  the same binned means for the half of pairs most alike in theta, split into quintiles
   of the pair's mean log10 theta (panel B of pair_bins.csv).
C  all pairs split into quintiles of |difference in log10 theta| (panel C).
   In B and C only the two extreme quintiles are drawn at full weight and named on the
   lines, with the cut that defines them; the middle three are faint, so the ordering
   can still be checked. Each label's leader goes to the time bin where the two extremes
   are furthest apart (in C among bins between 30 and 150 Myr, the ones next to the room
   the labels have). The violin
   above the curves is the distribution of the banding variable over the pairs that
   were banded; every color covers one fifth of the pairs, so the long thin tails show
   how wide the outer quintiles are.
D  volcano of the 52-class scan over all species (03_theta_regressions.py): fold change
   of the fitted share from theta = 8e-4 to 8e-3 (the table's log2fc) against the BH q
   value. The axis is log2 but ticked in plain fold change. Classes with q >= 0.05 are
   open markers. Class names are written in the marker's color, for q < D_LABEL_QMAX
   only, most significant first and only where a collision-free position exists, so the
   crowded base of the volcano stays unlabeled.
E  for the classes significant in D (falling with theta on the left, most significant
   outermost; rising on the right), the correlation r of the share with log10 theta over
   all species and within every order fitted separately; a dot marks q < 0.05 within the
   row. The row under 'All species' counts the orders whose slope has the opposite sign
   to the all-species one (theta_pgls_order_signs.csv), so the panel's claim, that the
   orders agree, can be read off one row.

Everything drawn is read from the result tables; the only things computed here are
display aids: the kernel densities of the two violin keys and the positions of labels.
Type sizes are those of the other figures scaled by 15/13, because this figure is drawn
15 in wide and those 13 in, so all print at the same size.

Optional, used when present: order silhouettes data/phylopic/<Order>.png (drawn
left of the order names in E).
"""
import _path  # noqa: F401
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullFormatter, ScalarFormatter
from scipy.stats import gaussian_kde

import config as cfg
from mutspec import plotting as pl, io
from mutspec.classes import class_type

SURF, INK, MUTED, SPINE = pl.SURF, pl.INK, pl.INK2, pl.AXIS
GRID = "#ece9e1"
SC = 15.0 / 13.0
FS_TITLE, FS_LAB, FS_TICK, FS_NOTE, FS_CLS = (round(v * SC, 1) for v in (13.7, 13.0, 11.5, 11.0, 9.6))

TITLES = {"A": "Closely related species have\nmore similar mutation spectra",
          "B": "High-diversity species have\nmore similar mutation spectra",
          "C": "Species with dissimilar genetic\ndiversity have the most divergent\nmutation spectra",
          "D": "Mutation spectrum differences\nbetween high- and low-diversity species",
          "E": "Different orders' mutation spectra exhibit similar dependence on θ"}

NQ = 5
LEVEL = ["#2166ac", "#80b1d3", "#f0efec", "#f4a582", "#b2182b"]      # B: low to high mean theta
CONTR = ["#dadaeb", "#bcbddc", "#9e9ac8", "#756bb1", "#4a1486"]      # C: similar to different theta
PALE_LABEL = "#8a85bd"           # C's palest band is unreadable as text; its label is darker
PRGN = ["#762a83", "#9970ab", "#c2a5cf", "#e7d4e8", "#f4f2ee", "#d9f0d3", "#a6dba0", "#5aae61", "#1b7837"]

TYPE_KEY = ["CA", "CG", "TA", "Ts", "CpG"]                           # order of D's key
LABEL_COLOR = dict(pl.TYPE_COLOR, TA="#6b6b6b")   # the T<>A marker gray is too faint as text
D_LABEL_QMAX = 1e-5              # D names only classes with q below this
D_FIRST_Q = 1e-8                 # ... these first, with the wider search for a free position
LEADER_MIN = 15                  # label offset (pt) beyond which a leader line is drawn

# ---- layout, inches
FW = 15.0
L0, GAP, RM = 1.05, 0.95, 0.25
W = (FW - L0 - RM - 2 * GAP) / 3
R1_H, R2_H = 4.0, 5.05
Y2B = 1.75                       # under row 2: D's x label, E's captions and keys
TITLE2, XLAB1, TITLE1, TOPM = 0.85, 0.95, 1.10, 0.10
D_W = 4.3
SIL_W, SIL_H = 0.62, 0.19
DPI = 300


BOLD = dict(fontweight="bold")


def arrow(label):
    """'A[C>A]C' with a tight two-way arrow: the classes are unpolarized."""
    return label.replace(">", r"$\!\leftrightarrow\!$")


def base_style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(SPINE)
    ax.tick_params(colors=MUTED, labelsize=FS_TICK)
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- A-C
def violin_key(ax, data, edges, colors, title, lo_txt, hi_txt, fmt, x0, w, y0=0.80, h=0.10):
    """Horizontal violin in axes coordinates: the density of `data` mirrored about a
    center line, each band's slice filled in its color. `edges` are the NQ + 1 band
    edges on the scale of `data`; the two inner-most-but-one cuts are labeled below."""
    v = np.asarray(edges, float)
    x = np.asarray(data, float)
    if len(x) > 20000:                       # the density's shape does not need every pair
        x = np.random.default_rng(0).choice(x, 20000, replace=False)
    kde = gaussian_kde(x)
    g = np.linspace(v[0], v[-1], 400)
    dens = kde(g)
    half = 0.5 * h * dens / dens.max()

    def xat(val):
        return x0 + w * (val - v[0]) / (v[-1] - v[0])
    X, yc = xat(g), y0 + h / 2
    kw = dict(transform=ax.transAxes, clip_on=False)
    for k, col in enumerate(colors):
        m = (g >= v[k]) & (g <= v[k + 1])
        ax.fill_between(X[m], yc - half[m], yc + half[m], color=col, lw=0, zorder=6, **kw)
    ax.plot(np.r_[X, X[::-1], X[:1]], np.r_[yc + half, (yc - half)[::-1], yc + half[:1]],
            color=MUTED, lw=0.6, zorder=7, **kw)
    for val in v[1:-1]:
        hh = 0.5 * h * float(kde(val)[0]) / dens.max() + 0.012
        ax.plot([xat(val)] * 2, [yc - hh, yc + hh], color=MUTED, lw=0.8, zorder=8, **kw)
    for val in (v[1], v[-2]):
        ax.text(xat(val), y0 - 0.012, fmt(val), transform=ax.transAxes, ha="center", va="top",
                fontsize=FS_NOTE - 1.5, color=MUTED, zorder=9)
    ax.text(x0, y0 + h + 0.02, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=FS_NOTE,
            color=INK, zorder=7)
    ax.text(x0, yc, lo_txt + " ", transform=ax.transAxes, ha="right", va="center", fontsize=FS_NOTE,
            color=MUTED, zorder=7)
    ax.text(x0 + w, yc, " " + hi_txt, transform=ax.transAxes, ha="left", va="center", fontsize=FS_NOTE,
            color=MUTED, zorder=7)


def band_curves(ax, g, colors):
    """One binned-mean curve per quintile; returns the two extremes' data, the band edges
    and the time bins both extremes have, with the gap between them there."""
    curves = {}
    for k, col in enumerate(colors):
        q = g[g.band == "Q%d" % (k + 1)].sort_values("t_mid")
        ext = k in (0, NQ - 1)
        ax.plot(q.t_mid, q["mean"], "-o", color=col, lw=3.0 if ext else 1.2, ms=5.0 if ext else 0,
                mec="white", mew=0.5, alpha=1.0 if ext else 0.55, zorder=8 if ext else 3)
        curves[k] = q.set_index("bin")
    lo, hi = curves[0], curves[NQ - 1]
    both = lo.index.intersection(hi.index)
    gap = (lo.loc[both, "mean"] - hi.loc[both, "mean"]).abs()
    edges = np.r_[[curves[k].band_lo.iloc[0] for k in range(NQ)], hi.band_hi.iloc[0]]
    return lo, hi, edges, lo.loc[both, "t_mid"], gap


def name_line(ax, curve, b, text, xy, above, ha, col, rel=0.5):
    """Name a curve: text at axes fraction xy (fixed, in the room the panel leaves between
    the key, the curves and the axis), `above` or below the curve, with a leader to the
    curve's point at time bin b."""
    ax.annotate(text, (curve.t_mid[b], curve["mean"][b]), xytext=xy, textcoords="axes fraction", ha=ha,
                va="bottom" if above else "top", fontsize=FS_NOTE, color=col, linespacing=1.25, zorder=9,
                arrowprops=dict(arrowstyle="-", lw=0.8, color=col, shrinkA=1, shrinkB=4,
                                relpos=(rel, 0 if above else 1)), **BOLD)


def headroom(ax):
    """Room above the curves for the violin key."""
    ax.relim()
    ax.autoscale(axis="y")
    lo, hi = ax.get_ylim()
    hi += 0.10 * (hi - lo)
    ax.set_ylim(lo, lo + (hi - lo) / 0.76)


def sci(v):
    m, e = ("%.1e" % v).split("e")
    return r"%s$\times$10$^{%d}$" % (m, int(e))


def draw_row1(axes):
    B = pd.read_csv(cfg.out("pair_bins.csv"))
    Q = pd.read_csv(cfg.out("pairs.csv.gz"), usecols=["time", "dist", "theta_mean", "theta_absdiff"])
    A = B[B.panel == "A"]
    allp = A[A.band == "all"].sort_values("t_mid")
    for ax in axes:
        base_style(ax)
        ax.set_xscale("log")
        ax.set_xticks([10, 20, 30, 50, 100, 200, 400, 600])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(allp.t_lo.min() * 0.93, allp.t_hi.max() * 1.04)      # the span of the time bins

    # ---- A
    ax = axes[0]
    rs = np.random.RandomState(3)
    sub = rs.choice(len(Q), size=min(30000, len(Q)), replace=False)
    # multiplicative jitter: on a log axis an additive one is invisible at deep times
    ax.plot(Q.time.values[sub] * np.exp(rs.normal(0, 0.02, len(sub))), Q.dist.values[sub], ".",
            color="#8fa3ae", ms=1.3, alpha=0.18, zorder=1)
    for c in pl.GROUP_ORDER:
        g = A[A.band == c].sort_values("t_mid")
        if len(g) >= 2:
            ax.plot(g.t_mid, g["mean"], "-o", color=pl.GROUP_COLOR[c], lw=1.9, ms=3.2, mec="white", mew=0.5,
                    zorder=4, label=c)
    ax.plot(allp.t_mid, allp["mean"], color=INK, lw=2.2, ls=(0, (4.5, 3.0)), zorder=6, label="All pairs")
    leg = ax.legend(frameon=False, fontsize=FS_NOTE, labelcolor=MUTED, loc="upper left",
                    title="Mean distance, by class", title_fontsize=FS_NOTE)
    leg.get_title().set_color(MUTED)
    ax.set_ylabel("Pairwise distance between\nmutation spectra (Aitchison)", fontsize=FS_LAB, color=MUTED)
    axes[1].set_xlabel("Divergence time between species (millions of years)", fontsize=FS_LAB, color=MUTED,
                       labelpad=8)

    # ---- B: the half of pairs most alike in theta (the subset 05_pair_distances.py banded)
    lo, hi, qB, tmid, gap = band_curves(axes[1], B[B.panel == "B"], LEVEL)
    b = gap.idxmax()
    gm = r"$\sqrt{\theta_1\theta_2}$"
    name_line(axes[1], lo, b, "Species pairs with lowest diversity:\n%s < %s" % (gm, sci(10 ** qB[1])),
              (0.81, 0.56), True, "right", LEVEL[0], rel=0.9)
    name_line(axes[1], hi, b, "Species pairs with\nhighest diversity:\n%s > %s" % (gm, sci(10 ** qB[-2])),
              (1.05, 0.20), False, "right", LEVEL[-1], rel=0.62)
    alike = Q.theta_mean.values[(Q.theta_absdiff <= Q.theta_absdiff.median()).values]
    u = 1e-3
    violin_key(axes[1], alike, qB, LEVEL, r"Geometric mean $\theta$ of the pair  ($\times10^{-3}$, log scale)",
               "%.1f" % (10 ** qB[0] / u), "%.1f" % (10 ** qB[-1] / u), lambda z: "%.1f" % (10 ** z / u),
               x0=0.11, w=0.70)
    print("B: mean-theta cuts %s; extremes furthest apart at %.0f Myr"
          % (", ".join("%.2e" % 10 ** v for v in qB), tmid[b]))

    # ---- C: all pairs; |d log10 theta| written as the fold difference
    lo, hi, qC, tmid, gap = band_curves(axes[2], B[B.panel == "C"], CONTR)
    b = gap[(tmid > 30) & (tmid < 150)].idxmax()
    ratio = r"$\theta_{\rm high}/\theta_{\rm low}$"
    name_line(axes[2], hi, b, "Species pairs with most different\ndiversity: %s > %.1f" % (ratio, 10 ** qC[-2]),
              (0.46, 0.545), True, "center", CONTR[-1])
    name_line(axes[2], lo, b, "Species pairs with\nmost similar diversity:\n%s < %.1f" % (ratio, 10 ** qC[1]),
              (0.53, 0.15), False, "left", PALE_LABEL, rel=0.05)
    violin_key(axes[2], Q.theta_absdiff.values, qC, CONTR, r"Fold difference in $\theta$ within the pair  (log scale)",
               "1", "%.0f" % 10 ** qC[-1], lambda z: "%.1f" % 10 ** z, x0=0.08, w=0.72)
    print("C: fold-difference cuts %s; extremes furthest apart (30-150 Myr) at %.0f Myr"
          % (", ".join("%.2f" % 10 ** v for v in qC), tmid[b]))

    for ax in axes[1:]:
        headroom(ax)
    for ax, key in zip(axes, "ABC"):
        ax.set_title("%s. %s" % (key, TITLES[key]), fontsize=FS_TITLE, color=INK, loc="left", pad=8,
                     linespacing=1.12, **BOLD)


# ---------------------------------------------------------------- D
def place_labels(ax, fig, X, Y, idx, labels, colors, obstacles, fs, radii, drop_crowded):
    """Greedy label placement in display space. For each point in idx (in the order
    given) take the first candidate offset whose text box clears the placed labels,
    every marker, the obstacles, other labels' leaders, and the axes; a label more than
    LEADER_MIN pt from its point gets a leader, which must not cross a placed label.
    A close label that sits about as near to another marker as to its own is moved out
    to a short leader. `radii`: rings of candidate offsets (pt) tried after the six
    close ones. drop_crowded: leave out a label with no collision-free position
    (otherwise it takes the least bad one)."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    pts = ax.transData.transform(np.column_stack([X, Y]))
    abox = ax.get_window_extent(rend)
    px = fig.dpi / 72.0
    rad = 3.0 * px                                   # marker radius
    placed = [o.get_window_extent(rend).expanded(1.05, 1.3) for o in obstacles]
    segs = []                                        # leaders, as points sampled along them

    def ring(r):
        return [(r * np.cos(a), r * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]

    def leader(i, bb):
        # annotate draws the leader from the point toward the center of the text box
        tt = np.linspace(0.08, 0.98, 30)
        return np.column_stack([pts[i, 0] + tt * ((bb.x0 + bb.x1) / 2 - pts[i, 0]),
                                pts[i, 1] + tt * ((bb.y0 + bb.y1) / 2 - pts[i, 1])])

    def hits(sg, bb):
        return ((sg[:, 0] > bb.x0) & (sg[:, 0] < bb.x1) & (sg[:, 1] > bb.y0) & (sg[:, 1] < bb.y1)).any()

    def annotate(i, dx, dy, far, color):
        return ax.annotate(labels[i], (X[i], Y[i]), xytext=(dx, dy), textcoords="offset points", fontsize=fs,
                           color=color, ha="left" if dx > 0 else ("right" if dx < 0 else "center"), va="bottom",
                           zorder=6, arrowprops=dict(arrowstyle="-", lw=0.6, color=MUTED, shrinkA=0,
                                                     shrinkB=4) if far else None)

    def search(i, offsets):
        best = None
        for dx, dy in offsets:
            t = annotate(i, dx, dy, False, INK)
            bb = t.get_window_extent(rend).expanded(1.04, 1.1)
            t.remove()
            cost = sum(bb.overlaps(p) for p in placed)
            cost += int(((pts[:, 0] > bb.x0 - rad) & (pts[:, 0] < bb.x1 + rad)
                         & (pts[:, 1] > bb.y0 - rad) & (pts[:, 1] < bb.y1 + rad)).sum())
            if bb.x0 < abox.x0 or bb.x1 > abox.x1 or bb.y0 < abox.y0 or bb.y1 > abox.y1:
                cost += 100
            cost += sum(hits(sg, bb) for sg in segs)
            if np.hypot(dx, dy) > LEADER_MIN:
                sg = leader(i, bb)
                cost += sum(hits(sg, p) for p in placed)
            if best is None or cost < best[0]:
                best = (cost, dx, dy, bb)
            if cost == 0:
                break
        return best

    def ambiguous(i, bb):
        gx = np.maximum(np.maximum(bb.x0 - pts[:, 0], pts[:, 0] - bb.x1), 0)
        gy = np.maximum(np.maximum(bb.y0 - pts[:, 1], pts[:, 1] - bb.y1), 0)
        dist = np.hypot(gx, gy)
        other = np.hypot(*(pts - pts[i]).T) > 2 * px
        return other.any() and dist[other].min() < 1.5 * dist[i] + 3 * px

    offs = [(7, 5), (7, -11), (-7, 5), (-7, -11), (0, 9), (0, -15)]
    for r in radii:
        offs += ring(r)
    for i in idx:
        best = search(i, offs)
        force = False
        if best[0] == 0 and np.hypot(best[1], best[2]) <= LEADER_MIN and ambiguous(i, best[3]):
            alt = search(i, ring(LEADER_MIN + 4) + ring(LEADER_MIN + 9))
            best = alt if alt[0] == 0 else best
            force = True
        if drop_crowded and best[0] > 0:
            continue
        _, dx, dy, bb = best
        far = force or np.hypot(dx, dy) > LEADER_MIN
        annotate(i, dx, dy, far, colors[i])
        placed.append(bb)
        if far:
            segs.append(leader(i, bb))


def volcano(ax, fig, V):
    X, Y, q = V.log2fc.values, -np.log10(V.q.values), V.q.values
    ty = np.array([class_type(c) for c in V.cls])
    base_style(ax)
    ax.tick_params(length=3, width=0.7)
    ax.axhline(-np.log10(0.05), color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.axvline(0, color=SPINE, lw=1.0, zorder=1)
    sig = q < 0.05
    for k in TYPE_KEY:
        m, col, mk = ty == k, pl.TYPE_COLOR[k], pl.TYPE_MARKER[k]
        ms = 7.6 if mk == "D" else 8.6
        ax.plot(X[m & sig], Y[m & sig], ls="", marker=mk, ms=ms, mfc=col, mec=SURF, mew=0.8, zorder=4)
        ax.plot(X[m & ~sig], Y[m & ~sig], ls="", marker=mk, ms=ms - 0.5, mfc=SURF, mec=col, mew=1.2, zorder=3)
    ax.set_xlim(X.min() - 0.07, X.max() + 0.13)
    top = Y.max() * 1.10
    band = 0.075 * top                                   # under y = 0, for the direction cues
    ax.set_ylim(-band, top)
    yt = np.arange(0, top, 5)
    ax.set_yticks(yt)
    ax.set_yticklabels(["1" if v == 0 else "10$^{-%d}$" % v for v in yt])
    lo, hi = ax.get_xlim()
    fc = [v for v in (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4) if lo <= np.log2(v) <= hi]
    ax.set_xticks(np.log2(fc))
    ax.set_xticklabels(["%g" % v for v in fc])
    ax.set_ylabel("BH q value", fontsize=FS_LAB, color=MUTED, labelpad=3)
    ax.set_xlabel("Fold change in mutation share,\n$\\theta$ = 8$\\times$10$^{-4}$ to 8$\\times$10$^{-3}$",
                  fontsize=FS_LAB, color=MUTED, labelpad=4, linespacing=1.15)
    obs = [ax.text(1.0, -np.log10(0.05), "q = 0.05", transform=ax.get_yaxis_transform(), ha="right",
                   va="bottom", fontsize=FS_NOTE - 1, color=MUTED),
           ax.text(-0.012, -0.55 * band, "$\\leftarrow$ falls with $\\theta$", ha="right", va="center",
                   fontsize=FS_NOTE, color=MUTED),
           ax.text(0.012, -0.55 * band, "rises with $\\theta$ $\\rightarrow$", ha="left", va="center",
                   fontsize=FS_NOTE, color=MUTED)]
    strip = Rectangle((0, -np.log10(0.05) - 0.012 * top), 1, 0.024 * top, transform=ax.get_yaxis_transform(),
                      alpha=0, lw=0)                     # the q line, as an obstacle for labels
    ax.add_patch(strip)
    # type key in the empty upper right, significance key in the empty middle
    hs = [Line2D([], [], ls="", marker=pl.TYPE_MARKER[k], ms=9, color=pl.TYPE_COLOR[k], label=pl.TYPE_NAME[k])
          for k in TYPE_KEY]
    leg = ax.legend(handles=hs, title="Mutation type", loc="upper right", bbox_to_anchor=(1.0, 0.985),
                    frameon=False, fontsize=FS_NOTE, title_fontsize=FS_NOTE, labelcolor=MUTED,
                    handletextpad=0.2, borderaxespad=0, labelspacing=0.35)
    leg.get_title().set_color(MUTED)
    leg._legend_box.align = "left"
    ax.add_artist(leg)
    leg2 = ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=9, mfc="#5a5955", mec=SURF, label="q < 0.05"),
                              Line2D([], [], ls="", marker="o", ms=8.5, mfc=SURF, mec="#5a5955", mew=1.2,
                                     label="not significant")],
                     loc="upper left", bbox_to_anchor=(0.30, 0.80), frameon=False, fontsize=FS_NOTE,
                     labelcolor=MUTED, handletextpad=0.2, borderaxespad=0, labelspacing=0.35)
    labels = [arrow(c) for c in V.cls]
    colors = [LABEL_COLOR[t] for t in ty]
    order = list(np.argsort(q))
    first = [i for i in order if q[i] < min(D_FIRST_Q, D_LABEL_QMAX)]
    rest = [i for i in order if q[i] < D_LABEL_QMAX and i not in first]
    keep_clear = tuple(obs) + (leg, leg2, strip)
    place_labels(ax, fig, X, Y, first, labels, colors, keep_clear, FS_CLS + 1, (17, 26, 37, 50, 64), False)
    n_first = len(ax.texts)
    place_labels(ax, fig, X, Y, rest, labels, colors, keep_clear + tuple(ax.texts), FS_CLS + 1, (), True)
    return int(sig.sum()), len(first), len(ax.texts) - n_first, len(rest)


# ---------------------------------------------------------------- E
def silhouette(order, color):
    """data/phylopic/<order>.png recolored and trimmed, as an OffsetImage, or None."""
    path = cfg.data("phylopic", order + ".png")
    if not os.path.exists(path):
        return None
    a = plt.imread(path)
    alpha = a[..., -1] if a.ndim == 3 and a.shape[2] in (2, 4) else 1.0 - a.reshape(a.shape[0], a.shape[1], -1)[..., 0]
    rows, cols = np.flatnonzero(alpha.max(1) > 0.02), np.flatnonzero(alpha.max(0) > 0.02)
    if not len(rows) or not len(cols):
        return None
    alpha = alpha[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    rgba = np.zeros(alpha.shape + (4,))
    rgba[..., :3], rgba[..., 3] = to_rgb(color), alpha
    # OffsetImage draws at zoom x pixels x (dpi / 72), so the zoom is in points per pixel
    z = 72.0 * min(SIL_H / alpha.shape[0], SIL_W / alpha.shape[1])
    return OffsetImage(rgba, zoom=z, interpolation="bilinear")


def heatmap(fig, FH, x0, y0, w, h, T, signs):
    """E, placed in figure inches. T: theta_pgls rows of the c52 spectrum."""
    A = T[T.group == "All species"].set_index("cls")
    neg = A[(A.q < 0.05) & (A.slope < 0)].sort_values("q").index.tolist()
    pos = A[(A.q < 0.05) & (A.slope > 0)].sort_values("q", ascending=False).index.tolist()
    rows, rcol = pl.order_rows(T, io.panel())
    orders = rows[1:]
    gapc = 0.7                                           # between the falling and rising blocks
    xs = list(range(len(neg))) + [len(neg) + gapc + i for i in range(len(pos))]
    cols = neg + pos
    ncol = len(neg) + gapc + len(pos)
    Qm = T.pivot(index="group", columns="cls", values="q").loc[rows, cols]
    Rm = T.pivot(index="group", columns="cls", values="r").loc[rows, cols]
    # orders whose slope has the opposite sign to the all-species slope
    assert (signs.orders_n[cols] == len(orders)).all()
    flips = pd.Series({c: int(signs.orders_n[c] - signs.orders_neg[c]) if c in neg else int(signs.orders_neg[c])
                       for c in cols})
    # the count row is set off from both neighbors: its label is two lines
    ypos = {"All species": 0.0, "flips": 1.35}
    ypos.update({o: 2.9 + i for i, o in enumerate(orders)})
    ybot = 2.9 + len(orders)

    rend = fig.canvas.get_renderer()
    namew = 0.0
    for o in orders:
        t = fig.text(0, 0, o, fontsize=FS_NOTE)
        namew = max(namew, t.get_window_extent(rend).width / fig.dpi)
        t.remove()
    sil = {o: silhouette(o, rcol[o]) for o in orders}
    lab_w = SIL_W + 0.10 + namew + 0.12
    head_h = 1.25
    ax = fig.add_axes([(x0 + lab_w) / FW, y0 / FH, (w - lab_w) / FW, (h - head_h) / FH])
    ax.set_xlim(0, ncol)
    ax.set_ylim(ybot + 0.1, 0)
    ax.axis("off")
    vmax = np.ceil(np.nanmax(np.abs(Rm.values)) * 10) / 10
    cm = LinearSegmentedColormap.from_list("prgn", PRGN)
    norm = Normalize(-vmax, vmax)
    for row in rows:
        y = ypos[row]
        for x, c in zip(xs, cols):
            r, q = Rm.loc[row, c], Qm.loc[row, c]
            ax.add_patch(Rectangle((x, y), 1, 1, facecolor=cm(norm(r)), edgecolor=SURF, lw=0.9))
            if q < 0.05:
                ax.plot(x + 0.5, y + 0.5, "o", ms=3.4, color="white" if abs(r) > 0.6 * vmax else INK, mew=0,
                        zorder=5)
    # sign-reversal row: a neutral cell, darker the fewer reversals, with the count
    for x, c in zip(xs, cols):
        k = flips[c]
        g = min(0.55 + 0.38 * k / (len(orders) / 2), 0.96)
        ax.add_patch(Rectangle((x, ypos["flips"]), 1, 1, facecolor=(g, g, g * 0.985), edgecolor=SURF, lw=0.9))
        ax.text(x + 0.5, ypos["flips"] + 0.52, "%d" % k, ha="center", va="center", fontsize=FS_CLS - 0.5,
                color=INK if g > 0.7 else "white")
    # header: type color block and class name
    for x, c in zip(xs, cols):
        ax.add_patch(Rectangle((x + 0.05, -0.55), 0.9, 0.38, facecolor=pl.TYPE_COLOR[class_type(c)],
                               edgecolor="none", clip_on=False))
        ax.text(x + 0.5, -0.66, arrow(c), rotation=90, ha="center", va="bottom", fontsize=FS_NOTE, color=INK,
                clip_on=False)
    # row labels
    cw = (w - lab_w) / ncol
    ax.text(-0.25, ypos["All species"] + 0.5, "All species", ha="right", va="center", fontsize=FS_NOTE,
            color=INK, clip_on=False, **BOLD)
    ax.text(-0.25, ypos["flips"] + 0.5, "Number of sign reversals\n(out of %d orders)" % len(orders), ha="right",
            va="center", fontsize=FS_NOTE - 1, color=MUTED, clip_on=False, linespacing=1.1)
    xsil = -0.25 - (namew + 0.10) / cw
    for o in orders:
        y = ypos[o] + 0.5
        ax.text(-0.25, y, o, ha="right", va="center", fontsize=FS_NOTE, color=rcol[o], clip_on=False)
        if sil[o] is not None:
            ax.add_artist(AnnotationBbox(sil[o], (xsil, y), xycoords="data", box_alignment=(1, 0.5),
                                         frameon=False, annotation_clip=False))
    yb = ybot + 0.35
    for (a, b), cap in (((0, len(neg)), "share falls with $\\theta$"),
                        ((len(neg) + gapc, ncol), "share rises with $\\theta$")):
        ax.plot([a + 0.1, b - 0.1], [yb, yb], color=MUTED, lw=1.0, clip_on=False)
        ax.text((a + b) / 2, yb + 0.2, cap, ha="center", va="top", fontsize=FS_NOTE, color=MUTED, clip_on=False)
    cax = fig.add_axes([(x0 + lab_w) / FW, (y0 - 1.05) / FH, 2.4 / FW, 0.15 / FH])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cm), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks([-vmax, 0, vmax] if vmax < 0.95 else [-0.8, -0.4, 0, 0.4, 0.8])
    cb.ax.tick_params(labelsize=FS_NOTE - 1, colors=MUTED, length=2)
    cb.set_label("Correlation of share with log$_{10}\\theta$ within the row", fontsize=FS_NOTE, color=MUTED,
                 labelpad=3)
    fig.text((x0 + w) / FW, (y0 - 0.95) / FH, "●  q < 0.05 within the row", fontsize=FS_NOTE, color=MUTED,
             va="top", ha="right")
    nsig = (Qm.loc[orders] < 0.05).sum(1)
    return orders, len(neg), len(pos), flips, nsig, [o for o in orders if sil[o] is None]


# ---------------------------------------------------------------- figure
def main():
    T = pd.read_csv(cfg.out("theta_pgls.csv"))
    T = T[(T.spectrum == "c52") & (T.subset == "all")]
    V = T[T.group == "All species"].dropna(subset=["log2fc"]).sort_values("q").reset_index(drop=True)
    signs = pd.read_csv(cfg.out("theta_pgls_order_signs.csv"))
    signs = signs[signs.spectrum == "c52"].set_index("cls")

    y1 = Y2B + R2_H + TITLE2 + XLAB1
    FH = y1 + R1_H + TITLE1 + TOPM
    fig = plt.figure(figsize=(FW, FH), dpi=DPI, facecolor=SURF)
    top = [fig.add_axes([(L0 + i * (W + GAP)) / FW, y1 / FH, W / FW, R1_H / FH]) for i in range(3)]
    draw_row1(top)

    axD = fig.add_axes([L0 / FW, Y2B / FH, D_W / FW, R2_H / FH])
    nsig, nfirst, nrest, nrest_all = volcano(axD, fig, V)
    # hanging indent: the letter is its own text, so the title's second line starts under
    # the first word, not under 'D.'
    kw = dict(fontsize=FS_TITLE, color=INK, va="bottom", ha="left", linespacing=1.12, **BOLD)
    ty = (Y2B + R2_H + 0.13) / FH
    body = fig.text(0, ty, TITLES["D"], **kw)
    probe = fig.text(0, 0, "D. ", **kw)
    wl = probe.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    probe.remove()
    body.set_x((L0 - 0.85 + wl) / FW)
    fig.text((L0 - 0.85) / FW, ty, "D.\n", **kw)

    xE = L0 + D_W + 0.55
    orders, nneg, npos, flips, osig, nosil = heatmap(fig, FH, xE, Y2B, FW - RM - xE, R2_H, T, signs)
    fig.text((xE + 0.55) / FW, ty, "E. " + TITLES["E"], fontsize=FS_TITLE, color=INK, va="bottom", ha="left", **BOLD)

    M = pd.read_csv(cfg.out("pair_mantel.csv")).iloc[0]
    print("A-C: %d species, %d pairs (Mantel r = %.3f, p = %.3g, not drawn)" % (M.n_species, M.n_pairs, M.r, M.p))
    print("D: %d species; %d of %d classes q < 0.05; %d labeled of %d with q < %g"
          % (V.n.iloc[0], nsig, len(V), nfirst + nrest, nfirst + nrest_all, D_LABEL_QMAX))
    print("E: %d falling + %d rising classes, %d orders; sign reversals per class: min %d, median %g, max %d"
          % (nneg, npos, len(orders), flips.min(), flips.median(), flips.max()))
    print("E: classes with q < 0.05 within each order: " + ", ".join("%s %d" % (o, osig[o]) for o in orders))
    if nosil:
        print("E: no silhouette in %s for: %s" % (cfg.data("phylopic"), ", ".join(nosil)))
    for ext in ("png", "pdf"):
        fig.savefig(cfg.out("Figure2." + ext), dpi=DPI, facecolor=SURF)
    plt.close(fig)


if __name__ == "__main__":
    main()
