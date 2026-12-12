"""Figure 3. Body mass and age at maturity as further axes of spectrum evolution.

A  Body-mass volcano: fold change of each of the 52 class shares per tenfold increase in
   adult body mass, with theta in the model (07_life_history.py, trait set 'mass':
   measured masses only), against its Benjamini-Hochberg q.
B  The mass effect on the 16 C<>A classes (coefficient / mean share, as a percent change
   in share per tenfold mass, +- SE) against each class's enrichment in the headline
   signature of 08_cosmic_signatures.py (SBS36), with the 1/SE^2-weighted line, Pearson r
   and its permutation p.
C  Maturity volcanoes within birds, ray-finned fish and mammals: fold change per tenfold
   later female maturity with theta and mass in the model (10_maturity_by_class.py).
D  The mammalian maturity effect on each class (percent change in share per tenfold age
   at maturity, +- SE) against the effect of parental age on the class's share of human
   de novo mutations, with the 1/SE^2-weighted line; r and its p from re-simulating
   maturity on the tree (11_parental_age.py).

Why it is drawn this way
  - Four units instead of six equal panels. The three maturity volcanoes are one plot
    drawn three times, so they share a y axis and an x label. They cannot share an x
    axis: the two significant fish classes sit far to the right and would squash birds
    and mammals. Mammals are the last cell, next to D, the comparison the text makes.
  - Volcano x axes are log2 fold change but ticked in plain fold change; y is -log10 q
    ticked in q. Filled markers are q < 0.05, open ones are not.
  - B and D plot the relative coefficient as a percent change in share so they read
    against the volcanoes' fold changes. D has vertical error bars only: both sets on
    52 points hide the correlation.
  - 'Per tenfold increase', because 'per decade' reads as ten years on an axis about age.
  - Labels take their marker's color (a darker gray for T<>A, whose marker gray is too
    faint as text). They are placed greedily so that a label covers no marker, no other
    label, no leader and no note; a leader is drawn when a label had to move away. Each
    panel names its most significant classes first and then as many more as fit without
    a collision. A names only classes with q < A_LABEL_QMAX and gives the later ones
    close offsets only: with leaders its lower half fills with crossing lines. The birds
    cell also names every significant C<>A class (its overlap with the mass axis of A).
    B names the classes with signature enrichment > B_ENRICH_MIN at hand-set offsets, because the
    placer does not see the fit line or the error bars.
  - Marker colors follow the COSMIC convention (C<>A blue, C<>G black, C<>T red, T<>A
    gray, CpG transitions a darker red); red and gray can merge under deuteranopia, so
    each type also has its own marker shape.
  - Silhouettes in C are optional: PhyloPic PNGs read from data/phylopic/<name>.png if
    present (see CELLS for the names), drawn in a neutral color because blue and black
    are mutation types here. Without the files the cells are drawn without them.

Reads results/lh_trait_sets.csv, cosmic_headline_mass.csv, cosmic_headline_mass_summary.csv,
maturity_by_class.csv, maturity_vectors.csv, parental_age_signatures.csv,
parental_age_vs_maturity.csv. Writes results/Figure3.{png,pdf}.
"""
import _path  # noqa: F401
import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Rectangle
import config as cfg
from mutspec import plotting as pl
from mutspec.classes import class_type

SURF, INK, MUTED, GRID, SPINE = pl.SURF, pl.INK, pl.INK2, pl.GRID, pl.AXIS
# type key -> (marker color, marker, label text color); drawn in this order
TYPES = [("CA", "#1a9fd9", "o", "#1a9fd9"), ("CG", "#262626", "s", "#262626"), ("Ts", "#e0302b", "^", "#e0302b"),
         ("CpG", "#7a1414", "v", "#7a1414"), ("TA", "#9a9a9a", "D", "#6b6b6b")]
LABEL_COLOR = {k: c for k, _, _, c in TYPES}
KEY_ORDER = ("CA", "CG", "TA", "Ts", "CpG")
LINE = "#4a4945"                  # fit lines
SIL_COLOR = "#5c5a55"             # silhouettes
LR = r"$\leftrightarrow$"         # mathtext: the text fonts lack the glyph
FS_TITLE, FS_LAB, FS_TICK, FS_NOTE, FS_CLS = 13.7, 13.0, 11.5, 11.0, 9.6
DPI = 200                         # labels are placed in display space, so the figure is saved at its own dpi

A_LABEL_QMAX = 1e-4               # panel A names only classes with q below this
A_NLAB = 6
# clade -> (display name, silhouette file stem, classes named first, type named whenever significant)
CELLS = [("Aves", "Birds", "Passeriformes", 4, "CA"),
         ("Actinopteri", "Ray-finned fish", "Perciformes", 2, None),
         ("Mammalia", "Mammals", "Carnivora", 4, None)]
B_ENRICH_MIN = 4                  # panel B names every class with signature enrichment above this,
LABEL_B = {"C[C>A]T": (4, 22), "T[C>A]C": (-8, -22), "T[C>A]A": (-34, -24), "T[C>A]T": (4, -46),
           "G[C>A]A": (-4, 24), "G[C>A]T": (4, 26)}        # at these offsets (points)
LABEL_D = ["C[C>G]G", "A[C>T]G", "T[T>A]A", "A[C>G]G"]    # panel D: named first
TITLES = {"A": "Large body size is associated with more CpG transitions\nand fewer C%sA, T%sA transversions" % (LR, LR),
          "B": "Trinucleotide profile of the C%sA body mass association\nmirrors the oxidative damage signature SBS36" % LR,
          "C": "Birds, fish, and mammals show different mutation spectrum\ncorrelations with age of reproductive maturity",
          "D": "The mammalian maturity response mirrors\nthe human parental aging signature"}

# ---- layout, inches
FW = 13.0
R1_H, R2_H = 3.7, 2.85
TITLE_H, XLAB1, XLAB2, GAP, TOP = 0.72, 0.90, 0.95, 0.12, 0.08
YLAB = 0.85                       # y label + tick labels left of an axes; titles start there
A_X, A_W = 1.05, 5.2
B_X, B_W = 7.75, 3.7
KEY_X = 11.62
CELL_W, CELL_GAP = 2.27, 0.20
D_W = 2.8
D_X = FW - 0.2 - D_W
D_TITLE_X = 8.52                  # D's title starts left of its y label, or it runs off the page


def arrow(c):
    """Class label with a two-way arrow: the classes are unpolarized."""
    return c.replace(">", r"$\!\leftrightarrow\!$")


def minus(s):
    return s.replace("-", "−")


def pm(p):
    """p as a x 10^b below 0.01."""
    if p >= 0.01:
        return "%.2g" % p
    m, e = ("%.0e" % p).split("e")
    return r"%s$\times$10$^{%d}$" % (m, int(e))


def style_axes(ax):
    ax.set_facecolor(SURF)
    ax.tick_params(colors=MUTED, labelsize=FS_TICK, length=2, width=0.5, pad=1.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(SPINE)
        ax.spines[s].set_linewidth(0.6)


def place_labels(ax, fig, X, Y, lab_idx, labels, obstacles=(), fs=FS_CLS, radii=(22, 34, 48, 64), fixed=None,
                 drop_crowded=False, disambiguate=False, colors=None, leader_min=15):
    """Greedy label placement in display space. For each point of lab_idx, in order, take
    the first candidate offset whose text box clears every placed label, every marker,
    the obstacles (artists: notes, a legend), every leader and the axes edge; if none
    does, take the cheapest, or leave the label out when drop_crowded.

    radii        rings of candidate offsets (points) tried after the six close ones
    fixed        {index: (dx, dy)} offsets in points, placed first without a search
    disambiguate a close label about as near to another marker as to its own gets a leader
    colors       text color per point
    leader_min   offset (points) beyond which a label gets a leader line
    The axes must already have their final position and limits."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    pts = ax.transData.transform(np.column_stack([X, Y]))
    abox = ax.get_window_extent(rend)
    p2px = fig.dpi / 72.0
    rad = 6.0                                           # clearance around a marker, pixels
    placed = [o.get_window_extent(rend).expanded(1.05, 1.3) for o in obstacles]
    segs = []                                           # leaders, as points sampled along them
    props = dict(textcoords="offset points", fontsize=fs, va="bottom", zorder=6)
    line = dict(arrowstyle="-", lw=0.6, color=MUTED, shrinkA=0, shrinkB=4)

    def ha(dx):
        return "left" if dx > 0 else ("right" if dx < 0 else "center")

    def leader(i, bb):
        # annotate aims the leader at the center of the text box, not at the text anchor
        x0, y0 = pts[i]
        t = np.linspace(0.08, 0.98, 30)
        return np.column_stack([x0 + t * ((bb.x0 + bb.x1) / 2 - x0), y0 + t * ((bb.y0 + bb.y1) / 2 - y0)])

    def inside(sg, bb):
        return ((sg[:, 0] > bb.x0) & (sg[:, 0] < bb.x1) & (sg[:, 1] > bb.y0) & (sg[:, 1] < bb.y1)).any()

    def search(i, offsets):
        best = None
        for dx, dy in offsets:
            t = ax.annotate(labels[i], (X[i], Y[i]), xytext=(dx, dy), ha=ha(dx), **props)
            bb = t.get_window_extent(rend).expanded(1.04, 1.1)
            t.remove()
            cost = sum(bb.overlaps(p) for p in placed)
            cost += int(((pts[:, 0] > bb.x0 - rad) & (pts[:, 0] < bb.x1 + rad)
                         & (pts[:, 1] > bb.y0 - rad) & (pts[:, 1] < bb.y1 + rad)).sum())
            if bb.x0 < abox.x0 or bb.x1 > abox.x1 or bb.y0 < abox.y0 or bb.y1 > abox.y1:
                cost += 100
            cost += sum(inside(sg, bb) for sg in segs)
            if np.hypot(dx, dy) > leader_min:
                sg = leader(i, bb)
                cost += sum(inside(sg, p) for p in placed)
            if best is None or cost < best[0]:
                best = (cost, dx, dy, bb)
            if cost == 0:
                break
        return best

    def ambiguous(i, bb):
        gx = np.maximum(np.maximum(bb.x0 - pts[:, 0], pts[:, 0] - bb.x1), 0)
        gy = np.maximum(np.maximum(bb.y0 - pts[:, 1], pts[:, 1] - bb.y1), 0)
        dist = np.hypot(gx, gy)
        other = np.hypot(*(pts - pts[i]).T) > 2         # markers not on top of this one
        return other.any() and dist[other].min() < 1.5 * dist[i] + 3 * p2px

    def circle(r):
        return [(r * np.cos(a), r * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
    offs = [(7, 5), (7, -11), (-7, 5), (-7, -11), (0, 9), (0, -15)] + [o for r in radii for o in circle(r)]
    ring = circle(leader_min + 4) + circle(leader_min + 9)
    fixed = fixed or {}
    for i in [j for j in lab_idx if j in fixed] + [j for j in lab_idx if j not in fixed]:
        col = INK if colors is None else colors[i]
        force = False
        if i in fixed:
            dx, dy = fixed[i]
        else:
            best = search(i, offs)
            if disambiguate and best[0] == 0 and np.hypot(best[1], best[2]) <= leader_min and ambiguous(i, best[3]):
                # give it a short leader, from a slightly larger offset if a free one exists
                alt = search(i, ring)
                best = alt if alt[0] == 0 else best
                force = True
            if drop_crowded and best[0] > 0:
                continue
            dx, dy = best[1], best[2]
        far = force or np.hypot(dx, dy) > leader_min
        t = ax.annotate(labels[i], (X[i], Y[i]), xytext=(dx, dy), ha=ha(dx), color=col,
                        arrowprops=line if far else None, **props)
        placed.append(t.get_window_extent(rend).expanded(1.04, 1.1))
        if far:
            segs.append(leader(i, placed[-1]))


def fold_ticks(lo, hi):
    wide = hi - lo > np.log2(1.8)
    cand = (0.8, 1.0, 1.2, 1.5, 1.8) if wide else (0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3)
    v = [c for c in cand if lo <= np.log2(c) <= hi]
    if len(v) > 5:
        v = [c for c in v if c not in (0.95, 1.05)]
    return v


def q_ticks(ax, top, step):
    yt = np.arange(0, top, step)
    ax.set_yticks(yt)
    ax.set_yticklabels(["1" if v == 0 else "10$^{-%d}$" % v for v in yt])


def volcano(ax, O, ms=7.4):
    """Points only. O has cls, type, log2fc, q."""
    X, Y, sig = O.log2fc.values, -np.log10(O.q.values), O.q.values < 0.05
    style_axes(ax)
    ax.axhline(-np.log10(0.05), color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.axvline(0, color=SPINE, lw=1.0, zorder=1)
    for key, col, mk, _ in TYPES:
        m = O.type.values == key
        s = ms if mk != "D" else ms - 1.0
        ax.plot(X[m & sig], Y[m & sig], ls="", marker=mk, ms=s, mfc=col, mec=SURF, mew=0.7, zorder=4)
        ax.plot(X[m & ~sig], Y[m & ~sig], ls="", marker=mk, ms=s - 0.4, mfc=SURF, mec=col, mew=1.1, zorder=3)
    px = 0.08 * np.ptp(X)
    ax.set_xlim(X.min() - px, X.max() + px)
    tx = fold_ticks(*ax.get_xlim())
    ax.set_xticks(np.log2(tx))
    ax.set_xticklabels(["%g" % v for v in tx])
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    return X, Y, sig


def name_classes(ax, fig, O, X, Y, nlab, obstacles, also=None, more_radii=(15, 23), qmax=0.05):
    """Name the nlab most significant classes (and every significant class of type `also`),
    then as many of the other classes with q < qmax as fit without a collision."""
    # the q = 0.05 line as an invisible strip: a label on the dashed line reads as struck through
    lo, hi = ax.get_ylim()
    strip = Rectangle((0, -np.log10(0.05) - 0.012 * (hi - lo)), 1, 0.024 * (hi - lo),
                      transform=ax.get_yaxis_transform(), alpha=0, lw=0)
    ax.add_patch(strip)
    obstacles = tuple(obstacles) + (strip,)
    sig = [i for i in np.argsort(O.q.values) if O.q.values[i] < qmax]
    first = sig[:nlab] + [i for i in sig[nlab:] if O.type.values[i] == also]
    kw = dict(disambiguate=True, colors=[LABEL_COLOR[t] for t in O.type], leader_min=14)
    labels = [arrow(c) for c in O.cls]
    place_labels(ax, fig, X, Y, first, labels, obstacles, radii=(15, 23, 33, 45, 58), **kw)
    rest = [i for i in sig if i not in first]
    if rest:
        place_labels(ax, fig, X, Y, rest, labels, obstacles + tuple(ax.texts), radii=more_radii,
                     drop_crowded=True, **kw)


def panel_a(ax, fig, O, n):
    X, Y, sig = volcano(ax, O, ms=8.0)
    top = Y.max() * 1.10
    band = 0.085 * top                                  # a band under y = 0 for the direction cues
    ax.set_ylim(-band, top)
    q_ticks(ax, top, 2)
    ax.set_xlabel("Fold change per tenfold increase in body mass", fontsize=FS_LAB, color=MUTED, labelpad=4)
    ax.set_ylabel("BH q value", fontsize=FS_LAB, color=MUTED, labelpad=3)
    note = dict(fontsize=FS_NOTE, color=MUTED)
    dx = 0.012 * np.ptp(ax.get_xlim())
    obs = [ax.text(1.0, -np.log10(0.05), "q = 0.05", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                   fontsize=FS_NOTE - 1, color=MUTED),
           ax.text(-dx, -0.55 * band, "$\\leftarrow$ rarer in larger species", ha="right", va="center", **note),
           ax.text(dx, -0.55 * band, "more common $\\rightarrow$", ha="left", va="center", **note),
           ax.text(0.02, 0.985, "%d species\n%d of %d classes at q < 0.05" % (n, sig.sum(), len(O)),
                   transform=ax.transAxes, ha="left", va="top", linespacing=1.25, **note),
           ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=8, mfc="#5a5955", mec=SURF, label="q < 0.05"),
                              Line2D([], [], ls="", marker="o", ms=7.6, mfc=SURF, mec="#5a5955", mew=1.1,
                                     label="not significant")],
                     loc="center right", bbox_to_anchor=(1.0, 0.56), frameon=False, fontsize=FS_NOTE,
                     labelcolor=MUTED, handletextpad=0.2, borderaxespad=0, labelspacing=0.4)]
    name_classes(ax, fig, O, X, Y, A_NLAB, obs, more_radii=(), qmax=A_LABEL_QMAX)
    return int(sig.sum())


def panel_b(ax, fig, C, s):
    x, y, e, ca = C.enrichment.values, 100 * C.mass_rel.values, 100 * C.mass_rel_se.values, list(C.cls)
    style_axes(ax)
    ax.axhline(0, color=SPINE, lw=1.0, zorder=0)
    xx = np.linspace(0, x.max() * 1.05, 20)
    ax.plot(xx, 100 * (s.wls_intercept + s.wls_slope * xx), color=LINE, lw=1.4, ls=(0, (4, 2)), zorder=1)
    ax.errorbar(x, y, yerr=e, fmt="none", ecolor="#9db9c9", elinewidth=1.2, capsize=0, zorder=4)
    ax.plot(x, y, ls="", marker="o", ms=8.0, mfc=TYPES[0][1], mec=SURF, mew=0.8, zorder=5)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.16 * (hi - lo))              # headroom for the statistic
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    st = ax.text(0.98, 0.975, "Pearson r = %s, p = %s" % (minus("%.2f" % s.pearson), pm(s.perm_p)),
                 transform=ax.transAxes, ha="right", va="top", fontsize=FS_NOTE, color=MUTED)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: minus("%g" % v) + "%"))
    ax.set_xlabel("%s enrichment over the\nhuman germline baseline" % s.signature, fontsize=FS_LAB, color=MUTED,
                  linespacing=1.15, labelpad=4)
    ax.set_ylabel("Change in share per tenfold\nincrease in body mass", fontsize=FS_LAB, color=MUTED,
                  linespacing=1.15, labelpad=3)
    assert set(LABEL_B) == {c for c, v in zip(ca, x) if v > B_ENRICH_MIN}, "B: LABEL_B is not the set of enriched classes"
    ax.set_xlim(right=max(ax.get_xlim()[1], 10.0))      # room for the label over the last point
    place_labels(ax, fig, x, y, [ca.index(c) for c in LABEL_B], [arrow(c) for c in ca], (st,),
                 fixed={ca.index(c): o for c, o in LABEL_B.items()}, leader_min=14)


def silhouette(stem, height_in, maxw_in):
    """data/phylopic/<stem>.png as an OffsetImage in SIL_COLOR, trimmed to the animal, or
    None. The zoom is in points per pixel (OffsetImage scales by dpi/72 itself)."""
    path = cfg.data("phylopic", stem + ".png")
    if not os.path.exists(path):
        return None
    alpha = plt.imread(path)[..., -1].astype(float)
    rows, cols = np.flatnonzero(alpha.max(axis=1) > 0.02), np.flatnonzero(alpha.max(axis=0) > 0.02)
    alpha = alpha[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    rgba = np.zeros(alpha.shape + (4,))
    rgba[..., :3], rgba[..., 3] = matplotlib.colors.to_rgb(SIL_COLOR), alpha
    h, w = alpha.shape
    return OffsetImage(rgba, zoom=72.0 * min(height_in / h, maxw_in / w), interpolation="bilinear")


def panel_cells(axs, fig, M):
    fits = [M[M.set == g].reset_index(drop=True) for g, _, _, _, _ in CELLS]
    ymax = max((-np.log10(O.q.values)).max() for O in fits)
    top = ymax * 1.45                                   # headroom band: silhouette, name, n
    nsig = {}
    for ax, O, (g, name, pic, nlab, also) in zip(axs, fits, CELLS):
        X, Y, sig = volcano(ax, O)
        nsig[g] = (int(O.n.iloc[0]), int(sig.sum()))
        ax.set_ylim(0, top)
        q_ticks(ax, ymax * 1.08, 1)
        obs = [ax.text(0.97, 0.975, name, transform=ax.transAxes, ha="right", va="top", fontsize=FS_LAB,
                       color=INK, fontweight="bold"),
               ax.text(0.97, 0.865, "%d species" % O.n.iloc[0], transform=ax.transAxes, ha="right", va="top",
                       fontsize=FS_NOTE, color=MUTED)]
        im = silhouette(pic, 0.40, 0.70)
        if im is not None:
            obs.append(ax.add_artist(AnnotationBbox(im, (0.04, 0.975), xycoords="axes fraction",
                                                    box_alignment=(0, 1), frameon=False, pad=0, zorder=5)))
            fig.canvas.draw()                           # the box has no extent until drawn
        name_classes(ax, fig, O, X, Y, nlab, obs, also=also)
    for ax in axs[1:]:
        ax.tick_params(labelleft=False)
    axs[0].set_ylabel("BH q value", fontsize=FS_LAB, color=MUTED, labelpad=3)
    axs[1].set_xlabel("Fold change per tenfold increase in age at maturity", fontsize=FS_LAB, color=MUTED, labelpad=4)
    return nsig


def panel_d(ax, fig, P, r):
    """P: cls, x (human parental-age effect, % per year), y and ye (mammal maturity effect, %)."""
    x, y, ye, cls = P.x.values, P.y.values, P.ye.values, list(P.cls)
    typ = np.array([class_type(c) for c in cls])
    style_axes(ax)
    ax.axhline(0, color=SPINE, lw=1.0, zorder=0)
    ax.axvline(0, color=SPINE, lw=1.0, zorder=0)
    Xd, w = np.column_stack([np.ones(len(x)), x]), 1 / ye ** 2
    beta = np.linalg.solve((Xd.T * w) @ Xd, (Xd.T * w) @ y)
    xx = np.linspace(x.min(), x.max(), 20)
    ax.plot(xx, beta[0] + beta[1] * xx, color=LINE, lw=1.4, ls=(0, (4, 2)), zorder=1)
    for key, col, mk, _ in TYPES:
        m = typ == key
        ax.errorbar(x[m], y[m], yerr=ye[m], fmt="none", ecolor=col, elinewidth=0.8, alpha=0.3, capsize=0, zorder=2)
        ax.plot(x[m], y[m], ls="", marker=mk, ms=6.6 if mk != "D" else 5.6, mfc=col, mec=SURF, mew=0.6, zorder=4)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.14 * (hi - lo))              # headroom for the statistic
    st = ax.text(0.03, 0.975, "r = %.2f, p = %s" % (r.r, pm(r.p)), transform=ax.transAxes, ha="left", va="top",
                 fontsize=FS_NOTE, color=MUTED, zorder=6, bbox=dict(boxstyle="square,pad=0.15", fc=SURF, ec="none"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: minus("%g" % v) + "%"))
    kw = dict(disambiguate=True, colors=[LABEL_COLOR[t] for t in typ], leader_min=10)
    labels = [arrow(c) for c in cls]
    place_labels(ax, fig, x, y, [cls.index(c) for c in LABEL_D], labels, (st,), radii=(14, 21, 30, 41, 54), **kw)
    # then as many more as fit, the classes furthest from the origin first (standardized axes)
    far = np.argsort(-np.hypot(x / x.std(), y / y.std()))
    rest = [i for i in far if cls[i] not in LABEL_D][:20]
    place_labels(ax, fig, x, y, rest, labels, (st,) + tuple(ax.texts), radii=(), drop_crowded=True, **kw)
    ax.set_xlabel("Human de novo share change\nper year of parental age (%)", fontsize=FS_LAB, color=MUTED,
                  linespacing=1.15, labelpad=4)
    ax.set_ylabel("Change in share per tenfold\nincrease in age at maturity", fontsize=FS_LAB, color=MUTED,
                  linespacing=1.15, labelpad=3)


# ---------------------------------------------------------------- tables
RES = "52 classes"
L = pd.read_csv(cfg.out("lh_trait_sets.csv"))
L = L[L.trait_set == "mass"].reset_index(drop=True)
OA = pd.DataFrame(dict(cls=L.cls, type=L.cls.map(class_type), log2fc=L.mass_l2fc, q=L.mass_q))
SB = pd.read_csv(cfg.out("cosmic_headline_mass.csv"))
sb = pd.read_csv(cfg.out("cosmic_headline_mass_summary.csv")).iloc[0]
M = pd.read_csv(cfg.out("maturity_by_class.csv"))
S = pd.read_csv(cfg.out("parental_age_signatures.csv"))
S = S[S.resolution == RES].set_index("cls")
V = pd.read_csv(cfg.out("maturity_vectors.csv"))
V = V[(V.resolution == RES) & (V.set == "Mammalia")].set_index("cls").reindex(S.index)
PD = pd.DataFrame(dict(cls=S.index, x=100 * S.human_both.values, y=100 * V.maturity_rel.values,
                       ye=100 * V.maturity_rel_se.values))
R = pd.read_csv(cfg.out("parental_age_vs_maturity.csv"))
rd = R[(R.resolution == RES) & (R.set == "Mammalia")].iloc[0]
assert len(OA) == 52 and len(PD) == 52 and int(sb.n_species) == int(L.n.iloc[0])

# ---------------------------------------------------------------- figure
y2 = XLAB2
y1 = y2 + R2_H + TITLE_H + GAP + XLAB1
H = y1 + R1_H + TITLE_H + TOP
fig = plt.figure(figsize=(FW, H), dpi=DPI, facecolor=SURF)


def axes(x, y, w, h):
    return fig.add_axes([x / FW, y / H, w / FW, h / H])


def title(letter, x_in, top_in):
    fig.text(x_in / FW, (top_in + 0.13) / H, "%s. %s" % (letter, TITLES[letter]), fontsize=FS_TITLE, color=INK,
             va="bottom", ha="left", linespacing=1.12, fontweight="bold")


ax_a, ax_b = axes(A_X, y1, A_W, R1_H), axes(B_X, y1, B_W, R1_H)
cells = [axes(A_X + i * (CELL_W + CELL_GAP), y2, CELL_W, R2_H) for i in range(3)]
ax_d = axes(D_X, y2, D_W, R2_H)

n_a = panel_a(ax_a, fig, OA, int(L.n.iloc[0]))
panel_b(ax_b, fig, SB, sb)
n_c = panel_cells(cells, fig, M)
panel_d(ax_d, fig, PD, rd)

title("A", A_X - YLAB, y1 + R1_H)
title("B", B_X - YLAB, y1 + R1_H)
title("C", A_X - YLAB, y2 + R2_H)
title("D", D_TITLE_X, y2 + R2_H)

names = {"CA": "C" + LR + "A", "CG": "C" + LR + "G", "TA": "T" + LR + "A", "Ts": "C" + LR + "T", "CpG": "CpG C" + LR + "T"}
sty = {k: (col, mk) for k, col, mk, _ in TYPES}
leg = fig.legend(handles=[Line2D([], [], ls="", marker=sty[k][1], ms=8, color=sty[k][0], label=names[k])
                          for k in KEY_ORDER],
                 title="Mutation type", loc="upper left", bbox_to_anchor=(KEY_X / FW, (y1 + R1_H - 0.05) / H),
                 frameon=False, fontsize=FS_NOTE, title_fontsize=FS_NOTE, labelcolor=MUTED, handletextpad=0.2,
                 borderaxespad=0, labelspacing=0.4)
leg.get_title().set_color(MUTED)
leg._legend_box.align = "left"

for ext in ("png", "pdf"):
    fig.savefig(cfg.out("Figure3." + ext), dpi=DPI, facecolor=SURF)
plt.close(fig)
print("A: %d species, %d of %d classes at q < 0.05; B: r %.2f, p %.2g; C (n, q < 0.05): %s; D: n %d, r %.3f, p %.4f"
      % (L.n.iloc[0], n_a, len(OA), sb.pearson, sb.perm_p, n_c, rd.n, rd.r, rd.p))
