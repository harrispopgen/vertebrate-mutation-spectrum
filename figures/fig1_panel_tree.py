"""Figure 1. The pipeline that builds the spectra (A) and genome-wide diversity across the
phylogeny of the panel (B), drawn at print size (7.2 in wide, a two-column page).

A  Seven bubbles, one per step from the two haplotypes of an assembly to a spectrum that
   can be compared between species. Each holds a cartoon of the data object, nothing
   measured. Box heights are computed from what the fullest box in a row holds, and the
   content is centered under the title. The last cartoon's bars use B's theta ramp (long
   bar = high theta = more heterozygous sites before subsampling).
B  Left: the dated chronogram of the panel (data/tree/dated.nwk), ladderized. Right: one
   row per order with at least MIN_ORDER species, showing the full range, interquartile
   box and median of its species' theta on a shared axis. Rows are in tree order; a
   silhouette and a dotted leader tie each row to its place in the tree.

Why it is drawn this way:
- Rows are orders, not species: 500+ species rows would be unreadable, and each species'
  value is already on the tree as the color of its terminal branch.
- Internal branch color is the median theta of the descendant tips, not an ancestral
  reconstruction. A median assumes no evolutionary model, whereas Brownian ancestral
  states would impose the smooth gradient the figure is meant to let the reader look for.
  A deep branch near the gray midpoint therefore means its clade spans the range.
- The color scale is symmetric about the panel median and reaches the more distant of
  the 2nd and 98th percentiles, so a few extreme species do not flatten the ramp. Its
  midpoint is a mid gray rather than near-white, so mid-theta branches (most of the
  backbone) stay visible on the page.
- Orders come from the metadata but are positioned from the tree, and the two can
  disagree. Every member species gets a tick in the strip beside the tree, so an order
  that is not one clade shows as scattered ticks; its leader starts at the median tick.
- Class brackets span the clade of the species carrying each class label (the newick has
  no named internal nodes). Their labels alternate between the two sides of the bars and
  are pushed apart along the bars, which keeps long names of small classes legible.
- Silhouettes (PhyloPic; credits in data/phylopic/ATTRIBUTION.tsv) are trimmed to the
  animal's bounding box and sized in points, so they are the same size in PNG and PDF.
  An order with no image gets none.
- Coordinates of everything outside the two axes are inches on an overlay spanning the
  figure, so a point size is directly comparable to a box height.

Reads results/panel.csv and data/tree/dated.nwk; writes results/Figure1.{png,pdf}.
"""
import _path  # noqa: F401
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyBboxPatch, Rectangle
import config as cfg
from mutspec import plotting as pl, io, phylo

FW, FH = 7.2, 9.3
DPI = 400
SURF, GRID = "#ffffff", "#ece9e1"
INK, INK2, AXIS = pl.INK, pl.INK2, pl.AXIS
GREEN, BLUE, RED = "#2f6b1c", "#1668a8", "#c02424"       # build the spectrum; correct; variable base
BLOCK = ["#cfe0ea", "#bed8c8", "#ecdcc0"]                # target-composition cartoon
CMAP = LinearSegmentedColormap.from_list(
    "theta", ["#2166ac", "#4393c3", "#92c5de", "#b4b2a9", "#f4a582", "#d6604d", "#b2182b"])
MIN_ORDER = 5             # species needed for an order to get a row
# class brackets, top to bottom of the legend order: panel.csv column and values that define each
CLASS_ROWS = [("Mammalia", "class", ["Mammalia"]), ("Aves", "class", ["Aves"]),
              ("Testudines", "order", ["Testudines"]), ("Lepidosauria", "class", ["Lepidosauria"]),
              ("Amphibia", "class", ["Amphibia"]), ("Actinopteri", "class", ["Actinopteri"]),
              ("Chondrichthyes", "class", ["Chondrichthyes"]),
              ("Cyclostomata", "class", ["Hyperoartia", "Myxini"])]

FP = 10.0                 # panel title
FT = 8.7                  # box title
FM = 7.9                  # monospace content
FN = 9.2                  # order names
FK = 8.2                  # ticks, legend, axis labels
FC = (9.2, 8.2)           # class labels: large / small classes
TL = 0.155                # title line pitch, inches
PAD = 0.08                # box padding top and bottom
PITCH = 0.602 / 72.0      # DejaVu Sans Mono advance per point of size, inches


# ------------------------------------------------------------------ drawing helpers
def arrow(ax, x0, y0, x1, y1, lw=2.0, scale=14):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=3,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=lw, shrinkA=0, shrinkB=0,
                                mutation_scale=scale, connectionstyle="arc3,rad=0"))


def ptitle(ov, x, y, letter, body):
    ov.text(x, y, r"$\bf{%s.}$ %s" % (letter, body), fontsize=FP, color=INK, ha="left", va="center")


def bubble(ov, x, ytop, w, h, color, title):
    """Rounded box hanging from ytop; returns (content top, content bottom)."""
    ov.add_patch(FancyBboxPatch((x, ytop - h), w, h, zorder=2, ec=color, fc="white", lw=1.1,
                                boxstyle="round,pad=0,rounding_size=0.07"))
    tl = title if isinstance(title, (list, tuple)) else [title]
    for i, t in enumerate(tl):
        ov.text(x + w / 2.0, ytop - PAD - TL * (i + 0.5), t, fontsize=FT, fontweight="bold",
                color=INK, ha="center", va="center", zorder=5)
    return ytop - PAD - TL * len(tl) - 0.03, ytop - h + PAD


def stack(top, bot, nrow, pitch):
    """y of nrow rows at `pitch`, centered between top and bot."""
    mid = 0.5 * (top + bot)
    return [mid + pitch * ((nrow - 1) / 2.0 - i) for i in range(nrow)]


def monorow(ax, xc, y, text, size=FM, hot=()):
    """A monospace row centered on xc, laid out character by character so single
    characters (`hot`) can be set in red."""
    p = PITCH * size
    x0 = xc - p * len(text) / 2.0 + p / 2.0
    for i, ch in enumerate(text):
        ax.text(x0 + i * p, y, ch, fontsize=size, family="monospace",
                color=RED if i in hot else INK, ha="center", va="center", zorder=5)


def trirow(ax, xc, y, a, b, size=FM):
    """One folded class as its two triplets, the variable base red and underlined. The
    arrow is double-headed because the alleles are unpolarized."""
    p = PITCH * size
    x0 = xc - 8 * p / 2.0 + p / 2.0
    for off, tri in ((0, a), (5, b)):
        for i, ch in enumerate(tri):
            ax.text(x0 + (off + i) * p, y, ch, fontsize=size, family="monospace",
                    color=RED if i == 1 else INK, ha="center", va="center", zorder=5)
    for idx in (1, 6):                            # matplotlib has no underline
        xx = x0 + idx * p
        ax.plot([xx - 0.36 * p, xx + 0.36 * p], [y - 0.0067 * size] * 2, color=RED, lw=1.0,
                solid_capstyle="butt", zorder=5)
    # 3.38, not 3.5: the glyph's box has more bearing on its left than its right
    ax.text(x0 + 3.38 * p, y, r"$\leftrightarrow$", fontsize=size + 1.5, color=INK,
            ha="center", va="center", zorder=5)


def equiv(ov, xc, y, a, b, hot=(2, 3, 4)):
    p = PITCH * FM
    gap = 0.13
    monorow(ov, xc - gap - p * len(a) / 2.0, y, a, hot=hot)
    ov.text(xc, y, r"$\equiv$", fontsize=FM + 2, color=INK, ha="center", va="center", zorder=5)
    monorow(ov, xc + gap + p * len(b) / 2.0, y, b, hot=hot)


def silhouette(order, color, height_in, maxw_in):
    """The order's PhyloPic PNG recolored to `color` as an OffsetImage, or None. The zoom is
    in points per pixel (OffsetImage applies dpi/72 itself)."""
    path = cfg.data("phylopic", "%s.png" % order)
    if not os.path.exists(path):
        return None
    from PIL import Image
    alpha = np.asarray(Image.open(path).convert("LA"), float)[..., 1] / 255.0
    # trim the transparent margin, which differs a lot between contributors
    rows = np.flatnonzero(alpha.max(axis=1) > 0.02)
    cols = np.flatnonzero(alpha.max(axis=0) > 0.02)
    if not len(rows) or not len(cols):
        return None
    alpha = alpha[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    rgba = np.zeros(alpha.shape + (4,))
    rgba[..., :3] = to_rgb(color)
    rgba[..., 3] = alpha
    h, w = alpha.shape
    z = min(72.0 * height_in / h, 72.0 * maxw_in / w)
    return OffsetImage(rgba, zoom=z, interpolation="bilinear")


# ------------------------------------------------------------------ panel A
def panel_a(ov, ytop):
    """The seven bubbles, hanging from ytop; returns the y of their lower edge."""
    L = 0.06
    G1, G2 = 0.27, 0.20
    w1 = (FW - 2 * L - 2 * G1) / 3.0
    w2 = (FW - 2 * L - 3 * G2) / 4.0
    x1 = [L + i * (w1 + G1) for i in range(3)]
    x2 = [L + i * (w2 + G2) for i in range(4)]
    RP = 0.162                                    # content row pitch
    BP = 0.165                                    # bar row pitch in the cartoons
    h1 = 2 * PAD + max(TL * 1 + 0.03 + 3 * RP, TL * 2 + 0.03 + 1 * RP)
    h2 = 2 * PAD + max(TL * 1 + 0.03 + 4 * RP, TL * 2 + 0.03 + 3 * BP)
    y1 = ytop
    y2 = y1 - h1 - 0.25

    t, b = bubble(ov, x1[0], y1, w1, h1, GREEN, "Haplotype alignment")
    for yy, s in zip(stack(t, b, 2, RP), ("hap 1  TTGACTCGTAC", "hap 2  TTGACACGTAC")):
        monorow(ov, x1[0] + w1 / 2.0, yy, s, hot=(12,))
    t, b = bubble(ov, x1[1], y1, w1, h1, GREEN, "Identify pairwise differences")
    for yy, s in zip(stack(t, b, 3, RP), ("scaffold_1  40219  T/A", "scaffold_1  40887  C/G",
                                          "scaffold_1  41530  G/A")):
        monorow(ov, x1[1] + w1 / 2.0, yy, s)
    t, b = bubble(ov, x1[2], y1, w1, h1, GREEN,
                  ["Get triplet sequence context and", "collapse reverse complements"])
    equiv(ov, x1[2] + w1 / 2.0, stack(t, b, 1, RP)[0], "A[G>T]C", "G[C>A]T")

    t, b = bubble(ov, x2[0], y2, w2, h2, GREEN, ["Fold ancestral/derived", "allele pairs"])
    equiv(ov, x2[0] + w2 / 2.0, stack(t, b, 1, RP)[0], "A[C>T]G", "A[T>C]G")
    t, b = bubble(ov, x2[1], y2, w2, h2, GREEN, "Folded 3-mer spectrum")
    cl, cr = x2[1] + w2 * 0.27, x2[1] + w2 * 0.73
    for yy, (lf, rt) in zip(stack(t, b, 4, RP), [(("ACA", "AAA"), ("ACG", "ATG")),
                                                 (("ACC", "AAC"), ("GCA", "GTA")),
                                                 (("ACG", "AAG"), ("TCG", "TTG")),
                                                 (("ACT", "AAT"), ("ACT", "AGT"))]):
        trirow(ov, cl, yy, *lf)
        trirow(ov, cr, yy, *rt)

    # rescale: per-genome target composition -> one shared composition
    t, b = bubble(ov, x2[2], y2, w2, h2, BLUE, ["Rescale to human", "target composition"])
    rows = stack(t, b, 2, BP)
    left, right = [[0.27, 0.15, 0.21], [0.13, 0.29, 0.18]], [[0.14, 0.14, 0.14], [0.14, 0.14, 0.14]]
    wl, wr, ga = max(sum(r) for r in left), max(sum(r) for r in right), 0.22
    x0 = x2[2] + (w2 - (wl + ga + wr)) / 2.0
    for side, xs0 in ((left, x0), (right, x0 + wl + ga)):
        for yy, segs in zip(rows, side):
            xx = xs0
            for wd, fc in zip(segs, BLOCK):
                ov.add_patch(Rectangle((xx, yy - 0.045), wd, 0.09, fc=fc, ec="white", lw=0.5, zorder=4))
                xx += wd
    arrow(ov, x0 + wl + 0.04, np.mean(rows), x0 + wl + ga - 0.04, np.mean(rows), lw=1.0, scale=7)

    # subsample: SNV counts differ with theta -> every species cut to the smallest
    t, b = bubble(ov, x2[3], y2, w2, h2, BLUE, ["Subsample every species", "to one het count"])
    rows = stack(t, b, 3, BP)
    wl, ws = [0.62, 0.40, 0.22], 0.22
    x0 = x2[3] + (w2 - (wl[0] + ga + ws)) / 2.0
    for yy, wd, fc in zip(rows, wl, [CMAP(0.93), CMAP(0.62), CMAP(0.10)]):     # high, mid, low theta
        ov.add_patch(Rectangle((x0, yy - 0.045), wd, 0.09, fc=fc, ec="none", zorder=4))
        ov.add_patch(Rectangle((x0 + wl[0] + ga, yy - 0.045), ws, 0.09, fc=fc, ec="none", zorder=4))
    arrow(ov, x0 + wl[0] + 0.04, rows[1], x0 + wl[0] + ga - 0.04, rows[1], lw=1.0, scale=7)

    for y, h, xs, w in ((y1, h1, x1, w1), (y2, h2, x2, w2)):
        for i in range(len(xs) - 1):
            arrow(ov, xs[i] + w + 0.025, y - h / 2, xs[i + 1] - 0.025, y - h / 2, lw=1.3, scale=9)
    # wrap to the second row: down from the third box, across, down into the fourth
    xm, ym = x1[2] + w1 / 2.0, y1 - h1 - 0.125
    xe = x2[0] + w2 / 2.0
    ov.plot([xm, xm], [y1 - h1, ym], color=INK, lw=1.3, solid_capstyle="butt", zorder=3)
    ov.plot([xe, xm], [ym, ym], color=INK, lw=1.3, solid_capstyle="butt", zorder=3)
    arrow(ov, xe, ym, xe, y2 + 0.01, lw=1.3, scale=9)
    return y2 - h2


# ------------------------------------------------------------------ panel B
def panel_b(fig, ov, ytop, ybot):
    """Chronogram and order rows between ytop and ybot (inches); returns the species count."""
    P = io.panel()
    val_sp = P.set_index("species").log10_theta
    tree = phylo.load_tree("dated")
    tree.ladderize(reverse=True)                  # largest clades first: tetrapods at the top
    while True:                                   # drop tips outside the panel, and the empty nodes that leaves
        drop = [t for t in tree.get_terminals() if t.name not in val_sp.index]
        if not drop:
            break
        for t in drop:
            tree.prune(t)
    tips = tree.get_terminals()
    n = len(tips)
    assert n == len(P), (n, len(P))
    val = {t: float(val_sp[t.name]) for t in tips}
    dep = tree.depths()
    now = max(dep[t] for t in tips)
    age = {c: now - d for c, d in dep.items()}
    T0 = age[tree.root]
    y = {t: float(i) for i, t in enumerate(tips)}
    med = dict(val)
    for cl in tree.find_clades(order="postorder"):
        if not cl.is_terminal():
            y[cl] = float(np.mean([y[c] for c in cl.clades]))
            med[cl] = float(np.median([val[t] for t in cl.get_terminals()]))
    idx = {t.name: i for i, t in enumerate(tips)}
    v = np.array([val[t] for t in tips])
    c0 = float(np.median(v))
    hw = max(c0 - np.percentile(v, 2), np.percentile(v, 98) - c0)
    norm = Normalize(c0 - hw, c0 + hw)

    TX0, TX1 = 0.36, 2.42                         # tree
    STRIP = (2.46, 2.53)                          # member ticks
    PICX = (2.62, 3.20)                           # silhouettes
    NAMEX = 4.36                                  # right edge of the order names
    PX0, PX1 = 4.46, FW - 0.08                    # range rows
    H = ytop - ybot

    def frac(x0, y0, w, h):
        return [x0 / FW, y0 / FH, w / FW, h / FH]

    axt = fig.add_axes(frac(TX0, ybot, TX1 - TX0, H), zorder=2)
    axt.set_facecolor("none")
    axt.set_ylim(n + 3, -4)                       # tip 0 at the top, as the rows are ordered
    axt.set_xlim(T0 * 1.02, -T0 * 0.015)
    for s in ("top", "right", "left"):
        axt.spines[s].set_visible(False)
    axt.spines["bottom"].set_color(AXIS)
    axt.spines["bottom"].set_linewidth(0.7)
    axt.set_yticks([])
    axt.set_xticks([600, 400, 200, 0])
    axt.tick_params(colors=INK2, labelsize=FK, length=2.5, pad=2)
    axt.set_xlabel("Age (Ma)", fontsize=FK, color=INK2, labelpad=2)
    for t_ma in (500, 400, 300, 200, 100):
        axt.axvline(t_ma, color=GRID, lw=0.5, zorder=0)
    segs, cols = [], []
    for p in tree.get_nonterminals():
        ys = [y[c] for c in p.clades]
        if len(ys) > 1:
            segs.append([(age[p], min(ys)), (age[p], max(ys))])
            cols.append(CMAP(norm(med[p])))
        for c in p.clades:
            segs.append([(age[p], y[c]), (age[c], y[c])])
            cols.append(CMAP(norm(med[c])))
    # a pale casing under the colored lines keeps neighboring branches apart
    axt.add_collection(LineCollection(segs, colors="#d9d7cf", linewidths=1.0, capstyle="round", zorder=1))
    axt.add_collection(LineCollection(segs, colors=cols, linewidths=0.5, capstyle="round", zorder=2))

    def ty(k):                                    # tip index -> inches
        return ybot + H * (n + 3.0 - k) / (n + 7.0)

    # class brackets left of the tree. Labels sit alternately left of the bars and in the
    # empty channel between the bars and the root stem; within a side they are pushed
    # apart in y (1-D relaxation, clamped to the tree's height).
    xb = TX0 - 0.03
    lab = []
    for nm, col, vals in CLASS_ROWS:
        members = [s for s in P.species[P[col].isin(vals)]]
        if not members:
            continue
        node = tree.common_ancestor(members) if len(members) > 1 else next(tree.find_clades(members[0]))
        ii = sorted(idx[t.name] for t in node.get_terminals())
        # species with no class label inside the clade are fine; a mislabeled one would
        # stretch the bracket over a much larger clade
        assert len(ii) <= len(members) + 40, (nm, len(members), len(ii))
        k = len(lab)
        ov.plot([xb, xb], [ty(ii[0]), ty(ii[-1])], lw=1.8, solid_capstyle="butt",
                color=("#b6b4aa" if k % 2 == 0 else "#8d8b82"), zorder=3)
        fs = FC[0] if len(ii) >= 25 else FC[1]
        half = 0.5 * len(nm) * fs * 0.56 / 72.0 + 0.02            # inches, with a gap
        lab.append(dict(nm=nm, fs=fs, half=half, side=1 if k % 2 == 0 else -1,
                        y=0.5 * (ty(ii[0]) + ty(ii[-1])), b0=ty(ii[-1]), b1=ty(ii[0])))
    for side in (1, -1):
        col_ = sorted([d for d in lab if d["side"] == side], key=lambda d: -d["y"])
        for _ in range(400):
            for d in col_:
                d["y"] = float(np.clip(d["y"], ybot + d["half"], ytop - d["half"]))
            moved = False
            for a, b in zip(col_[:-1], col_[1:]):                  # a above b
                need = a["half"] + b["half"] - (a["y"] - b["y"])
                if need > 1e-4:
                    a["y"] += need / 2.0
                    b["y"] -= need / 2.0
                    moved = True
            if not moved:
                break
        for d in col_:
            xt = xb + side * 0.075
            ov.text(xt, d["y"], d["nm"], rotation=90, ha="center", va="center", fontsize=d["fs"],
                    color=INK2, zorder=3)
            # a label pushed clear of its own bar gets a short leader to it
            lo, hi = d["y"] - d["half"] + 0.02, d["y"] + d["half"] - 0.02
            if d["b1"] < lo or d["b0"] > hi:
                yb_ = 0.5 * (d["b0"] + d["b1"])
                ov.plot([xt, xt, xb + side * 0.012], [lo if yb_ < lo else hi, yb_, yb_], color=INK2,
                        lw=0.6, solid_capstyle="butt", zorder=3)

    rows = []
    for nm, g in P.groupby("order"):
        if len(g) < MIN_ORDER:
            continue
        vv = g.log10_theta.values
        ii = sorted(idx[s] for s in g.species)
        rows.append(dict(order=nm, ii=ii, tip_med=float(np.median(ii)), lo=vv.min(), hi=vv.max(),
                         q1=np.percentile(vv, 25), med=np.median(vv), q3=np.percentile(vv, 75)))
    rows.sort(key=lambda r: r["tip_med"])
    nr = len(rows)

    axp = fig.add_axes(frac(PX0, ybot, PX1 - PX0, H), zorder=2)
    axp.set_facecolor("none")
    axp.set_ylim(nr - 0.5, -0.5)
    lo_x, hi_x = v.min() - 0.05, v.max() + 0.05
    axp.set_xlim(lo_x, hi_x)
    for s in ("top", "right", "left"):
        axp.spines[s].set_visible(False)
    axp.spines["bottom"].set_color(AXIS)
    axp.spines["bottom"].set_linewidth(0.7)
    axp.set_yticks([])
    tv = [t for t in (3e-4, 1e-3, 3e-3, 1e-2) if lo_x <= np.log10(t) <= hi_x]
    axp.set_xticks(np.log10(tv))
    axp.set_xticklabels([("$%g{\\times}10^{%d}$" % (t / 10 ** np.floor(np.log10(t)), np.floor(np.log10(t))))
                         .replace("$1{\\times}", "$") for t in tv])
    axp.tick_params(colors=INK2, labelsize=FK, length=2.5, pad=2)
    axp.set_xlabel(r"Genome-wide heterozygosity $\theta$", fontsize=FK, color=INK2, labelpad=2)
    for t in tv:
        axp.axvline(np.log10(t), color=GRID, lw=0.5, zorder=0)
    axp.axvline(c0, color="#9c9b95", lw=0.7, ls=(0, (3, 2.4)), zorder=1)
    axp.text(c0, -0.62, "panel median", fontsize=FK, color=INK2, ha="center", va="bottom", zorder=6,
             clip_on=False)
    BOXH = 0.56
    for i, r in enumerate(rows):
        if i % 2 == 0:
            axp.axhspan(i - 0.5, i + 0.5, color="#f4f3ee", zorder=0, lw=0)
        axp.plot([r["lo"], r["hi"]], [i, i], color="#8e8d87", lw=0.7, zorder=3)
        for xx in (r["lo"], r["hi"]):
            axp.plot([xx, xx], [i - 0.18, i + 0.18], color="#8e8d87", lw=0.7, zorder=3)
        axp.add_patch(Rectangle((r["q1"], i - BOXH / 2), r["q3"] - r["q1"], BOXH, fc=CMAP(norm(r["med"])),
                                ec="#7d7c76", lw=0.5, zorder=4))
        axp.plot([r["med"]], [i], "o", ms=3.2, mfc="white", mec="#45443f", mew=0.7, zorder=5)

    def ry(i):                                    # row index -> inches
        return ybot + H * (nr - 0.5 - i) / float(nr)

    sil_h = 0.85 * H / float(nr)
    for i, r in enumerate(rows):
        c = CMAP(norm(r["med"]))
        dark = tuple(0.52 * np.array(to_rgb(c)))  # the row's color, darkened to read as a solid shape
        for k in r["ii"]:
            ov.plot(STRIP, [ty(k)] * 2, color=c, lw=0.45, solid_capstyle="butt", zorder=3)
        ov.plot([STRIP[1] + 0.02, PICX[0] - 0.02], [ty(r["tip_med"]), ry(i)], color="#b9b7b1", lw=0.5,
                ls=(0, (1.4, 1.6)), zorder=2)
        img = silhouette(r["order"], dark, sil_h, PICX[1] - PICX[0])
        if img is not None:
            ov.add_artist(AnnotationBbox(img, (0.5 * (PICX[0] + PICX[1]), ry(i)), xycoords="data",
                                         frameon=False, pad=0.0, zorder=4, box_alignment=(0.5, 0.5)))
        ov.text(NAMEX, ry(i), r["order"], fontsize=FN, color=INK, ha="right", va="center", zorder=4)

    # legend row: color bar under the tree, range key under the range rows
    yl = ybot - 0.56
    cax = fig.add_axes(frac(0.75, yl - 0.035, 1.35, 0.07))
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=CMAP), cax=cax, orientation="horizontal")
    cb.outline.set_edgecolor(AXIS)
    cb.outline.set_linewidth(0.5)
    tk = [c0 - hw, c0, c0 + hw]
    cb.set_ticks(tk)
    cb.set_ticklabels([("%.0e" % 10 ** t).replace("e-0", "e-") for t in tk])
    cax.tick_params(colors=INK2, labelsize=FK, length=2, pad=1.5)
    ov.text(0.70, yl, "smaller $N_e$", fontsize=FK, color=INK2, ha="right", va="center")
    ov.text(2.15, yl, "larger $N_e$", fontsize=FK, color=INK2, ha="left", va="center")
    ov.text(1.425, yl + 0.09, r"branch color: $\theta$", fontsize=FK, color=INK2, ha="center", va="bottom")
    fig.legend(handles=[
        Line2D([], [], color="#8e8d87", lw=0.9, label="full range"),
        Rectangle((0, 0), 1, 1, fc="#d1e5f0", ec="#7d7c76", lw=0.5, label="interquartile range"),
        Line2D([], [], marker="o", ls="none", ms=3.6, mfc="white", mec="#45443f", mew=0.7,
               label="median species")],
        frameon=False, fontsize=FK, labelcolor=INK2, ncol=3, loc="center right", handlelength=1.3,
        handletextpad=0.35, columnspacing=0.9, borderaxespad=0, bbox_to_anchor=((FW - 0.06) / FW, yl / FH))
    return n


fig = plt.figure(figsize=(FW, FH), dpi=DPI)
fig.patch.set_facecolor(SURF)
ov = fig.add_axes([0, 0, 1, 1], zorder=0)         # overlay in inches
ov.set_xlim(0, FW)
ov.set_ylim(0, FH)
ov.axis("off")
ov.patch.set_alpha(0)
ptitle(ov, 0.06, FH - 0.12, "A", "Building comparable 3-mer spectra from diploid assemblies")
yb = panel_a(ov, FH - 0.27) - 0.26
n_species = panel_b(fig, ov, yb - 0.32, 0.84)
ptitle(ov, 0.06, yb, "B", "Genome-wide diversity across the %d-species panel, by order" % n_species)
# saved at the page size itself (no tight bounding box): the layout is in inches of this page
for ext in ("png", "pdf"):
    fig.savefig(cfg.out("Figure1." + ext), dpi=DPI, facecolor=SURF)
plt.close(fig)
