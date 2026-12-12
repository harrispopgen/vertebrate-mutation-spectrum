"""Shared figure style: colors, markers, axis helpers."""
import os
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager                                      # noqa: E402
import matplotlib.pyplot as plt                                          # noqa: E402
import numpy as np                                                       # noqa: E402
from .classes import class_type                                          # noqa: E402

SURF, INK, INK2, AXIS, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#c3c2b7", "#e1e0d9"
TYPE_COLOR = {"CA": "#1a9fd9", "CG": "#262626", "Ts": "#e0302b", "CpG": "#7a1414", "TA": "#9a9a9a"}
TYPE_MARKER = {"CA": "o", "CG": "s", "Ts": "^", "CpG": "v", "TA": "D"}
ARROW = r"$\leftrightarrow$"   # mathtext: the text fonts lack the glyph
TYPE_NAME = {"CA": "C%sA" % ARROW, "CG": "C%sG" % ARROW, "Ts": "C%sT" % ARROW,
             "CpG": "CpG C%sT" % ARROW, "TA": "T%sA" % ARROW}
GROUP_COLOR = {"Mammalia": "#D55E00", "Aves": "#56B4E9", "Lepidosauria": "#009E73",
               "Testudines": "#E69F00", "Actinopteri": "#0072B2", "other": "#9ca3af"}
GROUP_ORDER = ["Mammalia", "Aves", "Lepidosauria", "Testudines", "Actinopteri", "other"]

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 9, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})

# The paper's figures are set in Helvetica Neue. matplotlib finds only the regular face of
# the system font collection, so bold and italic text (and math) fall back to another
# family unless the separate faces are registered. VMS_FONT_DIR names a folder of .ttf/.otf
# faces to register (HelveticaNeue-Bold.ttf, HelveticaNeue-Italic.ttf); without it the
# figures are drawn with whatever sans-serif matplotlib resolves, and nothing else changes.
_FONT_DIR = os.environ.get("VMS_FONT_DIR")
if _FONT_DIR:
    for _f in sorted(os.listdir(os.path.expanduser(_FONT_DIR))):
        if _f.lower().endswith((".ttf", ".otf")):
            font_manager.fontManager.addfont(os.path.join(os.path.expanduser(_FONT_DIR), _f))
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Helvetica Neue",
                         "mathtext.it": "Helvetica Neue:italic", "mathtext.bf": "Helvetica Neue:bold"})


def pretty(label):
    """'A[C>A]C' with a two-way arrow (classes are unpolarized)."""
    return label.replace(">", ARROW).replace("|long", " long")


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, length=3)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def title(ax, letter, text):
    ax.set_title(r"$\bf{%s.}$ %s" % (letter, text), loc="left", color=INK, fontsize=10, pad=6)


def group_of(class_group, order):
    """Display group of a species: its class, with turtles split out."""
    if order == "Testudines":
        return "Testudines"
    return class_group if class_group in GROUP_COLOR else "other"


def stars(q):
    return "***" if q < 1e-3 else "**" if q < 1e-2 else "*" if q < 0.05 else ""


def theta_ticks(ax, axis="x", ticks=(5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2)):
    """Label a log10(theta) axis in theta units."""
    lo, hi = (ax.get_xlim() if axis == "x" else ax.get_ylim())
    tv = [t for t in ticks if lo <= np.log10(t) <= hi]
    getattr(ax, "set_%sticks" % axis)(np.log10(tv))
    getattr(ax, "set_%sticklabels" % axis)(["%g" % t for t in tv])


def volcano(ax, T, label_q=1e-8, xcol="log2fc"):
    """Fold change in share over a tenfold increase in the predictor against BH q."""
    T = T.assign(type=[class_type(c.split("|")[0]) for c in T.cls])
    for ty, g in T.groupby("type"):
        ax.scatter(2 ** g[xcol], -np.log10(g.q), s=22, marker=TYPE_MARKER[ty], color=TYPE_COLOR[ty],
                   edgecolor="white", lw=0.4, zorder=3, label=TYPE_NAME[ty])
    for _, r in T[T.q < label_q].iterrows():
        ax.annotate(pretty(r.cls), (2 ** r[xcol], -np.log10(r.q)), xytext=(4, 3),
                    textcoords="offset points", fontsize=7, color=INK)
    ax.axvline(1, color=AXIS, lw=0.8, zorder=1)
    ax.axhline(-np.log10(0.05), color=INK2, lw=0.7, ls="--", zorder=1)
    ax.set_xscale("log")
    style(ax)


def order_rows(T, panel):
    """'All species' first, then orders grouped by class and sorted by size; with their colors."""
    grp = {o: group_of(g.class_group.mode().iloc[0], o) for o, g in panel.groupby("order")}
    n = T.groupby("group").n.first()
    orders = sorted([o for o in n.index if o != "All species"],
                    key=lambda o: (GROUP_ORDER.index(grp.get(o, "other")), -n[o]))
    color = {o: GROUP_COLOR[grp.get(o, "other")] for o in orders}
    color["All species"] = INK
    return ["All species"] + orders, color


def class_heatmap(fig, ax, T, rows, cols, row_color, gap_after=None, value="r", vmax=0.9, label=""):
    """Rows of T.group against classes: color = T[value], stars = BH q. T has group, cls, q."""
    R = T.pivot(index="group", columns="cls", values=value).loc[rows, cols]
    Q = T.pivot(index="group", columns="cls", values="q").loc[rows, cols]
    xs = np.arange(len(cols)) + (0.8 * (np.arange(len(cols)) >= gap_after) if gap_after else 0)
    ys = np.arange(len(rows)) + (np.arange(len(rows)) >= 1) * 0.4
    fs = 7 if len(cols) <= 40 else 5.5
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            v = R.loc[r, c]
            if not np.isfinite(v):
                continue
            ax.add_patch(plt.Rectangle((xs[j], ys[i]), 0.94, 0.94, color=plt.cm.PRGn((v / vmax + 1) / 2), lw=0))
            ax.text(xs[j] + 0.47, ys[i] + 0.62, stars(Q.loc[r, c]), ha="center", va="center", fontsize=fs - 1,
                    color="white" if abs(v) > 0.55 * vmax else INK)
        ax.text(-0.3, ys[i] + 0.47, r, ha="right", va="center", fontsize=8, color=row_color[r],
                fontweight="bold" if i == 0 else "normal")
    for j, c in enumerate(cols):
        base = c.split("|")[0]
        ax.add_patch(plt.Rectangle((xs[j], -0.45), 0.94, 0.3, color=TYPE_COLOR[class_type(base)], lw=0, clip_on=False))
        ax.text(xs[j] + 0.47, -0.6, pretty(c), rotation=90, ha="center", va="bottom", fontsize=fs,
                fontweight="bold" if c.endswith("|long") else "normal")
    ax.set_xlim(0, xs[-1] + 1)
    ax.set_ylim(ys[-1] + 1, -0.5)
    ax.axis("off")
    sm = plt.cm.ScalarMappable(norm=plt.Normalize(-vmax, vmax), cmap="PRGn")
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.03, pad=0.1, shrink=0.35)
    cb.set_label(label + ";  * q<0.05  ** <0.01  *** <0.001 (BH over classes per row)", fontsize=7.5)
    cb.outline.set_visible(False)
    return xs, ys


def scale_text(fig, factor):
    """Enlarge every piece of text in a finished figure (labels, ticks, legends, annotations)."""
    import matplotlib.text as mtext
    for t in fig.findobj(mtext.Text):
        t.set_fontsize(t.get_fontsize() * factor)


def spread_labels(fig, ax, pad=1.0, avoid_points=False):
    """Move point labels of an axes so that they do not overlap one another: each label takes
    the first of a ring of positions around its point that is clear of labels already placed
    (and, with avoid_points, of the plotted points)."""
    import matplotlib.text as mtext
    labels = [t for t in ax.texts if isinstance(t, mtext.Annotation) and t.get_text().strip()]
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    to_pt = 72.0 / fig.dpi
    placed = []
    frame = ax.get_window_extent(rend).extents * to_pt
    if avoid_points:
        for coll in ax.collections:
            for x, y in ax.transData.transform(coll.get_offsets()) * to_pt:
                placed.append((x - 2.5, y - 2.5, x + 2.5, y + 2.5))
    for t in sorted(labels, key=lambda t: -ax.transData.transform(t.xy)[1]):
        bb = t.get_window_extent(rend)
        w, h = bb.width * to_pt, bb.height * to_pt
        x0, y0 = ax.transData.transform(t.xy) * to_pt
        ring = []
        for r in (0, 1, 2, 3, 4, 5):
            d = r * (h + pad)
            ring += [(4, 3 + d, "left"), (-4, 3 + d, "right"), (4, -h - 1 - d, "left"), (-4, -h - 1 - d, "right")]
        for dx, dy, ha in ring:
            lo = x0 + dx if ha == "left" else x0 + dx - w
            box = (lo - pad, y0 + dy - pad, lo + w + pad, y0 + dy + h + pad)
            inside = box[0] >= frame[0] and box[1] >= frame[1] and box[2] <= frame[2] and box[3] <= frame[3]
            if inside and not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in placed):
                break
        t.set_position((dx, dy))
        t.set_ha(ha)
        placed.append(box)


def save(fig, stem):
    import config as cfg
    for ext in ("pdf", "png"):
        fig.savefig(cfg.out(stem + "." + ext), dpi=300, bbox_inches="tight")
    plt.close(fig)
