"""Shared drawing for the two supplementary figures that show a slippage-curve parameter
against heterozygosity within orders (amplitude A: Supplementary Figure 9; midpoint h:
Supplementary Figure 6D).

Nothing is fitted here. Slopes, standard errors and p values are read from the tables
written by analysis/16_slippage_vs_theta.py, so a figure cannot disagree with the text.
A fitted line is drawn through the mean of the points it describes: the PGLS intercept
is a phylogenetically weighted mean, which can sit visibly off the cloud, and the claim
on show is the slope.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator
import config as cfg
from . import plotting  # noqa: F401  (sets the shared fonts)

INK, INK2, GRID, SURF = "#1a1a1a", "#5a5a5a", "#e6e4dd", "#ffffff"
FS_TICK, FS_LAB, FS_NOTE = 8.5, 9.5, 8.0          # sized for a 7.2 in page
DOTTED = dict(color=INK, lw=1.8, ls=(0, (0.1, 1.9)), dash_capstyle="round")
# the 14 orders with at least cfg.MIN_ORDER_N species, grouped by class for display only
FACETS = [("Mammals I", ["Chiroptera", "Rodentia"]),
          ("Mammals II", ["Primates", "Carnivora", "Artiodactyla"]),
          ("Birds", ["Passeriformes", "Anseriformes", "Charadriiformes"]),
          ("Ray-finned fish", ["Perciformes", "Cypriniformes", "Pleuronectiformes"]),
          ("Reptiles and amphibians", ["Squamata", "Testudines", "Anura"])]
FACET_COLOR = [("#0072B2", "o"), ("#D55E00", "s"), ("#009E73", "^")]     # Okabe-Ito, one marker each
CLASSES = [("Mammals", "#CC79A7", "o"), ("Birds", "#56B4E9", "^"), ("Ray-finned fish", "#0072B2", "o"),
           ("Squamates", "#009E73", "s"), ("Turtles", "#E69F00", "D"), ("Amphibians", "#882255", "v"),
           ("Cartilaginous fish", "#444444", "P"), ("Other", "#b5b3ab", "o")]
_CLASS_NAME = {"Mammalia": "Mammals", "Aves": "Birds", "Actinopteri": "Ray-finned fish", "Lepidosauria": "Squamates",
               "Amphibia": "Amphibians", "Chondrichthyes": "Cartilaginous fish"}


def load():
    """(species table, all-species tests, per-order tests, curvature tests) from step 16."""
    S = pd.read_csv(cfg.out("slippage_species.csv"))
    T = pd.read_csv(cfg.out("slippage_vs_theta.csv")).set_index("test")
    O = pd.read_csv(cfg.out("slippage_vs_theta_orders.csv")).set_index(["parameter", "order"])
    Q = pd.read_csv(cfg.out("slippage_curvature.csv")).set_index(["model", "term"])
    listed = [o for _, orders in FACETS for o in orders]
    fitted = sorted(set(O.index.get_level_values("order")))
    assert sorted(listed) == fitted, "FACETS must list exactly the orders fitted in step 16: %s" % fitted
    return S, T, O, Q


def display_class(S):
    c = S.class_group.map(_CLASS_NAME)
    c[S.order == "Testudines"] = "Turtles"
    return c.fillna("Other").values


def curve(x, y, b1, b2=0.0):
    """Function of log10 theta with slope b1 and curvature b2 about the mean of x, shifted
    to pass through the mean of the cloud (see the module docstring)."""
    xm = x.mean()
    raw = lambda v: b1 * (v - xm) + b2 * (v - xm) ** 2                      # noqa: E731
    off = y.mean() - np.mean(raw(x))
    return lambda v: raw(v) + off


def style(ax):
    ax.set_facecolor(SURF)
    ax.grid(color=GRID, lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbab0")
    ax.tick_params(colors=INK2, labelsize=FS_TICK, length=2)


def set_log_ticks(ax, axis, vals, fmt):
    """log10-scaled data on a linear axis: ticks at log10(vals), labeled in natural units."""
    a = getattr(ax, axis + "axis")
    a.set_major_locator(FixedLocator(np.log10(vals)))
    a.set_major_formatter(plt.FuncFormatter(lambda v, _: fmt(10 ** v)))
    a.set_minor_locator(NullLocator())


def theta_fmt(v):
    return "%g" % float("%.1g" % v)


def fold_fmt(v):
    return "%g×" % round(v)


def pmath(p):
    """p as a x 10^b in mathtext below 0.001, three decimals above."""
    if p >= 0.001:
        return "%.3f" % p
    m, e = ("%.0e" % p).split("e")
    return r"$%s\times10^{%d}$" % (m, int(e))


def stat_note(r, p):
    return "PGLS $\\rho$ = %s\n$p$ = %s" % (("%.2f" % r).replace("-", "−"), pmath(p))


def facets(axs5, S, par, O, all_curve, human_offset, title_weight="bold"):
    """One facet per group of orders: every species in gray, the all-species curve dotted
    (identical in every facet, so each order is read against the same background), and
    each order's points with its within-order PGLS line across the order's range of theta."""
    x, y = S.log10_theta.values, S[par].values
    xq = np.linspace(x.min(), x.max(), 200)
    for ax, (name, orders) in zip(axs5, FACETS):
        style(ax)
        ax.scatter(x, y, s=5, color="#d6d4cc", lw=0, zorder=1)
        ax.plot(xq, all_curve(xq), zorder=5, **DOTTED)
        hs = []
        for o, (col, mk) in zip(orders, FACET_COLOR):
            g = S[S.order == o]
            f = O.loc[(par, o)]
            assert int(f.n) == len(g), (o, f.n, len(g))
            xv, yv = g.log10_theta.values, g[par].values
            xs = np.linspace(xv.min(), xv.max(), 40)
            ax.plot(xs, yv.mean() + f.slope * (xs - xv.mean()), color=col, lw=1.7, zorder=3, solid_capstyle="round")
            ax.scatter(xv, yv, s=13, marker=mk, color=col, alpha=0.75, lw=0, zorder=4)
            hs.append(Line2D([], [], color=col, marker=mk, ms=3.8, lw=1.5,
                             label="%s (%d)  $p$ = %s" % (o, len(g), pmath(f.p) if f.p < 1e-3 else "%.2g" % f.p)))
        ax.legend(handles=hs, loc="upper left", fontsize=FS_NOTE - 0.4, frameon=False, handlelength=1.1,
                  borderaxespad=0.15, labelspacing=0.25, handletextpad=0.4, labelcolor=INK2)
        ax.set_title(name, loc="left", fontsize=FS_LAB, color=INK, fontweight=title_weight, pad=3)
        if "Primates" in orders:
            h = S[S.species == "Homo sapiens"]
            ax.scatter(h.log10_theta, h[par], s=26, facecolor="none", edgecolor=INK, lw=0.9, zorder=7)
            ax.annotate("human", (h.log10_theta.values[0], h[par].values[0]), xytext=human_offset,
                        textcoords="offset points", ha="center", va="bottom" if human_offset[1] > 0 else "top",
                        fontsize=FS_NOTE, color=INK, zorder=7,
                        arrowprops=dict(arrowstyle="-", color=INK, lw=0.6, shrinkA=0, shrinkB=3))
        set_log_ticks(ax, "x", [1e-3, 3e-3, 1e-2], theta_fmt)


def fit_keys(fig, axs5):
    """One key font size at which every facet's key fits inside its own facet (the keys carry
    p values, and the longest order name is wider than a facet at the note size)."""
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    legs = [ax.get_legend() for ax in axs5]
    need = max(lg.get_window_extent(ren).width / ax.get_window_extent(ren).width for lg, ax in zip(legs, axs5))
    fs_key = legs[0].get_texts()[0].get_fontsize() * min(1.0, 0.97 / need)
    for lg in legs:
        for t in lg.get_texts():
            t.set_fontsize(fs_key)


def facet_key_handles():
    return [Line2D([], [], color="#d6d4cc", marker="o", ms=3.5, lw=0, label="all other species"),
            Line2D([], [], label="all-species fit", **DOTTED),
            Line2D([], [], color="#555", lw=1.7, label="within-order fit")]
