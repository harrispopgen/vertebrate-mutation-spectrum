"""Supplementary Figure 8. Joint dependence of boundary SNV amplitude on theta and mass.

Cells of the theta x adult body mass plane are colored by the mean slippage amplitude A
of the species in them (cells with fewer than MIN_CELL species are left empty; species
points are not drawn because they would repeat the cells). The orange level curves are the
PGLS surface A ~ theta + theta^2 + mass over the species with a body mass
(16_slippage_vs_theta.py, slippage_curvature.csv): they tilt away from vertical as far as
mass matters once theta is in the model. The surface is drawn from the table's
coefficients, which are for centered predictors, and is shifted to the mean amplitude, as
the all-species curve of Figure 4C is. The mass term is stated above the panel, not in an
axis label or on the axes, where the curve labels run. A curve is labeled in an empty cell,
away from the colored ones, where it has one; the 40x curve, which may have none, is then
labeled on a cell it crosses.
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import config as cfg
from mutspec import plotting as pl

NB, MIN_CELL = 10, 2          # cells per axis; species needed to color a cell
DPI = 300
SURF, INK, INK2 = pl.SURF, pl.INK, pl.INK2
EMPTY, LEVEL_COLOR = "#f3f2ee", "#e8590c"       # the curves must contrast with the blue scale
CMAP = LinearSegmentedColormap.from_list("amplitude", ["#eef0fb", "#b9c0ec", "#7d86d6", "#4a4fb3", "#25257a"])
FS_TITLE, FS_LAB, FS_LEVEL, FS_TICK, FS_NOTE, FS_SMALL = 16.1, 15.7, 15.4, 14.8, 14.5, 13.6


def log_ticks(ax, axis, values, fmt):
    """log10-scaled data on a linear axis: ticks at log10(values), labeled in natural units."""
    a = getattr(ax, axis + "axis")
    a.set_major_locator(FixedLocator(np.log10(values)))
    a.set_major_formatter(FuncFormatter(lambda v, _: fmt(10 ** v)))
    a.set_minor_locator(NullLocator())


def mass_label(g):
    return "%g t" % (g / 1e6) if g >= 1e6 else "%g kg" % (g / 1e3) if g >= 1e3 else "%g g" % g


def p_math(p):
    if p >= 0.001:
        return "%.3f" % p
    m, e = ("%.0e" % p).split("e")
    return r"$%s\times10^{%d}$" % (m, int(e))


# ---------------------------------------------------------------- data
S = pd.read_csv(cfg.out("slippage_species.csv")).set_index("species")
L = pd.read_csv(cfg.data("traits", "life_history.tsv"), sep="\t").set_index("species")
S["log10_mass"] = np.log10(L.adult_mass_g.reindex(S.index).values.astype(float))
d = S[np.isfinite(S.log10_mass)]
cx, cy, ca = d.log10_theta.values, d.log10_mass.values, d.A.values
Q = pd.read_csv(cfg.out("slippage_curvature.csv"))
Q = Q[Q.model == "A ~ theta + theta^2 + adult_mass_g"].set_index("term")
assert Q.n.iloc[0] == len(d), "slippage_curvature.csv was fitted on a different set of species"

xe = np.linspace(cx.min() - 1e-9, cx.max() + 1e-9, NB + 1)
ye = np.linspace(cy.min() - 1e-9, cy.max() + 1e-9, NB + 1)
ix = np.clip(np.digitize(cx, xe) - 1, 0, NB - 1)
iy = np.clip(np.digitize(cy, ye) - 1, 0, NB - 1)
M = np.full((NB, NB), np.nan)
for i in range(NB):
    for j in range(NB):
        m = (ix == i) & (iy == j)
        if m.sum() >= MIN_CELL:
            M[j, i] = ca[m].mean()
gx, gy = np.linspace(xe[0], xe[-1], 240), np.linspace(ye[0], ye[-1], 240)
GX, GY = np.meshgrid(gx - cx.mean(), gy - cy.mean())
surface = (ca.mean() + Q.coef["theta"] * GX + Q.coef["theta^2"] * (GX ** 2 - ((cx - cx.mean()) ** 2).mean())
           + Q.coef["adult_mass_g"] * GY)

# ---------------------------------------------------------------- figure
fig = plt.figure(figsize=(5.6, 4.9), dpi=DPI)
fig.patch.set_facecolor(SURF)
ax = fig.add_axes([0.20, 0.16, 0.58, 0.60])
ax.set_facecolor(EMPTY)
norm = Normalize(*np.percentile(ca, [2, 98]))
mesh = ax.pcolormesh(xe, ye, np.ma.masked_invalid(M), cmap=CMAP, norm=norm, shading="flat", edgecolors=SURF,
                     linewidth=1.2, zorder=1)
cs = ax.contour(gx, gy, surface, levels=np.round(np.arange(1.1, 2.01, 0.1), 1), colors=LEVEL_COLOR,
                linewidths=2.2, zorder=4)

# label positions: on each curve the point farthest from any colored cell, at least 6% of
# the panel from its edges
span_x, span_y = xe[-1] - xe[0], ye[-1] - ye[0]
filled = [(xe[i], xe[i + 1], ye[j], ye[j + 1]) for j in range(NB) for i in range(NB) if np.isfinite(M[j, i])]


def cell_of(vx, vy):
    return (min(max(int(np.searchsorted(ye, vy) - 1), 0), NB - 1),
            min(max(int(np.searchsorted(xe, vx) - 1), 0), NB - 1))


def clearance(vx, vy):
    """Distance to the nearest colored cell as a fraction of the panel (0 inside one)."""
    return min(np.hypot(max(x0 - vx, 0, vx - x1) / span_x, max(y0 - vy, 0, vy - y1) / span_y)
               for x0, x1, y0, y1 in filled)


manual = []
for level, segs in zip(cs.levels, cs.allsegs):
    best, far = None, 0.045                     # the whole label must clear the colored cells
    crossed = {}
    for sg in segs:
        for vx, vy in sg:
            if np.isfinite(M[cell_of(vx, vy)]):
                crossed.setdefault(cell_of(vx, vy), []).append((vx, vy))
                continue
            if not (xe[0] + 0.06 * span_x < vx < xe[-1] - 0.06 * span_x
                    and ye[0] + 0.06 * span_y < vy < ye[-1] - 0.06 * span_y):
                continue
            c = clearance(vx, vy)
            if c >= far and (best is None or c > far):
                best, far = (vx, vy), c
    if best is not None:
        manual.append(best)
    elif abs(level - np.log10(40)) < 0.02 and len(crossed) >= 2:
        # on the second-highest colored cell the curve crosses, at the middle of its path there
        v = crossed[sorted(crossed, key=lambda k: (-k[0], k[1]))[1]]
        manual.append(v[len(v) // 2])
ax.clabel(cs, manual=manual, fmt=lambda v: "%d×" % round(10 ** v), fontsize=FS_LEVEL, colors=LEVEL_COLOR,
          inline=True, inline_spacing=6)

for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color("#bdbab0")
ax.tick_params(colors=INK2, labelsize=FS_TICK, length=2)
ax.set_xlim(xe[0], xe[-1])
ax.set_ylim(ye[0], ye[-1])
log_ticks(ax, "x", [1e-3, 3e-3, 1e-2], lambda v: "%g" % float("%.1g" % v))
log_ticks(ax, "y", [10, 1e3, 1e5, 1e7], mass_label)
ax.set_xlabel(r"Heterozygosity ($\theta$)", color=INK2, fontsize=FS_LAB)
ax.set_ylabel("Adult body mass", color=INK2, fontsize=FS_LAB, linespacing=1.1)
effect = ("%+.1f%%" % (100 * (10 ** Q.coef["adult_mass_g"] - 1))).replace("-", "−")
ax.text(0.0, 1.015, "Amplitude %s per tenfold body mass\n(PGLS with $\\theta$ and $\\theta^2$, $p$ = %s, $n$ = %d)"
        % (effect, p_math(Q.p["adult_mass_g"]), len(d)), transform=ax.transAxes, ha="left", va="bottom",
        fontsize=FS_SMALL, color=INK2, linespacing=1.15)
cb = fig.colorbar(mesh, cax=fig.add_axes([0.81, 0.22, 0.03, 0.58]))
ticks = [v for v in (15, 20, 30, 50, 70) if norm.vmin <= np.log10(v) <= norm.vmax]
cb.set_ticks([np.log10(v) for v in ticks])
cb.set_ticklabels(["%d×" % v for v in ticks])
cb.ax.tick_params(labelsize=FS_TICK, colors=INK2, length=2)
cb.outline.set_visible(False)
cb.set_label("Slippage amplitude ($A$)", color=INK2, fontsize=FS_NOTE, labelpad=4)
ax.set_title("Attenuation of boundary hypermutability\nin larger-bodied species", loc="left", fontsize=FS_TITLE,
             color=INK, fontweight="bold", pad=40)
for ext in ("png", "pdf"):
    fig.savefig(cfg.out("FigureS8." + ext), dpi=DPI, facecolor=SURF)
plt.close(fig)
print("n %d; mass coefficient %.4f (%s per tenfold), p %.2g; theta^2 p %.2g; %d of %d level curves labeled"
      % (len(d), Q.coef["adult_mass_g"], effect, Q.p["adult_mass_g"], Q.p["theta^2"], len(manual), len(cs.levels)))
