"""Figure 5. Somatic spectra share germline features, cell-division rate and repair state.

A  Colon-crypt somatic spectrum against germline spectra, one row per species: the
   soma's mean Aitchison distance to all 15 partner germlines minus its distance to its
   own partner (positive = closer to its own germline than average). The centering is
   the mean of the 15 distances, which is the comparison the partner-permutation test
   makes; distance to an average germline spectrum would be smaller than the mean
   distance for nearly every soma and would hide the effect. Filled = the germline
   partner is the same species, open = a related proxy. Tables from
   13_soma_germline_match.py.
B  Long boundary SNVs (k >= 8) as a share of all SNVs against stem-cell divisions per
   year, eleven human tissue samples. Shares, not rates, because a share is what a
   division clock predicts: it rises if boundary SNVs depend on division and the rest
   of the burden does not. Neurons (0 divisions) sit left of an axis break on the log
   scale. The four colorectal samples share one division rate and are spread sideways
   for display only; every statistic uses the true value.
C  CpG C>T share against the same axis, in the CpG color of the other figures.
   B and C each give the Spearman correlation and the partial correlation holding the
   other share fixed, which is what separates the two clocks. Bars are exact binomial
   95% intervals. Tables from 14_tissue_division_clock.py.
D  Long boundary SNV share of colorectal tumors by repair class (15_crc_msi.py), box
   plots over one point per tumor; ringed points were called MSI-high clinically. The
   excluded uniform-burden group is shown in Supplementary Figure 8, not here. A share,
   so POLE-like tumors are low because their own signature inflates the denominator.

Every number on the figure is read from the result tables. Tissue labels are placed by
hand (offsets in points): the error bars and the stacked colon points defeat automatic
placement. The layout is set in inches and saved without a tight bounding box so that
type sizes match the other main figures when placed at the same width.
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import config as cfg
from mutspec import plotting as pl

FS_TITLE, FS_LAB, FS_TICK, FS_NOTE, FS_CLS = 13.7, 13.0, 11.5, 11.0, 9.6
COLOR_A = COLOR_B = "#40403c"
COLOR_C = pl.TYPE_COLOR["CpG"]
TITLES = {"A": "Colon somatic spectra\nresemble the germline\nspectrum of their own species",
          "B": "Boundary SNVs are more\ncommon in tissues whose\nstem cells divide faster",
          "C": "CpG transitions track\ndivision rate less closely",
          "D": "Microsatellite-unstable\ncolorectal tumors carry\nmore boundary SNVs"}
SOMA_NAME = {"naked_mole_rat": "naked mole-rat", "ring_tailed_lemur": "ring-tailed lemur",
             "harbor_porpoise": "harbor porpoise"}
TISSUE = {"colon": "colon", "colon_lower": "colon (lower)", "coloniccryptM": "crypt M", "coloniccryptS": "crypt S",
          "small_bowel": "small bowel", "oesophagus": "esophagus", "grans": "granulocytes", "skin": "skin",
          "pancreas": "pancreas", "neuronsFC": "neurons", "neuronsFC-AD": "neurons (AD)"}
# tissue-label offsets in points: (dx, dy, ha[, replacement text])
OFFSET_B = {"colon": (0, -17, "center"), "colon_lower": (2, 30, "center", "colon\n(lower)"),
            "coloniccryptM": (9, -4, "left"), "coloniccryptS": (-10, -4, "right"),
            "small_bowel": (9, -4, "left"), "oesophagus": (9, -4, "left"), "grans": (9, 2, "left"),
            "skin": (-9, -4, "right"), "pancreas": (9, 5, "left"), "neuronsFC": (10, -17, "left"),
            "neuronsFC-AD": (10, -4, "left")}
OFFSET_C = {"colon": (9, -4, "left"), "colon_lower": (-9, -4, "right"), "coloniccryptM": (-9, -4, "right"),
            "coloniccryptS": (9, -4, "left"), "small_bowel": (-9, -4, "right"), "oesophagus": (9, -4, "left"),
            "grans": (9, -4, "left"), "skin": (-9, 3, "right"), "pancreas": (9, -4, "left"),
            "neuronsFC": (10, 1, "left"), "neuronsFC-AD": (10, -10, "left")}
FLOOR, BREAK = 0.34, 0.60          # x position of 0 divisions per year, and of the axis break
SPREAD = {"coloniccryptS": 0.62, "colon": 0.85, "coloniccryptM": 1.17, "colon_lower": 1.60}   # display only
CRC_ORDER = ["MSS", "MSI-int", "MSI-high", "POLE-like"]
CRC_NAME = {"MSS": "MSS", "MSI-int": "MSI inter-\nmediate", "MSI-high": "MSI-\nhigh", "POLE-like": "POLE-\nlike"}
CRC_COLOR = {"MSS": "#8a897f", "MSI-int": "#F2B701", "MSI-high": "#CC3311", "POLE-like": "#332288"}

# layout in inches: figure width, axes height, bottom margin, title band; axes (x0, width)
FW, ROW_H, BOT, TITLE_H = 13.0, 3.9, 1.05, 1.25
AXES = {"A": (1.55, 2.2), "B": (4.6, 2.05), "C": (7.5, 2.05), "D": (10.4, 2.45)}
TITLE_X = {"A": 0.12, "B": 3.95, "C": 6.85, "D": 9.75}


def pfmt(p):
    if p >= 0.001:
        return "%.2g" % p
    e = int(np.floor(np.log10(p)))
    return r"%.0f$\times$10$^{%d}$" % (p / 10 ** e, e)


def style(ax, grid="both"):
    pl.style(ax, grid=None)
    ax.set_facecolor(pl.SURF)
    ax.grid(axis=grid, color=pl.GRID, lw=0.7, zorder=0)
    ax.tick_params(colors=pl.INK2, labelsize=FS_TICK, length=3, width=0.7)


def note(ax, y, text, linespacing=1.2):
    ax.text(0.03, y, text, transform=ax.transAxes, ha="left", va="top", fontsize=FS_NOTE, color=pl.INK2,
            linespacing=linespacing)


def panel_a(ax):
    D = pd.read_csv(cfg.out("soma_germline_distances.csv"), index_col=0)
    M = pd.read_csv(cfg.out("soma_germline_match.csv")).set_index("subset").loc["all pairs"]
    P = pd.read_csv(cfg.data("somatic", "cagan_partners.tsv"), sep="\t").set_index("soma")
    own = pd.Series(np.diag(D.loc[D.columns, D.columns].values), index=D.columns)
    gain = (D.mean(axis=1) - own).sort_values()
    assert len(gain) == M.n and (gain > 0).sum() == M.closer_than_average, "distance and match tables disagree"
    ax.axvline(0, color=pl.INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
    for i, (s, v) in enumerate(gain.items()):
        ax.plot([0, v], [i, i], color=COLOR_A, lw=0.9, alpha=0.35, zorder=2)
        ax.plot(v, i, "o", ms=7.5, mfc=COLOR_A if P.shared_rank[s] == "species" else pl.SURF, mec=COLOR_A, mew=1.3,
                zorder=4)
    ax.set_yticks(range(len(gain)))
    ax.set_yticklabels([SOMA_NAME.get(s, s.replace("_", " ")) for s in gain.index])
    ax.set_ylim(-0.7, len(gain) + 0.9)                       # headroom for the notes
    lo, hi = gain.min(), gain.max()
    ax.set_xlim(lo - 0.20 * (hi - lo), hi + 0.10 * (hi - lo))
    ax.set_xlabel("Mean distance to all germline\nspectra minus distance to own", fontsize=FS_LAB, color=pl.INK2,
                  labelpad=4, linespacing=1.15)
    style(ax, grid="x")
    ax.tick_params(axis="y", length=0, labelsize=FS_NOTE)
    note(ax, 0.985, "closer to own\ngermline $\\rightarrow$", linespacing=1.15)
    note(ax, 0.82, "%d of %d\nspecies;\npermutation\n$p$ = %s" % (M.closer_than_average, M.n, pfmt(M.p)))
    leg = ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=7.5, mfc=COLOR_A, mec=COLOR_A, label="same species"),
                             Line2D([], [], ls="", marker="o", ms=7.5, mfc=pl.SURF, mec=COLOR_A, mew=1.3,
                                    label="proxy species")],
                    title="Germline partner", loc="upper left", bbox_to_anchor=(0.01, 0.45), frameon=False,
                    fontsize=FS_NOTE, title_fontsize=FS_NOTE, labelcolor=pl.INK2, handletextpad=0.1,
                    borderaxespad=0, labelspacing=0.3)
    leg.get_title().set_color(pl.INK2)
    leg._legend_box.align = "left"
    print("A: %d of %d closer to own partner, permutation p %.4g" % (M.closer_than_average, M.n, M.p))


def panel_clock(ax, T, stat, col, color, given, ylabel, offset, key=False):
    for r in T.itertuples():
        ax.plot([r.x, r.x], [100 * getattr(r, col + "_lo"), 100 * getattr(r, col + "_hi")], color=color, lw=1.4,
                alpha=0.32, solid_capstyle="butt", zorder=2)
    for marker, dataset, face in (("o", "Moore", color), ("s", "Abascal", pl.SURF)):
        s = T[T.dataset == dataset]
        ax.plot(s.x, 100 * s[col + "_share"], ls="", marker=marker, ms=8, mfc=face, mec=color, mew=1.5, zorder=4)
    ax.set_xscale("log")
    ax.set_xlim(0.24, 420)                                   # room on the right for the colon labels
    ax.set_xticks([FLOOR, 1, 3, 10, 30, 100])
    ax.set_xticklabels(["0", "1", "3", "10", "30", "100"])
    ax.xaxis.set_minor_locator(NullLocator())
    for o in (0.90, 1.11):                                   # axis break between 0 and the log scale
        ax.plot([BREAK * o * 0.93, BREAK * o * 1.07], [-0.016, 0.016], transform=ax.get_xaxis_transform(),
                color=pl.AXIS, lw=1.2, clip_on=False, zorder=7)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, lo + (hi - lo) * 1.42)                   # headroom for the statistics
    ax.set_xlabel("Stem-cell divisions per year", fontsize=FS_LAB, color=pl.INK2, labelpad=4)
    ax.set_ylabel(ylabel, fontsize=FS_LAB, color=pl.INK2, labelpad=3)
    style(ax)
    note(ax, 0.985, "Spearman $\\rho$ = %+.2f\n$p$ = %s\n$\\rho$ = %+.2f controlling\nfor %s"
         % (stat.rho, pfmt(stat.p), stat.partial_rho_given_other, given))
    if key:
        ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=8, mfc=pl.INK2, mec=pl.INK2, label="Moore et al."),
                           Line2D([], [], ls="", marker="s", ms=8, mfc=pl.SURF, mec=pl.INK2, mew=1.5,
                                  label="Abascal et al.")],
                  loc="upper left", bbox_to_anchor=(0.02, 0.70), frameon=False, fontsize=FS_NOTE,
                  labelcolor=pl.INK2, handletextpad=0.1, borderaxespad=0, labelspacing=0.3)
    for r in T.itertuples():
        o = offset[r.sample]
        ax.annotate(o[3] if len(o) > 3 else TISSUE[r.sample], (r.x, 100 * getattr(r, col + "_share")),
                    textcoords="offset points", xytext=o[:2], fontsize=FS_CLS + 0.4, color=pl.INK, ha=o[2], zorder=5,
                    linespacing=1.0)


def panel_d(ax):
    T = pd.read_csv(cfg.out("crc_classes.csv"))
    By = pd.read_csv(cfg.out("crc_long_boundary_by_class.csv")).set_index("cls")
    assert list(By.index) == CRC_ORDER and all((T.cls == c).sum() == By.n[c] for c in CRC_ORDER)
    groups = [100 * T.long_boundary_share[T.cls == c].values for c in CRC_ORDER]
    bp = ax.boxplot(groups, positions=range(len(groups)), widths=0.58, whis=1.5, patch_artist=True, showfliers=False,
                    zorder=2, medianprops=dict(color=pl.INK, lw=1.6), whiskerprops=dict(color=pl.INK2, lw=0.9),
                    capprops=dict(color=pl.INK2, lw=0.9), boxprops=dict(lw=1.0))
    for b, c in zip(bp["boxes"], CRC_ORDER):
        b.set_facecolor(matplotlib.colors.to_rgba(CRC_COLOR[c], 0.2))
        b.set_edgecolor(CRC_COLOR[c])
    rng = np.random.default_rng(3)
    for i, c in enumerate(CRC_ORDER):
        x = i + rng.uniform(-0.17, 0.17, len(groups[i]))
        clinical = (T.clinical_msi[T.cls == c] == "MSI-H").values
        ax.scatter(x[~clinical], groups[i][~clinical], s=20, color=CRC_COLOR[c], edgecolor=pl.SURF, lw=0.5, zorder=3)
        ax.scatter(x[clinical], groups[i][clinical], s=28, color=CRC_COLOR[c], edgecolor=pl.INK, lw=1.1, zorder=4)
    ax.set_ylim(0, max(g.max() for g in groups) * 1.55)      # headroom for the tests and the key
    p_mss = By.p_vs_mss.dropna()
    assert p_mss.max() < 0.05, "the note says every class differs from MSS"
    note(ax, 0.985, "Kruskal–Wallis $p$ = %s\nevery class differs from MSS\n(Mann–Whitney $p$ ≤ %s)"
         % (pfmt(By.kruskal_p.iloc[0]), pfmt(p_mss.max())))
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=6.5, mfc=CRC_COLOR["MSI-high"], mec=pl.INK, mew=1.1,
                              label="clinically MSI-H (PCR/IHC)")],
              frameon=False, fontsize=FS_NOTE, labelcolor=pl.INK2, loc="upper left", bbox_to_anchor=(0.0, 0.74),
              handletextpad=0.0, borderaxespad=0.2, borderpad=0.2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(["%s\n$n$ = %d" % (CRC_NAME[c], By.n[c]) for c in CRC_ORDER], fontsize=FS_NOTE - 0.5,
                       color=pl.INK2, linespacing=1.1, va="top")
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylabel("Boundary SNVs at $k$ ≥ 8 (% of all SNVs)", fontsize=FS_LAB, color=pl.INK2, labelpad=3)
    style(ax, grid="y")
    ax.tick_params(axis="x", length=0, pad=4)
    print("D: %d tumors, Kruskal-Wallis p %.2g; n, median %%, Mann-Whitney p vs MSS: %s"
          % (By.n.sum(), By.kruskal_p.iloc[0],
             "; ".join("%s %d, %.2f, %.2g" % (c, By.n[c], 100 * By.median_share[c], By.p_vs_mss[c])
                       for c in CRC_ORDER)))


FH = BOT + ROW_H + TITLE_H
fig = plt.figure(figsize=(FW, FH))
ax = {k: fig.add_axes([x0 / FW, BOT / FH, w / FW, ROW_H / FH]) for k, (x0, w) in AXES.items()}
panel_a(ax["A"])

T = pd.read_csv(cfg.out("tissue_division_clock.csv"))
St = pd.read_csv(cfg.out("tissue_division_clock_stats.csv")).set_index("share")
T["x"] = np.where(T.divisions_per_year > 0, T.divisions_per_year, FLOOR) * T["sample"].map(SPREAD).fillna(1.0)
panel_clock(ax["B"], T, St.loc["long boundary SNVs"], "long_boundary", COLOR_B, "CpG C>T share",
            "Boundary SNVs at $k$ ≥ 8 (% of all SNVs)", OFFSET_B, key=True)
panel_clock(ax["C"], T, St.loc["CpG C>T"], "cpg_ct", COLOR_C, "boundary SNV share", "CpG C>T (% of all SNVs)",
            OFFSET_C)
for name, letter in (("long boundary SNVs", "B"), ("CpG C>T", "C")):
    s = St.loc[name]
    print("%s: n %d, rho %+.3f, p %.2g, partial %+.3f" % (letter, s.n, s.rho, s.p, s.partial_rho_given_other))
panel_d(ax["D"])

for k in "ABCD":
    fig.text(TITLE_X[k] / FW, (BOT + ROW_H + 0.14) / FH, "%s. %s" % (k, TITLES[k]), fontsize=FS_TITLE, color=pl.INK,
             fontweight="bold", va="bottom", ha="left", linespacing=1.12)
for ext in ("pdf", "png"):
    fig.savefig(cfg.out("Figure5." + ext), dpi=300)
plt.close(fig)
