"""Supplementary Figure 4. The dog paternal-age signature against human trios and
against the mammalian maturity axis.

Five pooled mutation types (four folded 1-mer types plus CpG transitions); each point is
the fractional change in a type's share of de novo mutations per year of father's age
(11_parental_age.py). Bars are 95% intervals from resampling trios.

A  dog (Zhang 2025) against human (Halldorsson 2019)
B  dog against the effect of female age at maturity on the heterozygosity spectrum of
   mammals (10_maturity_by_class.py; bars are standard errors)
"""
import _path  # noqa: F401
import pandas as pd
import matplotlib.pyplot as plt
import config as cfg
from mutspec import plotting as pl

RES = "5 types"
S = pd.read_csv(cfg.out("parental_age_signatures.csv"))
S = S[S.resolution == RES].set_index("cls")
M = pd.read_csv(cfg.out("maturity_vectors.csv"))
M = M[(M.resolution == RES) & (M.set == "Mammalia")].set_index("cls").reindex(S.index)
D = pd.read_csv(cfg.out("parental_age_dog.csv"))
D = D[(D.resolution == RES) & (D.parent == "father")].set_index("dog_vs")

fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3))
y, ylo, yhi = 100 * S.dog_father, 100 * S.dog_father_lo, 100 * S.dog_father_hi
panels = [("A", "human", 100 * S.human_father, (100 * (S.human_father - S.human_father_lo),
                                               100 * (S.human_father_hi - S.human_father)),
           "Human: % change in share per year of father's age", "Dog and human paternal-age effects"),
          ("B", "mammal maturity", 100 * M.maturity_rel, 100 * M.maturity_rel_se,
           "Mammals: % change in share per tenfold later maturity", "Dog paternal age and mammalian maturity")]
for ax, (letter, key, x, xerr, xlab, ttl) in zip(axes, panels):
    for c in S.index:
        ax.errorbar(x[c], y[c], yerr=[[y[c] - ylo[c]], [yhi[c] - y[c]]],
                    xerr=[[xerr[0][c]], [xerr[1][c]]] if isinstance(xerr, tuple) else xerr[c],
                    fmt=pl.TYPE_MARKER[c], color=pl.TYPE_COLOR[c], ms=7, lw=1, label=pl.TYPE_NAME[c])
    ax.axhline(0, color=pl.AXIS, lw=0.8)
    ax.axvline(0, color=pl.AXIS, lw=0.8)
    r = D.loc[key]
    ax.text(0.97, 0.05, "r = %.2f (95%% interval %.2f to %.2f)" % (r.r, r.lo, r.hi), transform=ax.transAxes,
            ha="right", color=pl.INK2, fontsize=8)
    ax.set_xlabel(xlab, color=pl.INK2)
    pl.style(ax, grid="both")
    pl.title(ax, letter, ttl)
axes[0].set_ylabel("Dog: % change in share per year of father's age", color=pl.INK2)
axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
fig.tight_layout()
pl.save(fig, "FigureS4")
