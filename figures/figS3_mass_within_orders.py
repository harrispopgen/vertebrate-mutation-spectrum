"""Supplementary Figure 3. Body mass and class shares within orders, with cetaceans and
terrestrial artiodactyls fitted apart (20_mass_within_orders.py). Columns are the classes
significant across all species, ordered as in Figure 2E.
"""
import _path  # noqa: F401
import pandas as pd
import matplotlib.pyplot as plt
import config as cfg
from mutspec import plotting as pl, io

T = pd.read_csv(cfg.out("mass_pgls_orders.csv"))
SPLIT = ["Cetaceans", "Terrestrial artiodactyls"]
A = T[T.group == "All species"]
sig = A[A.q < 0.05]
cols = list(sig[sig.slope < 0].sort_values("q").cls) + list(sig[sig.slope > 0].sort_values("q", ascending=False).cls)
nneg = int((sig.slope < 0).sum())
rows, rcol = pl.order_rows(T[~T.group.isin(SPLIT)], io.panel())
i = rows.index("Artiodactyla") + 1
rows = rows[:i] + SPLIT + rows[i:]
rcol.update({s: rcol["Artiodactyla"] for s in SPLIT})
T["group"] = T.group.replace({s: "  " + s for s in SPLIT})        # indent the two sub-rows
rows = ["  " + r if r in SPLIT else r for r in rows]
rcol.update({"  " + s: rcol[s] for s in SPLIT})
fig, ax = plt.subplots(figsize=(13, 6.5))
xs, ys = pl.class_heatmap(fig, ax, T, rows, cols, rcol, gap_after=nneg,
                          label=r"partial correlation with log$_{10}$ body mass given $\theta$ (PGLS)")
ax.text(xs[nneg - 1] / 2, ys[-1] + 1.5, "share falls with mass", ha="center", color=pl.INK2)
ax.text((xs[nneg] + xs[-1] + 1) / 2, ys[-1] + 1.5, "share rises with mass", ha="center", color=pl.INK2)
fig.axes[-1].xaxis.set_major_locator(plt.FixedLocator([-0.5, 0, 0.5]))   # the colorbar
pl.scale_text(fig, 1.35)
pl.save(fig, "FigureS3")
