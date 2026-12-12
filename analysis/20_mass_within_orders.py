"""Body mass and the spectrum within orders, with Artiodactyla split.

share ~ theta + mass per class (cfg.TREE tree, Pagel's lambda by ML), on all species with
a measured mass and within every order with at least MIN_ORDER_N of them. Cetaceans
reached large size recently and their mass is decoupled from the rest of their life
history, so Artiodactyla is also fitted as cetaceans and terrestrial species apart;
those two rows fall below MIN_ORDER_N and are underpowered for single classes.

r is the partial correlation with mass, t / sqrt(t^2 + df); q is Benjamini-Hochberg over
the 52 classes within a row.

Output: results/mass_pgls_orders.csv
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
import config as cfg
from mutspec import io, phylo, traits

CETACEA = {"Balaenidae", "Balaenopteridae", "Delphinidae", "Phocoenidae", "Monodontidae", "Physeteridae",
           "Kogiidae", "Ziphiidae", "Eschrichtiidae", "Iniidae", "Pontoporiidae", "Lipotidae",
           "Platanistidae", "Neobalaenidae"}

S = pd.read_csv(cfg.out("spectra.csv"))
S["family"] = io.panel().set_index("species").family.reindex(S.species).values
S["mass"] = traits.load(S.species)["mass"].values
cols = [c for c in S.columns if c.startswith("c52|")]
C = phylo.covariance(S.species, cfg.TREE)
has = np.isfinite(S.mass.values)
n = S.order[has].value_counts()
sets = [("All species", has)] + [(o, has & (S.order == o).values) for o in n.index[n >= cfg.MIN_ORDER_N]]
art, cet = (S.order == "Artiodactyla").values, S.family.isin(CETACEA).values
sets += [("Cetaceans", has & art & cet), ("Terrestrial artiodactyls", has & art & ~cet)]

rows = []
for name, m in sets:
    ii = np.where(m)[0]
    X = np.column_stack([np.ones(len(ii)), S.log10_theta.values[ii], S.mass.values[ii]])
    out = []
    for c in cols:
        f = phylo.gls(S[c].values[ii], X, C[np.ix_(ii, ii)], xatol=1e-3)
        out.append(dict(group=name, n=len(ii), cls=c[4:], lam=f.lam, slope=f.b[2], se=f.se[2], p=f.p[2], r=f.r[2]))
    out = pd.DataFrame(out)
    out["q"] = phylo.bh(out.p.values)
    rows.append(out)
    print("%-26s n %3d   q<0.05: %2d   mass range %.1f decades" % (name, len(ii), (out.q < 0.05).sum(), np.ptp(X[:, 2])), flush=True)
T = pd.concat(rows, ignore_index=True)
A = T[T.group == "All species"].set_index("cls").r
for g in ("Cetaceans", "Terrestrial artiodactyls", "Artiodactyla"):
    d = T[T.group == g].set_index("cls").r
    print("%-26s correlation of its 52 r values with all species: %+.2f" % (g, np.corrcoef(d, A.reindex(d.index))[0, 1]))
T.to_csv(cfg.out("mass_pgls_orders.csv"), index=False)
