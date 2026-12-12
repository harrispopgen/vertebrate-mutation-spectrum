"""Do known mutational signatures explain which contexts respond to body mass?

If the germline exposure to signature s falls with mass, removing a little of s from a
baseline spectrum b changes the log share of class c in proportion to s_c / b_c. So the
mass coefficient of each class, as d log share per log10 g (coefficient / mean share),
should be proportional across classes to the signature's enrichment over the human
germline baseline, s_c / b_c. Both are on hg38 composition, so target abundance cancels.

WHY PEARSON. The prediction is linear in the enrichment, so the test statistic is the
Pearson correlation, with a two-sided p from permuting the enrichments over the classes.
A rank correlation discards the magnitudes and so rewards a signature concentrated in
one or two classes whenever those classes are merely among the more responsive ones:
SBS91 (two thirds of its C<>A weight in T[C>A]G and T[C>A]A) had the best Spearman rho
with the mass effect although T[C>A]G, which it predicts to respond most, responds
eighth of sixteen. Spearman's rho is still tabulated, without a test.

1. HEADLINE (Figure 3B): the signature named in HEADLINE across the 16 C<>A classes, with
   a 1/SE^2-weighted least-squares line. SBS36 (MUTYH deficiency, unrepaired
   8-oxoguanine) fits best; SBS18 (oxidative damage) has nearly the same C<>A profile and
   is the runner-up. The theta-given-mass coefficients of the same fit are tested the
   same way.
2. SCREENS. Within each mutation type, every COSMIC v3.4 signature with >= 15% of its
   mass in that type (possible sequencing artifacts excluded), BH across candidates.

Reads results/lh_trait_sets.csv (07_life_history.py), trait set 'mass'.
Output: results/cosmic_headline_mass.csv (per class), cosmic_headline_mass_summary.csv, cosmic_screens.csv
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import config as cfg
from mutspec import cosmic, phylo

HEADLINE = "SBS36"
NPERM, MIN_SHARE = 20000, 0.15
L = pd.read_csv(cfg.out("lh_trait_sets.csv"))
L = L[L.trait_set == "mass"].set_index("cls")
Sig = cosmic.load()
b = cosmic.human_baseline(pd.read_csv(cfg.out("spectra.csv"))).reindex(L.index)
rel, rse = L.mass_b / L.mean_share, L.mass_se / L.mean_share
trel, trse = L.thetaT_b / L.mean_share, L.thetaT_se / L.mean_share


def perm_test(x, y, rng):
    """Pearson r of x with y and its two-sided permutation p (all permutations at once)."""
    zx, zy = (x - x.mean()) / x.std(), (y - y.mean()) / y.std()
    r = zx @ zy / len(zx)
    nul = np.array([rng.permutation(zy) for _ in range(NPERM)]) @ zx / len(zx)
    return r, (1 + (np.abs(nul) >= abs(r) - 1e-12).sum()) / (1 + NPERM)


# ---- 1: the headline signature on the C<>A classes
ca = [c for c in L.index if c[2:5] == "C>A"]
x, y, e = (Sig[HEADLINE] / b).reindex(ca).values, rel.reindex(ca).values, rse.reindex(ca).values
X = np.column_stack([np.ones(len(x)), x])
beta = np.linalg.solve((X.T / e ** 2) @ X, (X.T / e ** 2) @ y)
rng = np.random.default_rng(1)
r, pperm = perm_test(x, y, rng)
rt, ppt = perm_test(x, trel.reindex(ca).values, rng)
pd.DataFrame(dict(signature=HEADLINE, cls=ca, enrichment=x, mass_rel=y, mass_rel_se=e, theta_given_mass_rel=trel.reindex(ca).values,
                  theta_given_mass_rel_se=trse.reindex(ca).values)).to_csv(cfg.out("cosmic_headline_mass.csv"), index=False)
pd.DataFrame([dict(signature=HEADLINE, n_species=int(L.n.iloc[0]), n_classes=len(ca), pearson=r, perm_p=pperm,
                   spearman=spearmanr(x, y)[0], wls_intercept=beta[0], wls_slope=beta[1], theta_given_mass_pearson=rt,
                   theta_given_mass_perm_p=ppt)]).to_csv(cfg.out("cosmic_headline_mass_summary.csv"), index=False)
print("%s vs mass effect, %d C<>A classes (%d species): Pearson %+.2f, permutation p %.2g; "
      "theta given mass %+.2f (p %.3f)" % (HEADLINE, len(ca), L.n.iloc[0], r, pperm, rt, ppt))

# ---- 2: screens within each type, for the mass and the theta-given-mass coefficients
rows = []
for typ in ("C>A", "C>G", "T>A", "C>T"):
    tc = [c for c in L.index if c[2:5] == typ]
    share = Sig.loc[tc].sum()
    cand = [s for s in Sig.columns if share[s] >= MIN_SHARE and s not in cosmic.ARTEFACT]
    for axis, v in (("mass", rel), ("theta_given_mass", trel)):
        rng = np.random.default_rng(9)
        out = []
        for s in cand:
            xs, ys = (Sig[s] / b).reindex(tc).values, v.reindex(tc).values
            r, p = perm_test(xs, ys, rng)
            out.append(dict(type=typ, axis=axis, signature=s, type_share=share[s], r=r, p=p, spearman=spearmanr(xs, ys)[0]))
        out = pd.DataFrame(out)
        out["q"] = phylo.bh(out.p.values)
        rows.append(out)
        top = out.sort_values("p").head(3)
        print("%s %-17s %2d candidates; best: %s" % (typ, axis, len(cand), "; ".join(
            "%s r %+.2f q %.2g" % (a.signature, a.r, a.q) for a in top.itertuples())), flush=True)
pd.concat(rows).to_csv(cfg.out("cosmic_screens.csv"), index=False)
