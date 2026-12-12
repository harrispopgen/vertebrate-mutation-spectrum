"""How the human boundary-SNV rate depends on tract length, and whether the calls behave
like real variants.

Length curve. data/hprc/boundary_cells.tsv holds, per (boundary type, direction, n, m)
cell of hg38, the number of boundaries and the summed probability H that two random HPRC
haplotypes differ by the extension allele. The rate at tract length k = n + m is
sum(H) / boundaries over the m >= 2 cells. The logistic is fitted to the pooled 12
boundary types, k = 3-18, with cell-bootstrap SEs. Cells with an arm above 20 bp are
missing from that table (arms are capped), which removes the most unbalanced, lowest-rate
cells first once k > 21; the per-k curve to k = 30 is therefore taken from the uncapped
table and is not fitted.

Site frequency spectrum. A sequencing or alignment error is private to one haplotype, so
a class of calls enriched for errors has an excess of singletons; a hypermutable site
is hit on several lineages and has a deficit. Extension alleles at long boundaries are
compared with non-extension alleles at the same positions (same context, different
substitution) and with all SNVs of the genome.

Output: results/human_length_curve_fit.csv, human_length_curve.csv, human_boundary_sfs.csv,
human_boundary_sfs_summary.csv
"""
import _path  # noqa: F401
import numpy as np
import pandas as pd
import config as cfg
from mutspec import slippage as sl

KSHOW, MIN_VARIANTS, AN = 30, 30, 89     # AN: 44 diploid samples + CHM13

# ---- logistic fit
t = pd.read_csv(cfg.data("hprc", "boundary_cells.tsv"), sep="\t")
t = t[t.m >= 2].assign(k=lambda d: d.n + d.m)
c = t[t.k.between(sl.KLO, sl.KHI)]
ki, T, H = (c.k.values - sl.KLO), c.boundaries.values.astype(float), c.H_sum.values
p = sl.fit(*sl.pool(ki, T, H, T))
rng = np.random.default_rng(17)
B = []
for _ in range(cfg.N_BOOT):
    ii = rng.integers(0, len(ki), len(ki))
    r = sl.fit(*sl.pool(ki[ii], T[ii], H[ii], T[ii]), start=p)
    if r is not None and r[1] > 0:
        B.append(r)
B = np.array(B)
est = dict(b=p[0] / sl.L10, A=p[1] / sl.L10, s=p[2], h=p[3])
se = dict(b=np.std(B[:, 0] / sl.L10, ddof=1), A=np.std(B[:, 1] / sl.L10, ddof=1),
          s=np.std(B[:, 2], ddof=1), h=np.std(B[:, 3], ddof=1))
pd.DataFrame([dict(est, **{"se_" + k: v for k, v in se.items()}, nboot=len(B),
                   fold_rise=10 ** est["A"])]).to_csv(cfg.out("human_length_curve_fit.csv"), index=False)
print("human logistic (log10 units; k %d-%d, %d bootstraps):" % (sl.KLO, sl.KHI, len(B)))
print("  " + "   ".join("%s %.2f +- %.2f" % (k, est[k], se[k]) for k in "bAhs")
      + "   (%.0f-fold rise)" % 10 ** est["A"])

# ---- per-k points, pooled and per boundary type; SE of sum(H) is sqrt(sum H^2)
U = pd.read_csv(cfg.data("hprc", "boundary_cells_uncapped.tsv"), sep="\t")
U = U[U.m >= 2].assign(k=lambda d: d.n + d.m)
rows = []
for by, key in (([], "all"), (["grp", "dir"], None)):
    g = U.groupby(by + ["k"])[["boundaries", "n_var", "H_sum", "H2_sum"]].sum().reset_index()
    g["type"] = key if key else g.grp + ":" + g["dir"]
    rows.append(g)
P = pd.concat(rows, ignore_index=True)
P = P[(P.n_var >= MIN_VARIANTS) & P.k.between(sl.KLO, KSHOW)]
P["rate"] = P.H_sum / P.boundaries
P["rate_se"] = np.sqrt(P.H2_sum) / P.boundaries
P["fitted"] = (P.type == "all") & (P.k <= sl.KHI)
P[["type", "k", "boundaries", "n_var", "rate", "rate_se", "fitted"]].to_csv(
    cfg.out("human_length_curve.csv"), index=False)

# ---- site frequency spectra (folded at AN)
def folded(d):
    d = d[(d.ac >= 1) & (d.ac < AN)]
    f = d.groupby(np.minimum(d.ac, AN - d.ac))["count"].sum()
    hi = d["count"][d.ac >= AN - 5].sum()          # unfolded: allele near fixation
    return f, hi


S = pd.read_csv(cfg.data("hprc", "boundary_sfs.tsv"), sep="\t")
S = S[S.m >= 2].assign(k=lambda d: d.n + d.m)
bg = pd.read_csv(cfg.data("hprc", "background_sfs.tsv"), sep="\t")
sets = [("genome-wide SNVs", bg)]
for lab, m in (("k 3-7", S.k < cfg.K_LONG), ("k >= %d" % cfg.K_LONG, S.k >= cfg.K_LONG)):
    sets += [("boundary extension, " + lab, S[m & (S.kind == "ext")]),
             ("same sites, other allele, " + lab, S[m & (S.kind == "ctl")])]
out, spec = [], {}
for lab, d in sets:
    f, hi = folded(d)
    n = f.sum()
    spec[lab] = f / n
    out.append(dict(set=lab, variants=int(n), singleton_frac=f.get(1, 0) / n,
                    doubleton_frac=f.get(2, 0) / n, maf_ge_10_frac=f[f.index >= 10].sum() / n,
                    near_fixed_frac=hi / n))
O = pd.DataFrame(out)
pd.DataFrame(spec).rename_axis("minor_allele_count").to_csv(cfg.out("human_boundary_sfs.csv"))
O.to_csv(cfg.out("human_boundary_sfs_summary.csv"), index=False)
print(O.to_string(index=False, float_format=lambda v: "%.4f" % v))
