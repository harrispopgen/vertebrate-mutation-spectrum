"""Supplementary Tables S1-S12 as one workbook, in the order the text cites them.

Every sheet is a reshaping of tables the analysis steps already wrote, so the workbook
cannot disagree with the figures or the text; nothing is fitted here. The first sheet
lists each table's title, the step that produced it and what its columns mean. Effect
sizes keep the units of the source tables (stated on the first sheet); p values are
two-sided, and q values are Benjamini-Hochberg within the set of tests named there.

Input beyond results/: data/genome_sources.tsv (accessions, sequencing program and
citation per genome), data/somatic/cagan_partners.tsv.
Output: results/supplementary_tables.xlsx, and one CSV per table in results/supplementary_tables/
"""
import _path  # noqa: F401
import os
import numpy as np
import pandas as pd
import config as cfg
from mutspec import io

R = lambda f: pd.read_csv(cfg.out(f))                                      # noqa: E731
TABLES = []       # (sheet, title, source, column notes, frame)


def add(sheet, title, source, notes, frame):
    TABLES.append((sheet, title, source, notes, frame.reset_index(drop=True)))


# ---------------------------------------------------------------- S1 genomes and data references
P = io.panel()
G = pd.read_csv(cfg.data("genome_sources.tsv"), sep="\t", keep_default_na=False)
F = R("slippage_fits.csv")[["biosample"]].assign(fitted=True)
assert set(P.biosample) <= set(G.biosample) and G.species.nunique() == len(P), "genome_sources.tsv does not match the panel"
S1 = G.merge(io.genomes()[["biosample", "contig_n50_pri", "contig_n50_alt", "hifi"]], on="biosample", how="left")
add("S1", "Genomes analyzed and their data sources",
    "analysis/01_panel.py; data/genome_sources.tsv",
    "One row per genome (%d genomes, %d species). representative_genome: the genome that represents its species in "
    "species-level analyses (highest theta among the species' genomes); the others enter only the per-genome logistic fits, "
    "whose species value is the median over genomes. theta: heterozygous SNVs per callable site. assembly_primary / "
    "assembly_alternate: INSDC accessions of the two haplotype assemblies. programs: sequencing programs from the NCBI "
    "BioProject lineage; program_citations: the program papers cited in the main text."
    % (len(S1), S1.species.nunique()), S1)

# ---------------------------------------------------------------- S2 theta regressions
T = R("theta_pgls.csv")
T = T[(T.spectrum == "c52") & (T.subset == "all")].drop(columns=["spectrum", "subset"])
T["group"] = pd.Categorical(T.group, ["All species"] + sorted(set(T.group) - {"All species"}))
add("S2", "Response of each folded triplet mutation class to heterozygosity, across all species and within orders",
    "analysis/03_theta_regressions.py (Figure 2D-E)",
    "PGLS of the class's humanized share on log10 theta, Pagel's lambda (lam) by maximum likelihood. group: all species, or one "
    "order with at least %d species. slope: change in share per tenfold increase in theta; rel: slope / mean_share; log2fc: "
    "log2 fold change in share per tenfold increase in theta; r: partial correlation implied by the t statistic; q: "
    "Benjamini-Hochberg over the 52 classes within a group." % cfg.MIN_ORDER_N,
    T.sort_values(["group", "q"]))

# ---------------------------------------------------------------- S3 theta with life-history controls
L = R("lh_trait_sets.csv")
keep = ["trait_set", "n", "cls", "mean_share", "theta_b", "theta_se", "theta_p", "theta_q", "theta_lam",
        "thetaT_b", "thetaT_se", "thetaT_p", "thetaT_q", "thetaT_lam"]
add("S3", "The response to heterozygosity with and without life-history traits as covariates",
    "analysis/07_life_history.py",
    "For each set of log10 traits (trait_set) and the n species that have them: theta_*: share ~ theta; thetaT_*: share ~ theta "
    "+ traits. b: change in share per tenfold increase in theta. mass_fb: body mass with FishBase values for ray-finned fish. "
    "q: Benjamini-Hochberg over the 52 classes within trait set and model.", L[keep])

# ---------------------------------------------------------------- S4 mass and maturity effects
rows = []
for ts, model in (("mass", "share ~ theta + mass (Figure 3A)"), ("mass+maturity", "share ~ theta + mass + maturity")):
    d = L[L.trait_set == ts]
    for term in ts.split("+"):
        rows.append(pd.DataFrame(dict(model=model, species_set="all species with the traits", n=d.n, cls=d.cls, term=term,
                                      coef=d[term + "_b"], se=d[term + "_se"], log2fc=d[term + "_l2fc"],
                                      p=d[term + "_p"], q=d[term + "_q"], lam=d.thetaT_lam)))
M = R("maturity_by_class.csv")
rows.append(pd.DataFrame(dict(model="share ~ theta + mass + maturity, within class (Figure 3C)", species_set=M["set"], n=M.n,
                              cls=M.cls, term="maturity", coef=M.b, se=M.se, log2fc=M.log2fc, p=M.p, q=M.q, lam=M.lam)))
add("S4", "Effects of body mass and age at maturity on each mutation class",
    "analysis/07_life_history.py, analysis/10_maturity_by_class.py (Figure 3A, 3C)",
    "coef: change in the class's humanized share per tenfold increase in the trait (adult body mass, or female age at "
    "maturity), with theta and the other listed trait in the model; log2fc: the same as a log2 fold change in share. "
    "Fish masses in the within-class fits are from FishBase. q: Benjamini-Hochberg over the 52 classes within model, "
    "species set and term.", pd.concat(rows))

# ---------------------------------------------------------------- S5 COSMIC screens
add("S5", "COSMIC signatures compared with the spectrum's responses to body mass and heterozygosity",
    "analysis/08_cosmic_signatures.py (Figure 3B)",
    "For each mutation type and each COSMIC v3.4 signature with at least 15% of its weight in that type (type_share): Pearson "
    "correlation (r), across the type's triplet classes, between the signature's enrichment over the human germline baseline "
    "and the classes' response to the axis (mass: body mass given theta; theta_given_mass: theta given body mass). p: two-sided, "
    "from 20,000 permutations of the classes; q: Benjamini-Hochberg within type and axis. spearman: rank correlation of the "
    "same pairs, for reference (not tested).", R("cosmic_screens.csv").sort_values(["axis", "type", "p"]))

# ---------------------------------------------------------------- S6 hold-out transfer
A = pd.concat([R("axis_transfer_classes.csv").assign(table="held-out unit"),
               R("axis_transfer_orders.csv").assign(table="held-out unit"),
               R("axis_transfer_meta.csv").rename(columns={"over": "level", "within": "grp"}).assign(table="random-effects summary")],
              sort=False)
add("S6", "Replication of the heterozygosity, body mass and maturity axes in held-out classes and orders",
    "analysis/09_axis_transfer.py",
    "Held-out unit rows: the axis (model) is estimated without the unit and its effect is then measured inside it. transfer: "
    "effect in the held-out unit relative to the effect expected from the rest of the tree (1 = full replication), with "
    "standard error and 95%% interval; p: transfer differs from 0; p_vs1: differs from 1. theta|LH: theta with mass and "
    "maturity in the model. Summary rows: random-effects mean over k units, Cochran's Q, I2 and tau.", A)

# ---------------------------------------------------------------- S7 fish maturity checks
add("S7", "The ray-finned fish maturity signal with assembly-quality covariates and in subsets",
    "analysis/10_maturity_by_class.py",
    "rel_effect: relative change in the class's share per tenfold increase in age at maturity (both: T[C>A]G and T[C>A]A "
    "combined), in the joint model with theta and mass; maturity_sd: spread of log10 maturity in the species used.",
    R("maturity_fish_checks.csv"))

# ---------------------------------------------------------------- S8 per-species logistic fits
Fg = R("slippage_fits.csv").merge(io.genomes()[["biosample", "species", "order", "class_group", "theta"]], on="biosample")
Sp = R("slippage_species.csv")
Fg = Fg[Fg.biosample.isin(G.biosample)].copy()           # the fits include one eligible genome that is not on the tree
Fg["in_species_medians"] = Fg.species.isin(Sp.species)
add("S8", "Logistic fits of boundary SNV mutability against homopolymer tract length",
    "analysis/04_slippage_fits.py (Figure 4B-C)",
    "One row per genome; species-level analyses use the median over a species' genomes. Model: log10 boundary SNV rate at "
    "tract length k = b + A / (1 + exp(-s (k - h))), fitted on human-standardized rates for k = %d to %d. b: log10 baseline; "
    "A: amplitude (log10 fold rise); s: steepness per bp; h: midpoint in bp. *_se: standard deviation over %d bootstrap "
    "replicates (nboot). rate_lo, rate_hi: fitted rates at the baseline and the plateau." % (*cfg.LOGISTIC_K, cfg.N_BOOT),
    Fg[["species", "class_group", "order", "biosample", "theta", "b", "b_se", "A", "A_se", "s", "s_se", "h", "h_se",
        "rate_lo", "rate_lo_se", "rate_hi", "rate_hi_se", "nboot", "in_species_medians"]].sort_values(["class_group", "order", "species"]))

# ---------------------------------------------------------------- S9 within-clade slopes
O = R("slippage_vs_theta_orders.csv").rename(columns={"order": "group"})
O["level"] = "order (Supplementary Figures 6D and 9)"
parts = [O]
if os.path.exists(cfg.out("slippage_clade_pgls.csv")):
    C = R("slippage_clade_pgls.csv").rename(columns={"clade": "group", "lambda": "lam"})
    C["level"], C["parameter"] = "clade (Figure 4B)", "A"
    parts.insert(0, C)
V = R("slippage_vs_theta.csv")
V = V[V.test.isin(["A ~ theta", "h ~ theta", "s ~ theta"])].assign(group="All species", level="all species",
                                                                parameter=lambda d: d.test.str[0]).drop(columns=["test", "note"])
add("S9", "Slopes of the slippage curve parameters on heterozygosity within clades",
    "analysis/16_slippage_vs_theta.py; figures/fig4_slippage.py",
    "PGLS of a species' logistic parameter (A: amplitude, log10 fold; h: midpoint, bp; s: steepness, per bp) on log10 theta, "
    "Pagel's lambda (lam) by maximum likelihood. slope: change per tenfold increase in theta; n: species; r: partial "
    "correlation implied by the t statistic.",
    pd.concat([V] + parts, sort=False)[["level", "group", "parameter", "n", "slope", "se", "p", "r", "lam"]])

# ---------------------------------------------------------------- S10 colon crypt species and germline partners
K = pd.read_csv(cfg.data("somatic", "cagan_partners.tsv"), sep="\t")
Dm = R("soma_germline_distances.csv").set_index("soma")
K["distance_to_own_partner"] = [Dm.loc[s, s] for s in K.soma]
K["mean_distance_to_other_partners"] = [(Dm.loc[s].sum() - Dm.loc[s, s]) / (Dm.shape[1] - 1) for s in K.soma]
K["rank_of_own_partner"] = [int((Dm.loc[s] < Dm.loc[s, s]).sum()) + 1 for s in K.soma]
add("S10", "Colon crypt somatic datasets and their germline partners",
    "analysis/13_soma_germline_match.py (Figure 5A)",
    "soma: species with colon crypt somatic mutations (Cagan et al. 2022). partner_species: germline genome it is paired with; "
    "shared_rank: lowest taxonomic rank shared by the two. source: panel (a genome of the panel; key is its BioSample) or "
    "extra (a germline dataset outside the panel). Distances are Aitchison distances between the somatic spectrum and "
    "germline spectra at homopolymer (n, m) resolution; rank 1 means the own partner is the closest of the 15.",
    K.rename(columns={"key": "partner_genome"}))

# ---------------------------------------------------------------- S11 human tissues
add("S11", "Long boundary SNV share and stem-cell division rate in human tissues",
    "analysis/14_tissue_division_clock.py (Figure 5B-C)",
    "One row per tissue sample (Abascal et al. 2021; Moore et al. 2021). divisions_per_year: stem-cell divisions per year for "
    "the tissue named in division_source_row (Tomasetti and Vogelstein 2015). long_boundary_share: boundary SNVs in "
    "homopolymer motifs of %d bp or more as a fraction of all SNVs; cpg_ct_share: CpG C>T as a fraction of all SNVs; lo, hi: "
    "95%% binomial interval." % cfg.K_LONG, R("tissue_division_clock.csv"))

# ---------------------------------------------------------------- S12 tumors
add("S12", "Classification of colorectal tumors by repair status",
    "analysis/15_crc_msi.py (Figure 5D, Supplementary Figure 10)",
    "One row per tumor (Kim et al. 2026). cls: class assigned from indel_snv_ratio and snv_per_mb with the thresholds in "
    "Methods. clinical_msi: the cohort's clinical call. long_boundary_share: boundary SNVs in homopolymer motifs of %d bp or "
    "more as a fraction of all SNVs." % cfg.K_LONG, R("crc_classes.csv"))

# ---------------------------------------------------------------- write
os.makedirs(cfg.out("supplementary_tables"), exist_ok=True)
contents = pd.DataFrame([dict(table="Table " + s, title=t, rows=len(d), produced_by=src, columns=n) for s, t, src, n, d in TABLES])
with pd.ExcelWriter(cfg.out("supplementary_tables.xlsx"), engine="openpyxl") as xl:   # the sheet formatting below is openpyxl's
    contents.to_excel(xl, sheet_name="Contents", index=False)
    for s, t, src, n, d in TABLES:
        assert len(d) and not d.columns.duplicated().any(), s
        d.to_excel(xl, sheet_name="Table " + s, index=False)
        d.to_csv(cfg.out("supplementary_tables", "Table%s.csv" % s), index=False)
        print("Table %-3s %5d rows  %s" % (s, len(d), t))
    for ws in xl.sheets.values():                     # readable without resizing by hand
        ws.freeze_panes = "A2"
        for col in ws.columns:
            w = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
            ws.column_dimensions[col[0].column_letter].width = min(max(10, w + 2), 60)
