"""Compile the life-history table from the raw database downloads.

Input layout (data/raw_traits/; sources and versions in data/README.md):
    anage_data.txt                   AnAge build 15 (Tacutu et al. 2018)
    amniote.csv                      Amniote Life History Database (Myhrvold et al. 2015)
    fishbase/{species,maturity,fecundity,estimate}.parquet   FishBase 04/2025 (rfishbase mirror)
    combine_trait_data_reported.csv  COMBINE reported values (Soria et al. 2021); the imputed
                                     table is deliberately not used
    bird2020_tableS1.xlsx            Bird et al. 2020, Table S1
    synonyms_anage.csv               curated: sp, anage_name
    synonyms_fishbase.csv            curated: sp, fb_name
    longevity_curated.csv            curated, provenanced maximum longevity with a match tier
                                     per species (A direct, B synonym, C congener; only A and B
                                     are used)

For each trait the sources are tried in a fixed order and the first positive value is
taken; values are never averaged across databases. Body mass from FishBase length-weight
relationships is kept in its own column (adult_mass_fishbase_g): it is an estimate, used
only where stated.

Output: data/traits/life_history.tsv, one row per species in data/genomes.tsv
"""
import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg  # noqa: E402

RAW = cfg.data("raw_traits")
FISH_CLASSES = ["Actinopterygii", "Chondrichthyes", "Cephalaspidomorphi", "Sarcopterygii", "Actinopteri"]


def num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) and v > 0 else np.nan


def pick(*vals):
    for v, src in vals:
        v = num(v)
        if np.isfinite(v):
            return v, src
    return np.nan, ""


def fishbase_mass(sp, anage):
    """Adult mass a (0.62 Lmax)^b from FishBase's Bayesian length-weight parameters.

    0.62 is the FishBase-wide median of common length / maximum length (same length
    type). The estimate is shifted by its median log error against AnAge adult weights
    of fishes."""
    es = pd.read_parquet(os.path.join(RAW, "fishbase", "estimate.parquet"),
                         columns=["SpecCode", "a", "b", "MaxLengthTL"])
    F = sp[["SpecCode", "sp", "CommonLength", "LTypeComM", "Length", "LTypeMaxM"]].merge(es, on="SpecCode", how="left")
    for c in ("CommonLength", "Length", "a", "b", "MaxLengthTL"):
        F[c] = pd.to_numeric(F[c], errors="coerce")
    F = F.drop_duplicates("SpecCode").set_index("SpecCode")
    F.loc[~(F.a.gt(0) & F.b.between(2.0, 4.0)), ["a", "b"]] = np.nan
    same = F.LTypeComM.fillna("") == F.LTypeMaxM.fillna("")
    cr = (F.CommonLength / F.Length)[same & F.CommonLength.notna() & F.Length.gt(0)]
    cr = cr[(cr > 0) & (cr <= 1)].median()
    w = F.a * (cr * F.MaxLengthTL) ** F.b
    A = anage[anage.Class.isin(FISH_CLASSES) & anage["Adult weight (g)"].gt(0)]
    code = A.index.map(dict(zip(F.sp, F.index)))
    e = np.log10(w.reindex(code[code.notna()]).values) - np.log10(A["Adult weight (g)"][code.notna()].values)
    bias = np.nanmedian(e)
    print("FishBase mass: common/max length ratio %.2f; shift %+.3f log10 g on %d AnAge fishes "
          "(median abs error %.2f)" % (cr, -bias, np.isfinite(e).sum(), np.nanmedian(np.abs(e))))
    return w / 10 ** bias


def main():
    names = sorted(pd.read_csv(cfg.data("genomes.tsv"), sep="\t").species.dropna().unique())
    A = pd.read_csv(os.path.join(RAW, "anage_data.txt"), sep="\t")
    A["sp"] = A.Genus + " " + A.Species
    A = A.set_index("sp")
    amap = pd.read_csv(os.path.join(RAW, "synonyms_anage.csv")).dropna(subset=["anage_name"])
    amap = dict(zip(amap.sp, amap.anage_name))
    M = pd.read_csv(os.path.join(RAW, "amniote.csv")).replace(-999, np.nan)
    M["sp"] = M.genus + " " + M.species
    M = M.drop_duplicates("sp").set_index("sp")
    fb = os.path.join(RAW, "fishbase")
    sp = pd.read_parquet(os.path.join(fb, "species.parquet"))
    sp["sp"] = sp.Genus + " " + sp.Species
    code = dict(zip(sp.sp, sp.SpecCode))
    fmap = pd.read_csv(os.path.join(RAW, "synonyms_fishbase.csv")).dropna(subset=["fb_name"])
    fmap = dict(zip(fmap.sp, fmap.fb_name))
    mat = pd.read_parquet(os.path.join(fb, "maturity.parquet"))
    mat = mat.assign(age_d=mat.tm.fillna(mat[["AgeMatMin", "AgeMatMin2"]].mean(axis=1)) * 365.25)
    mat = mat[mat.age_d > 0]
    sx = mat.Sex.str.lower().fillna("unsexed")
    fem = mat[sx.isin(["female", "unsexed", "mixed"])].groupby("Speccode").age_d.median()
    mal = mat[sx.isin(["male", "unsexed", "mixed"])].groupby("Speccode").age_d.median()
    fec = pd.read_parquet(os.path.join(fb, "fecundity.parquet"))
    fec = fec.assign(f=np.sqrt(fec.FecundityMin * fec.FecundityMax).fillna(fec.FecundityMean))
    fec = fec[fec.f > 0].groupby("SpecCode").f.median()
    wfb = fishbase_mass(sp, A)

    C = pd.read_csv(os.path.join(RAW, "combine_trait_data_reported.csv"))
    gl_m = pd.concat([C.set_index("iucn2020_binomial").generation_length_d,
                      C.set_index("phylacine_binomial").generation_length_d])
    gl_m = gl_m[~gl_m.index.duplicated()]
    B = pd.read_excel(os.path.join(RAW, "bird2020_tableS1.xlsx"), sheet_name="DATA", header=None,
                      skiprows=2).iloc[:, [6, 7, 9]]
    B.columns = ["sp", "S", "F"]            # adult survival, age at first breeding
    B[["S", "F"]] = B[["S", "F"]].apply(pd.to_numeric, errors="coerce")
    B = B.dropna().drop_duplicates("sp").set_index("sp")
    B = B[(B.S > 0) & (B.S < 1) & (B.F > 0)]
    gl_b = (B.F + B.S / (1 - B.S)) * 365.25
    Lg = pd.read_csv(os.path.join(RAW, "longevity_curated.csv")).set_index("species")
    cls = pd.read_csv(cfg.data("genomes.tsv"), sep="\t").drop_duplicates("species").set_index("species")["class"]

    rows = []
    for s in names:
        an = s if s in A.index else amap.get(s)
        a = A.loc[an] if an in A.index else None
        m = M.loc[s] if s in M.index else None
        c = code.get(s, code.get(fmap.get(s, ""), None))
        g = lambda d, col: d[col] if d is not None and col in d.index else np.nan  # noqa: E731
        fbv = lambda t: t.get(c, np.nan) if c is not None else np.nan             # noqa: E731
        r = dict(species=s)

        def put(k, *vals):
            r[k], r[k + "_src"] = pick(*vals)
        put("adult_mass_g", (g(a, "Adult weight (g)"), "AnAge"), (g(m, "adult_body_mass_g"), "Amniote"))
        r["adult_mass_fishbase_g"] = num(fbv(wfb))
        put("female_maturity_d", (g(a, "Female maturity (days)"), "AnAge"),
            (g(m, "female_maturity_d"), "Amniote"), (fbv(fem), "FishBase"))
        put("male_maturity_d", (g(a, "Male maturity (days)"), "AnAge"),
            (g(m, "male_maturity_d"), "Amniote"), (fbv(mal), "FishBase"))
        put("gestation_incubation_d", (g(a, "Gestation/Incubation (days)"), "AnAge"),
            (g(m, "gestation_d"), "Amniote"), (g(m, "incubation_d"), "Amniote"))
        put("clutch_size", (g(a, "Litter/Clutch size"), "AnAge"),
            (g(m, "litter_or_clutch_size_n"), "Amniote"), (fbv(fec), "FishBase"))
        put("clutches_per_y", (g(a, "Litters/Clutches per year"), "AnAge"),
            (g(m, "litters_or_clutches_per_y"), "Amniote"))
        put("offspring_mass_g", (g(a, "Birth weight (g)"), "AnAge"),
            (g(m, "birth_or_hatching_weight_g"), "Amniote"), (g(m, "egg_mass_g"), "Amniote"))
        # annual fecundity only where clutch size is a tetrapod litter/clutch, not fish egg counts
        r["annual_fecundity"] = (r["clutch_size"] * r["clutches_per_y"]
                                 if r["clutch_size_src"] in ("AnAge", "Amniote") else np.nan)
        r["offspring_rel_mass"] = r["offspring_mass_g"] / r["adult_mass_g"]
        if s in Lg.index and Lg.tier[s] in ("A", "B"):
            r["longevity_y"], r["longevity_src"] = num(Lg.longevity_y[s]), Lg.source[s]
        k = cls.get(s)
        if k == "Aves":
            r["generation_length_d"], r["generation_length_src"] = num(gl_b.get(s, np.nan)), "Bird et al. 2020"
        elif s in gl_m.index:               # COMBINE lists mammals only; no class needed
            r["generation_length_d"], r["generation_length_src"] = num(gl_m[s]), "COMBINE reported"
        r["bmr_w"], r["bmr_mass_g"] = num(g(a, "Metabolic rate (W)")), num(g(a, "Body mass (g)"))
        rows.append(r)
    T = pd.DataFrame(rows)
    for c in [c for c in T.columns if c.endswith("_src")]:
        v = c[:-4] if c[:-4] in T else [k for k in T.columns if k.startswith(c[:-4]) and k != c][0]
        T.loc[T[v].isna(), c] = ""
        T[c] = T[c].fillna("")
    os.makedirs(cfg.data("traits"), exist_ok=True)
    T.to_csv(cfg.data("traits", "life_history.tsv"), sep="\t", index=False)
    print(T.drop(columns="species").notna().sum()[[c for c in T.columns if not c.endswith("_src") and c != "species"]].to_string())


if __name__ == "__main__":
    main()
