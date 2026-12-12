"""Final input set: 529 species, 565 genomes, targets from VCF-estimated callable masks.

WHY. Decision of 2026-12-11: use one kind of denominator for every pipeline genome, the
targets counted inside callable masks estimated from the VCF (archive
mutations_vcfmask, downloaded 2026-12-11, unpacked in vcfmask_20261211/). Until now 111
panel genomes used exact callable targets from the rerun and 7 used whole-genome targets;
both groups move to the estimated-mask tables here. SNV counts are the same in all three
sources, which the script asserts cell by cell, so only targets change and the subsampled
draw already in use is kept (its observed column is carried over).

Starts from expanded532/data. Three genomes are marked in genomes.tsv rather than deleted:
  Notechis scutatus      incomplete variant calls (24% of the assembly has no calls)
  Emydoidea blandingii   no callable-region mask (not in either mask archive)
  Anolis sagrei          no callable-region mask
Not from the archive: the African elephant keeps its table from the 2026-12-02 archive
(also an estimated mask; the genome is absent from the new one), and the four locally
scanned genomes (skate, crocodile, leatherback, naked mole-rat) keep exact local masks,
because no estimated-mask table exists for them.
"""
import os, sys, shutil
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.expanduser("~/vms_newdata_20261208/expanded532/data")
NEW = HERE + "/vcfmask_20261211/mutations_vcfmask/"
D = HERE + "/data"
KEY = ["mutation_type", "triplet", "category", "n", "m"]
DROP = {"SAMEA4800209": "incomplete variant calls", "SAMN36942439": "no callable-region mask",
        "SAMN40144551": "no callable-region mask"}


def rd(f):
    return pd.read_csv(f, sep="\t", usecols=range(9), dtype={"n": str, "m": str}, keep_default_na=False)


os.makedirs(D, exist_ok=True)
for x in os.listdir(SRC):
    src, dst = os.path.join(SRC, x), os.path.join(D, x)
    if x in ("tree", "raw_tree", "traits"):          # the prep scripts rewrite these
        if not os.path.isdir(dst) or os.path.islink(dst):
            shutil.copytree(os.path.realpath(src), dst)
    elif x.startswith("counts_"):
        os.makedirs(dst, exist_ok=True)
    elif x != "genomes.tsv" and not os.path.lexists(dst):
        os.symlink(os.path.realpath(src), dst)

G = pd.read_csv(SRC + "/genomes.tsv", sep="\t", keep_default_na=False)
for bs, why in DROP.items():
    assert (G.biosample == bs).sum() == 1 and G.loc[G.biosample == bs, "exclude_reason"].item() == ""
    G.loc[G.biosample == bs, "exclude_reason"] = why
G.to_csv(D + "/genomes.tsv", sep="\t", index=False)

log = []
for bs in G.biosample:
    cur = {k: os.path.realpath("%s/%s/%s.tsv" % (SRC, k, bs)) for k in ("counts_full", "counts_sub")}
    nf = NEW + bs + "_motif_targets.tsv"
    row = dict(biosample=bs, in_archive=os.path.exists(nf), action="kept")
    if row["in_archive"] and os.path.exists(cur["counts_full"]):
        assert open(nf + ".version").read().strip() == "triplet_spectrum_v11_callable", bs
        N, C, Cs = rd(nf), rd(cur["counts_full"]), rd(cur["counts_sub"])
        M = N.merge(C[KEY + ["targets", "observed"]], on=KEY, how="outer", suffixes=("", "_cur"), indicator=True)
        only_cur = M[M._merge == "right_only"]
        assert only_cur.observed_cur.astype(float).sum() == 0, (bs, "SNVs in cells the new table lacks")
        both = M[M._merge == "both"]
        new_only_obs = M[M._merge == "left_only"].observed.astype(float).sum()
        same_obs = (both.observed.astype(float) == both.observed_cur.astype(float)).all() and new_only_obs == 0
        same_tgt = (both.targets.astype(float) == both.targets_cur.astype(float)).all() and len(both) == len(M)
        assert same_obs, (bs, "SNV counts differ from the table in use")
        row.update(tgt_ratio=N.targets.astype(float).sum() / C.targets.astype(float).sum())
        if not same_tgt:
            S = N.merge(Cs[KEY + ["observed"]].rename(columns={"observed": "o"}), on=KEY, how="left")
            S["observed"] = S.o.fillna(0).astype(np.int64)
            assert S.observed.sum() == Cs.observed.astype(np.int64).sum(), bs
            for k, d in (("counts_full", N), ("counts_sub", S[N.columns])):
                dst = "%s/%s/%s.tsv" % (D, k, bs)
                if os.path.lexists(dst): os.remove(dst)
                d.to_csv(dst, sep="\t", index=False, na_rep="NA")
            row["action"] = "targets replaced"
    if row["action"] == "kept":
        for k, f in cur.items():
            dst = "%s/%s/%s.tsv" % (D, k, bs)
            if os.path.exists(f):
                if os.path.lexists(dst): os.remove(dst)
                os.symlink(f, dst)
    row["source_before"] = cur["counts_full"].replace(os.path.expanduser("~"), "~").rsplit("/", 1)[0]
    log.append(row)
L = pd.DataFrame(log).merge(G[["biosample", "species", "theta", "exclude_reason"]], on="biosample")
L.to_csv(HERE + "/build_log.tsv", sep="\t", index=False)
ok = L[(L.exclude_reason == "") & (L.theta.astype(float) >= 4e-4)]
print("eligible genomes %d, species %d" % (len(ok), ok.species.nunique()))
print(ok.groupby(["action", "in_archive"]).size())
print(ok[~ok.in_archive][["biosample", "species", "source_before"]].to_string())
print({k: len(os.listdir(D + "/" + k)) for k in ("counts_full", "counts_sub")})
