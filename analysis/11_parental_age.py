"""Does the maturity axis look like parental aging?

In human trios the DNM spectrum shifts with the parents' ages. If later-maturing species
simply have older parents, the per-class effect of maturity on the species spectrum
should correlate with the per-class effect of parental age on DNMs.

PARENTAL-AGE SIGNATURE. Linear probability model over DNMs, P(DNM is class c) ~ father's
age + mother's age (both centered); the effect is the summed (or the father's)
coefficient divided by the class's share: fractional change in share per year. It is
computed from per-trio class counts (data/external, see dev/export_parental_age.py),
which give the same least-squares solution as the per-DNM regression; intervals
resample trios. Human: deCODE (Halldorsson 2019). Dog: Zhang 2025.

MATURITY VECTORS are the joint-model coefficients of 10_maturity_by_class.py, for all
species, mammals, birds and fish, at 52 classes and at the 5 pooled types. The p value
for each correlation re-simulates maturity on the tree given mass.

Output: results/parental_age_signatures.csv   per class/type: human and dog effects with CIs
        results/parental_age_vs_maturity.csv  r(maturity vector, human signature), by species set
        results/parental_age_dog.csv          dog signature vs human signature and vs mammal maturity
"""
import _path  # noqa: F401
import os
import numpy as np
import pandas as pd
import config as cfg
from mutspec import phylo, lh_models as lh
from mutspec.classes import class_type, TYPES

NSIM = int(os.environ.get("NSIM", 2000))
NBOOT = int(os.environ.get("NBOOT", 500))


class Trios(object):
    def __init__(self, name, cls):
        d = pd.read_csv(cfg.data("external", name + "_trio_class_counts.tsv"), sep="\t")
        ty = np.array([class_type(c) for c in cls])
        self.N = {"52 classes": d[cls].values.astype(float)}
        self.N["5 types"] = np.column_stack([self.N["52 classes"][:, ty == t].sum(1) for t in TYPES])
        self.n = self.N["52 classes"].sum(1)
        mean = lambda v: (v * self.n).sum() / self.n.sum()                 # noqa: E731
        self.x = np.column_stack([np.ones(len(d)), d.father_age - mean(d.father_age),
                                  d.mother_age - mean(d.mother_age)])
        self.ntrio, self.ndnm = len(d), int(self.n.sum())

    def effects(self, w=None):
        """{(resolution, 'both' | 'father'): relative effect per year}; w = trio weights."""
        w = np.ones(self.ntrio) if w is None else w
        XtX = (self.x * (w * self.n)[:, None]).T @ self.x
        out = {}
        for res, N in self.N.items():
            B = np.linalg.solve(XtX, self.x.T @ (N * w[:, None]))
            p = (N * w[:, None]).sum(0) / (w * self.n).sum()
            p = np.where(p > 0, p, np.nan)
            out[res, "both"], out[res, "father"] = (B[1] + B[2]) / p, B[1] / p
        return out

    def draw(self, rng):
        return self.effects(np.bincount(rng.choice(self.ntrio, self.ntrio), minlength=self.ntrio).astype(float))


def r_(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[ok], b[ok])[0, 1]


def ci(B):
    return np.nanpercentile(B, 2.5, 0), np.nanpercentile(B, 97.5, 0)


# ---------------------------------------------------------------- signatures
_, cls = lh.frame()
H, G = Trios("decode", cls), Trios("dog", cls)
print("human: %d DNMs, %d trios; dog: %d DNMs, %d trios" % (H.ndnm, H.ntrio, G.ndnm, G.ntrio))
h0, g0 = H.effects(), G.effects()
rng = np.random.default_rng(11)
HB, GB = [], []
for _ in range(NBOOT):
    HB.append(H.draw(rng))
    GB.append(G.draw(rng))
names = {"52 classes": cls, "5 types": TYPES}
rows = []
for res, nm in names.items():
    T = pd.DataFrame({"resolution": res, "cls": nm})
    for sp, e0, EB in (("human", h0, HB), ("dog", g0, GB)):
        for d in ("both", "father"):
            T["%s_%s" % (sp, d)] = e0[res, d]
            T["%s_%s_lo" % (sp, d)], T["%s_%s_hi" % (sp, d)] = ci(np.array([b[res, d] for b in EB]))
    rows.append(T)
pd.concat(rows).to_csv(cfg.out("parental_age_signatures.csv"), index=False)

# ---------------------------------------------------------------- maturity vectors vs human
vec, rows = {}, []
for res, kw in (("52 classes", {}), ("5 types", dict(types=True))):
    h = h0[res, "both"]
    for key, fm in (("all", False), ("Mammalia", False), ("Aves", False), ("Actinopteri", True)):
        D, cols = lh.frame(fish_mass=fm, **kw)
        D = D[D.lm.notna() & D.lf.notna() & ((D.grp == key) | (key == "all"))].reset_index(drop=True)
        F = lh.JointFit(D, cols, phylo.covariance(D.species, cfg.TREE))
        v = F.run()[:, 1]
        vec[res, key] = (v, np.array([f.se[3] for f in F.fits]) / F.mu)
        null = lh.sim_null(F, 1, NSIM, np.random.default_rng(11), lambda u: np.corrcoef(h, u)[0, 1])
        r = np.corrcoef(h, v)[0, 1]
        rows.append(dict(resolution=res, set=key, n=F.n, r=r, p=(1 + (np.abs(null) >= abs(r)).sum()) / (1 + NSIM)))
        print("%-10s %-12s n %3d  r(maturity, human parental age) %+.2f  p %.4f"
              % (res, key, F.n, r, rows[-1]["p"]), flush=True)
pd.DataFrame(rows).to_csv(cfg.out("parental_age_vs_maturity.csv"), index=False)
pd.concat([pd.DataFrame({"resolution": res, "set": key, "cls": names[res], "maturity_rel": v, "maturity_rel_se": se})
           for (res, key), (v, se) in vec.items()]).to_csv(cfg.out("maturity_vectors.csv"), index=False)

# ---------------------------------------------------------------- dog
rows = []
for res in names:
    mat = vec[res, "Mammalia"][0]
    for d in ("both", "father"):
        x, xb = g0[res, d], [b[res, d] for b in GB]
        for y, yb in (("human", [b[res, d] for b in HB]), ("mammal maturity", None)):
            ref = h0[res, d] if yb else mat
            bs = np.array([r_(xb[i], yb[i] if yb else mat) for i in range(NBOOT)])
            rows.append(dict(resolution=res, parent=d, dog_vs=y, r=r_(x, ref), lo=np.nanpercentile(bs, 2.5),
                             hi=np.nanpercentile(bs, 97.5), frac_positive=np.nanmean(bs > 0)))
R = pd.DataFrame(rows)
R.to_csv(cfg.out("parental_age_dog.csv"), index=False)
print(R.round(2).to_string(index=False))
