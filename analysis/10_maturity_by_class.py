"""Female age at maturity and the spectrum, within mammals, birds and ray-finned fish.

Almost all maturity data come from these three classes, so the joint model
share ~ theta + body mass + maturity is fitted inside each (fish masses filled from
FishBase length-weight estimates) and the three maturity vectors are compared.

  1. per-class maturity coefficients for the 52 classes, BH within each class set;
  2. is there any maturity signal? |v|^2 of the maturity vector against vectors refitted
     with maturity re-simulated on the tree given mass (lh_models.simulate);
  3. correlations between the three maturity vectors, and of each with its own and the
     other sets' mass vectors;
  4. can maturity and mass be told apart? H0: every class responds to ONE index
     lm + c lf, so the maturity vector is proportional to the mass vector (a rank-1
     trait effect). The statistic is the summed loss of fit from forcing rank 1,
     minimized over the mixing angle; its null comes from a parametric bootstrap that
     keeps the empirical covariance of residuals across classes;
  5. the fish signal sits in T[C>A]G and T[C>A]A, which resemble sequencing-artifact
     signatures: maturity effect on their shares with assembly-quality covariates, in
     HiFi and non-HiFi assemblies, within fish orders, and leaving out each order;
  6. birds: does an order's own maturity vector resemble the other birds'?

Output: results/maturity_by_class.csv, maturity_signal.csv, maturity_vector_correlations.csv,
        maturity_rank1.csv, maturity_fish_checks.csv, maturity_bird_orders.csv
"""
import _path  # noqa: F401
import os
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
import config as cfg
from mutspec import io, phylo, lh_models as lh
from mutspec.classes import class_type

NSIM = int(os.environ.get("NSIM", 2000))
NB = int(os.environ.get("NB", 2000))
SETS = ["Mammalia", "Aves", "Actinopteri"]
r_ = lambda a, b: float(np.corrcoef(a, b)[0, 1])                          # noqa: E731


def complete(fish_mass, **kw):
    D, cols = lh.frame(fish_mass=fish_mass, **kw)
    D = D[D.lm.notna() & D.lf.notna()].reset_index(drop=True)
    return D, cols, phylo.covariance(D.species, cfg.TREE)


def joint(D, C, cols, m):
    ii = np.where(m)[0]
    return lh.JointFit(D.iloc[ii], cols, C[np.ix_(ii, ii)])


D, cols, C = complete(True)
D0, _, C0 = complete(False)                 # measured masses only, for the all-species fits
print("species with mass and maturity: %d (%d with measured mass); %s"
      % (len(D), len(D0), D.grp.value_counts().to_dict()))

# ---------------------------------------------------------------- 1-3 vectors and signal
fits = {k: joint(D, C, cols, (D.grp == k).values) for k in SETS}
fits["all"] = joint(D0, C0, cols, np.ones(len(D0), bool))
tab, sig, vec, mass = [], [], {}, {}
for k, F in fits.items():
    O = F.table(3).assign(cls=cols, set=k, n=F.n)
    O["type"] = O.cls.map(class_type)
    tab.append(O)
    v = F.run()
    mass[k], vec[k] = v[:, 0], v[:, 1]
    assert np.allclose(vec[k], O.rel, rtol=1e-4, atol=1e-8)
    null = lh.sim_null(F, 1, NSIM, np.random.default_rng(11), lambda u: u @ u)
    s2 = vec[k] @ vec[k]
    sig.append(dict(set=k, n=F.n, n_sig=int((O.q < 0.05).sum()), norm2=s2,
                    ratio_to_null_median=s2 / np.median(null),
                    p_signal=(1 + (null >= s2).sum()) / (1 + NSIM),
                    r_mass_maturity_traits=r_(F.T[:, 0], F.T[:, 1])))
    top = O.sort_values("p").head(3)
    print("%-12s n %3d  q<0.05 %2d  |v|2 %.1fx null, p %.4f | %s"
          % (k, F.n, sig[-1]["n_sig"], sig[-1]["ratio_to_null_median"], sig[-1]["p_signal"],
             "; ".join("%s %.2fx" % (c, 2 ** l) for c, l in zip(top.cls, top.log2fc))), flush=True)
pd.concat(tab)[["set", "n", "cls", "type", "mean_share", "lam", "b", "se", "rel", "rel_se",
                "log2fc", "p", "q"]].to_csv(cfg.out("maturity_by_class.csv"), index=False)
pd.DataFrame(sig).to_csv(cfg.out("maturity_signal.csv"), index=False)
rows = [dict(a=a + " maturity", b=b + " maturity", r=r_(vec[a], vec[b]))
        for i, a in enumerate(fits) for b in list(fits)[i + 1:]]
rows += [dict(a=a + " maturity", b=b + " mass", r=r_(vec[a], mass[b])) for a in SETS for b in fits]
pd.DataFrame(rows).to_csv(cfg.out("maturity_vector_correlations.csv"), index=False)
print("maturity vectors: " + "; ".join("%s vs %s %+.2f" % (x["a"].split()[0], x["b"].split()[0], x["r"])
                                       for x in rows[:6]))

# ---------------------------------------------------------------- 4 rank-1 test
PHI = np.linspace(0, np.pi, 1441)[:-1]
ANG = np.vstack([np.cos(PHI), np.sin(PHI)])


def prep(F):
    out = []
    for j, Lc in enumerate(F.L):
        Q, _ = np.linalg.qr(F.Bw[j])
        Tw = solve_triangular(Lc, F.T, lower=True)
        Mt = Tw - Q @ (Q.T @ Tw)                    # traits with intercept and theta projected out
        out.append((Lc, Q, Mt, np.linalg.inv(Mt.T @ Mt)))
    return out


def stat(P, Yw):
    """Loss of fit from forcing rank 1, minimized over the angle; also the angle, the
    unconstrained trait coefficients and the whitened residuals."""
    n, K = Yw.shape
    T_phi, bt, Rw = np.zeros(ANG.shape[1]), np.empty((K, 2)), np.empty_like(Yw)
    for j, (Lc, Q, Mt, Si) in enumerate(P):
        ry = Yw[:, j] - Q @ (Q.T @ Yw[:, j])
        g = Mt.T @ ry
        bt[j] = Si @ g
        Rw[:, j] = ry - Mt @ bt[j]
        S = np.linalg.inv(Si)
        T_phi += (g @ Si @ g - (g @ ANG) ** 2 / np.einsum("ig,ik,kg->g", ANG, S, ANG)) \
            / (Rw[:, j] @ Rw[:, j] / (n - 4))
    k = np.argmin(T_phi)
    return T_phi[k], PHI[k], bt, Rw


def fitted(F, P, z=None, mat=None):
    """Whitened fitted values: full model, the one-index model (trait z), or the full
    model with the maturity coefficients replaced by `mat`."""
    out = np.empty((F.n, len(P)))
    for j, (Lc, Q, Mt, Si) in enumerate(P):
        Xw = np.column_stack([F.Bw[j], solve_triangular(Lc, F.T if z is None else z, lower=True)])
        b = np.linalg.lstsq(Xw, F.Yw[j], rcond=None)[0]
        if mat is not None:
            b[3] = mat[j]
        out[:, j] = Xw @ b
    return out


def rank1(F, label, alt=None):
    rng = np.random.default_rng(5)
    P, Yw, df = prep(F), np.column_stack(F.Yw), F.n - 4
    T0, phi0, bt, Rw = stat(P, Yw)
    noise = lambda: rng.standard_normal((F.n, F.n)) @ Rw / np.sqrt(df)     # noqa: E731
    f0 = fitted(F, P, z=F.T @ np.array([np.cos(phi0), np.sin(phi0)]))
    TB = np.array([stat(P, f0 + noise())[0] for _ in range(NB)])
    vmass, vmat = bt[:, 0] / F.mu, bt[:, 1] / F.mu
    power = np.nan
    if alt is not None:                      # power if maturity pointed along `alt` at its own size
        fa = fitted(F, P, mat=alt / np.linalg.norm(alt) * np.linalg.norm(vmat) * F.mu)
        crit = np.quantile(TB, 0.95)
        power = np.mean([stat(P, fa + noise())[0] > crit for _ in range(min(NB, 1000))])
    sdm, sdf = F.T[:, 0].std(), F.T[:, 1].std()
    row = dict(set=label, n=F.n, K=Yw.shape[1], r_traits=r_(F.T[:, 0], F.T[:, 1]),
               r_vectors=r_(vmat, vmass), T=T0, null_median=np.median(TB),
               p=(1 + (TB >= T0).sum()) / (1 + NB), index_c=np.tan(phi0),
               index_c_sd_units=np.tan(phi0) * sdf / sdm, power_vs_mammal_direction=power)
    print("  rank-1 %-22s n %3d  T %.1f (null median %.1f)  p %.4f  index lm + %.2f lf  power %s"
          % (label, F.n, T0, row["null_median"], row["p"], row["index_c"],
             "%.2f" % power if alt is not None else "-"), flush=True)
    return row, vmat


rows = []
for name, kw in (("52 classes", {}), ("5 types", dict(types=True))):
    Dk, ck, Ck = complete(True, **kw)
    D0k, _, C0k = complete(False, **kw)
    r, vm = rank1(joint(Dk, Ck, ck, (Dk.grp == "Mammalia").values), "Mammalia " + name)
    rows.append(r)
    rows.append(rank1(joint(Dk, Ck, ck, (Dk.grp == "Aves").values), "Aves " + name, alt=vm)[0])
    rows.append(rank1(joint(D0k, C0k, ck, np.ones(len(D0k), bool)), "all " + name)[0])
pd.DataFrame(rows).to_csv(cfg.out("maturity_rank1.csv"), index=False)

# ---------------------------------------------------------------- 5 fish T[C>A]G / T[C>A]A
P = io.panel().set_index("biosample").reindex(D.biosample)
D["q_n50_pri"] = np.log10(P.contig_n50_pri.values)
D["q_n50_alt"] = np.log10(P.contig_n50_alt.values)
D["q_span"] = (P.assembly_span_alt / P.assembly_span_pri).values
D["q_hifi"] = (P.hifi.astype(str).str.lower().isin(["true", "1", "1.0"])).astype(float).values
Y = {"T[C>A]G": D["T[C>A]G"].values, "T[C>A]A": D["T[C>A]A"].values}
Y["both"] = Y["T[C>A]G"] + Y["T[C>A]A"]
fish = (D.grp == "Actinopteri").values


def effect(y, ii, extra=()):
    X = np.column_stack([np.ones(len(ii)), D.log10_theta.values[ii], D.lm.values[ii], D.lf.values[ii]]
                        + [D[e].values[ii] for e in extra])
    X = X[:, [0] + [k for k in range(1, X.shape[1]) if X[:, k].std() > 0]]
    f = lh.gls(y[ii], X, C[np.ix_(ii, ii)])
    return f.b[3] / y[ii].mean(), f.se[3] / y[ii].mean(), f.p[3]


rows = []


def add(check, m, extra=(), which=("T[C>A]G", "T[C>A]A", "both")):
    ok = m & (np.all(np.isfinite(D[list(extra)].values), axis=1) if extra else True)
    ii = np.where(ok)[0]
    for w in which:
        e, s, p = effect(Y[w], ii, extra)
        rows.append(dict(check=check, n=len(ii), response=w, maturity_sd=D.lf.values[ii].std(),
                         rel_effect=e, se=s, p=p))


add("fish, joint model", fish)
add("+ contig N50 (primary, alternate) + span ratio", fish, ("q_n50_pri", "q_n50_alt", "q_span"))
add("+ contig N50s + span ratio + HiFi", fish, ("q_n50_pri", "q_n50_alt", "q_span", "q_hifi"))
add("HiFi assemblies only", fish & (D.q_hifi.values == 1))
add("non-HiFi or unrecorded only", fish & (D.q_hifi.values == 0))
oc = D[fish].order.value_counts()
for o, n in oc.items():
    if n >= 8:
        add("within " + o, fish & (D.order == o).values, which=("both",))
for o, n in oc.items():
    if n >= 3:
        add("fish without " + o, fish & (D.order != o).values, which=("both",))
Fq = pd.DataFrame(rows)
Fq.to_csv(cfg.out("maturity_fish_checks.csv"), index=False)
print(Fq[Fq.response == "both"].head(9).round(4).to_string(index=False))

# ---------------------------------------------------------------- 6 birds within orders
birds = (D.grp == "Aves").values
cpg = D[[c for c in cols if class_type(c) == "CpG"]].sum(axis=1).values
rows = []
for o, n in D[birds].order.value_counts().items():
    if n < 8:
        continue
    ii, oo = birds & (D.order == o).values, birds & (D.order != o).values
    vi, vo = (np.array([effect(D[c].values, np.where(m)[0])[0] for c in cols]) for m in (ii, oo))
    e, s, p = effect(cpg, np.where(ii)[0])
    eo, so, po = effect(cpg, np.where(oo)[0])
    rows.append(dict(order=o, n=n, maturity_sd=D.lf.values[ii].std(), r_vector_vs_other_birds=r_(vi, vo),
                     cpg_effect=e, cpg_se=s, cpg_p=p, cpg_effect_other_birds=eo, cpg_se_other=so, cpg_p_other=po))
B = pd.DataFrame(rows)
B.to_csv(cfg.out("maturity_bird_orders.csv"), index=False)
print(B.round(3).to_string(index=False))
