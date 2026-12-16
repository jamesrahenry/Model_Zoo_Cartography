"""M1 analysis (phase2/M1_PREREG_MARIUS_ON_TRAINED.md): Marius Binner's public estimator vs our frozen chain on grid-4 nets and public random nets.
usage: marius_m1_analysis.py [--out results.json]"""
import argparse, glob, json, os
import numpy as np
from scipy.stats import spearmanr
ap = argparse.ArgumentParser(); ap.add_argument("--out"); a = ap.parse_args()
H = os.path.expanduser("~/rosetta_data"); PD = f"{H}/marius_grid4"
def metrics(P, T, se2):
    m = P[-1].astype(np.float64); e = m - T[-1]; fin = bool(np.isfinite(P).all())
    if not fin: return dict(finite=False)
    return dict(finite=True, rel=float(((e ** 2).sum() - se2[-1].sum()) / (T[-1] ** 2).sum()), slope=float((m @ e) / (m @ m)), align=float((e @ m) ** 2 / ((m @ m) * (e @ e))))
ctrl = []
for i in range(4):
    pf = f"{PD}/preds/pred_he{i}.npy"
    if os.path.exists(pf): t = np.load(f"{PD}/he{i}_truth.npz"); ctrl.append(metrics(np.load(pf), t["mean"].astype(np.float64), t["se2"].astype(np.float64)))
cells = {}
for pf in sorted(glob.glob(f"{PD}/preds/pred_grid_*_c10_net_*.npy")):
    run, net = os.path.basename(pf)[5:-4].rsplit("_net_", 1); net = "net_" + net
    jd = glob.glob(f"{H}/mzc_grid4/*/results/{run}/{net}.json")
    if not jd: continue
    job = jd[0].split("/results/")[0]; meta = json.load(open(jd[0])); t = np.load(f"{job}/results/{run}/{net}_truth.npz")
    T, se2 = t["mean"].astype(np.float64), t["se2"].astype(np.float64)
    his = metrics(np.load(pf), T, se2); ours = metrics(np.load(f"{H}/mzc_grid4_chain/preds/pred_{run}_{net}.npy"), T, se2)
    nla = meta["lr"] * meta["wd"] * max(meta["steps"] - 250, 0)
    cells.setdefault((meta["steps"], meta["wd"], round(nla, 3)), []).append((his, ours))
mean = lambda xs: float(np.mean(xs)) if xs else None
out = dict(controls=ctrl, cells={})
for k, v in sorted(cells.items()):
    h = [x[0] for x in v if x[0]["finite"]]; o = [x[1] for x in v if x[1]["finite"]]
    out["cells"][f"steps={k[0]},wd={k[1]}"] = dict(n=len(v), his_finite=len(h), nla=k[2], his_rel=mean([x["rel"] for x in h]), our_rel=mean([x["rel"] for x in o]),
        ratio=(mean([x["rel"] for x in h]) / mean([x["rel"] for x in o])) if h and o else None, his_abs_slope=mean([abs(x["slope"]) for x in h]), our_abs_slope=mean([abs(x["slope"]) for x in o]),
        frac_align_ge_0p5=mean([x["align"] >= 0.5 for x in h]), nonfinite_frac=1 - len(h) / len(v))
C = out["cells"]
M = {}
M["M1"] = dict(n=len(ctrl), rel=[c.get("rel") for c in ctrl], align=[c.get("align") for c in ctrl], passed=bool(len(ctrl) == 4 and all(c["finite"] and c["rel"] <= 3e-8 and c["align"] <= 0.1 for c in ctrl)))
hi = {k: v for k, v in C.items() if abs(v["nla"] - 1.77) < 0.2 and v["nla"] > 0}
M["M2"] = dict(cells={k: v["ratio"] for k, v in hi.items()}, passed=bool(len(hi) == 3 and all(v["ratio"] is not None and v["ratio"] >= 10 for v in hi.values())))
M["M3"] = dict(cells={k: v["frac_align_ge_0p5"] for k, v in hi.items()}, passed=bool(len(hi) == 3 and all(v["frac_align_ge_0p5"] is not None and v["frac_align_ge_0p5"] >= 0.9 for v in hi.values())))
ok = [v for v in C.values() if v["his_finite"] >= 3]
rho = float(spearmanr([v["nla"] for v in ok], [v["his_abs_slope"] for v in ok])[0]) if len(ok) >= 4 else None
M["M4"] = dict(n_cells=len(ok), spearman=rho, passed=bool(len(ok) == 9 and rho is not None and rho >= 0.7))
M["M5"] = dict(max_nonfinite=max((v["nonfinite_frac"] for v in C.values()), default=None), passed=bool(C and all(v["nonfinite_frac"] <= 0.2 for v in C.values())))
out["M"] = M
print("cells with data:", len(C), "| controls:", len(ctrl)); print("FAILED FIRST:", [k for k, v in M.items() if not v["passed"]] or "none", "| PASSED:", [k for k, v in M.items() if v["passed"]] or "none")
for k, v in C.items(): print(f"  {k:22s} n={v['n']} finite={v['his_finite']} -ln a={v['nla']:.2f} his_rel={v['his_rel']} our_rel={v['our_rel']} ratio={v['ratio']} |a| his {v['his_abs_slope']} ours {v['our_abs_slope']}")
for k, v in M.items(): print(k, json.dumps(v))
if a.out: json.dump(out, open(a.out, "w"), indent=1)
