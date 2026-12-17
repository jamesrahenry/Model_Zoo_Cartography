"""LQ1 Stage B analysis (LQ5, LQ6): per-neuron stats from the H200 job (units/<run>__<net>/stats.npz; stats[cond, stat, layer, neuron],
cond = trained-noise, trained-task, init-noise, init-task; stat = mean, second moment, active fraction), plus local chain preds/meta.
usage: python arc_chain/lq1_stage_b_analysis.py UNITS_DIR [--root ~/rosetta_data] [--out arc_chain/results/lq1_stage_b_summary.json]"""
import argparse, glob, json, os
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("units"); ap.add_argument("--root", default=os.path.expanduser("~/rosetta_data"))
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "lq1_stage_b_summary.json")); a = ap.parse_args()
K = 256
live = lambda T: np.argsort(T)[-K:]
dead = lambda T: float(np.mean(T < 0.1 * np.sqrt(np.mean(T ** 2))))
jac = lambda A, B: len(set(A.tolist()) & set(B.tolist())) / len(set(A.tolist()) | set(B.tolist()))
rows = []
for ud in sorted(glob.glob(f"{a.units}/**/units/*", recursive=True)):
    if not os.path.exists(f"{ud}/DONE"): continue
    uid = os.path.basename(ud); run, net = uid.split("__")
    S = np.load(f"{ud}/stats.npz")["stats"]; Tn, Tt, In, It = S[0, 0], S[1, 0], S[2, 0], S[3, 0]       # means, [layer, neuron]
    meta = json.load(open(glob.glob(f"{a.root}/mzc_grid4/*/results/{run}/{net}.json")[0]))
    P = np.load(f"{a.root}/mzc_grid4_chain/preds/pred_{run}_{net}.npy").astype(np.float64)
    e = (P[15] - Tn[15]) ** 2; sh = float(e[live(Tn[15])].sum() / e.sum())
    rows.append(dict(run=run, net=net, steps=meta["steps"], wd=meta["wd"],
        lq5=len(set(live(Tn[15]).tolist()) & set(live(Tt[15]).tolist())) / K,
        dead15_noise=dead(Tn[15]), dead15_task=dead(Tt[15]), dead15_init_noise=dead(In[15]), dead15_init_task=dead(It[15]),
        share15=sh, J=float(np.median([jac(live(Tn[l]), live(Tn[l + 1])) for l in range(3, 15)])), J_init=float(np.median([jac(live(In[l]), live(In[l + 1])) for l in range(3, 15)])),
        act15=float(S[0, 2, 15].mean()), act15_init=float(S[2, 2, 15].mean())))
g = lambda k: np.array([r[k] for r in rows])
v = {"n_nets": len(rows), "LQ5_median_overlap_task_vs_noise_L15": float(np.median(g("lq5"))), "LQ5_min": float(g("lq5").min()),
 "LQ6_LQ1_trained_frac_dead15>=0.5": float(np.mean(g("dead15_noise") >= 0.5)), "LQ6_LQ1_init_dead15_range": [float(g("dead15_init_noise").min()), float(g("dead15_init_noise").max())],
 "LQ6_LQ2_frac_share15>=0.9": float(np.mean(g("share15") >= 0.9)), "LQ6_LQ2_median_share15": float(np.median(g("share15"))),
 "LQ6_LQ3_trained_median_J": float(np.median(g("J"))), "LQ6_LQ3_init_median_J": float(np.median(g("J_init"))),
 "dead15_trained_task_median": float(np.median(g("dead15_task"))), "dead15_trained_noise_median": float(np.median(g("dead15_noise"))),
 "dead15_init_task_median": float(np.median(g("dead15_init_task"))), "dead15_init_noise_median": float(np.median(g("dead15_init_noise"))),
 "active_frac_L15_trained_mean": float(g("act15").mean()), "active_frac_L15_init_mean": float(g("act15_init").mean())}
v["verdicts"] = {"LQ5": bool(v["LQ5_median_overlap_task_vs_noise_L15"] >= 0.7),
 "LQ6_LQ1_same_verdict_as_StageA(fail)": bool(not (v["LQ6_LQ1_trained_frac_dead15>=0.5"] >= 0.9 and v["LQ6_LQ1_init_dead15_range"][1] <= 0.05)),
 "LQ6_LQ2_same_verdict_as_StageA(fail)": bool(v["LQ6_LQ2_frac_share15>=0.9"] < 0.8), "LQ6_LQ3_same_verdict_as_StageA(fail)": bool(not (v["LQ6_LQ3_trained_median_J"] >= 0.3 and v["LQ6_LQ3_init_median_J"] <= 0.2))}
cells = {}
for r in rows: cells.setdefault((r["steps"], r["wd"]), []).append(r)
v["cells"] = {f"{k[0]}/{k[1]}": {m: round(float(np.mean([x[m] for x in c])), 3) for m in ("lq5", "dead15_noise", "dead15_task", "share15", "J")} | {"n": len(c)} for k, c in sorted(cells.items())}
json.dump(v, open(a.out, "w"), indent=1); json.dump(rows, open(a.out.replace("_summary", ""), "w")); print(json.dumps(v, indent=1))
