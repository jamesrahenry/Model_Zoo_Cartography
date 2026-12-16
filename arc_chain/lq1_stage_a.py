"""LQ1 Stage A (see prereg/LQ1_PREREG_LIVE_QUARTER.md, amendment 1): live-quarter statistics on the 72 grid-4 nets, CPU.
usage: python arc_chain/lq1_stage_a.py [--root ~/rosetta_data] [--n-init 4096] [--out arc_chain/results/lq1_stage_a.json]"""
import argparse, glob, json, os, importlib.util
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument("--root", default=os.path.expanduser("~/rosetta_data")); ap.add_argument("--n-init", type=int, default=4096)
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "lq1_stage_a.json")); a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location("tb", os.path.join(HERE, "..", "train", "train_mlp_batched.py")); tb = importlib.util.module_from_spec(sp); sp.loader.exec_module(tb)
torch.set_num_threads(4); K = 256

def live(T): return np.argsort(T)[-K:]
def dead(T): return float(np.mean(T < 0.1 * np.sqrt(np.mean(T ** 2))))
def jac(A, B): A, B = set(A.tolist()), set(B.tolist()); return len(A & B) / len(A | B)
def auc(score, member):
    r = np.argsort(np.argsort(score)) + 1.0; n1 = member.sum(); n0 = len(score) - n1
    return float((r[member].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def stats(Ts, Ws):
    S = [live(T) for T in Ts]; out = {"dead": [dead(T) for T in Ts], "J": [jac(S[l], S[l + 1]) for l in range(15)], "auc": []}
    for l in range(16):
        m = np.zeros(1024, bool); m[S[l]] = True; out["auc"].append(auc(np.linalg.norm(Ws[l], axis=0), m))
    return out
def init_means(seed):
    L0, _ = tb.init_stacked(1024, 16, 10, [seed]); W = [L0[l][0].float() for l in range(16)]
    g = torch.Generator().manual_seed(5); h = torch.randn(a.n_init, 1024, generator=g); Ts = []
    with torch.no_grad():
        for w in W: h = torch.relu(h @ w); Ts.append(h.double().mean(0).numpy())
    return Ts, [w.double().numpy() for w in W]

rows = []
for wf in sorted(glob.glob(f"{a.root}/mzc_grid4/*/weights/*/net_*.npz")):
    run = os.path.basename(os.path.dirname(wf)); net = os.path.basename(wf)[:-4]; job = wf.split("/weights/")[0]
    meta = json.load(open(f"{job}/results/{run}/{net}.json")); seed = int(net.split("_")[1])
    z = np.load(wf); W = [z[f"w{l}"].astype(np.float64) for l in range(16)]
    tr = np.load(f"{job}/results/{run}/{net}_truth.npz"); T = tr["mean"].astype(np.float64); se2 = tr["se2"].astype(np.float64)
    P = np.load(f"{a.root}/mzc_grid4_chain/preds/pred_{run}_{net}.npy").astype(np.float64)
    st = stats(list(T), W); e = (P - T) ** 2
    st["share"] = [float(e[l][live(T[l])].sum() / e[l].sum()) for l in range(16)]
    e2 = np.clip(e - se2, 0, None); st["share_noise_sub"] = [float(e2[l][live(T[l])].sum() / max(e2[l].sum(), 1e-300)) for l in range(16)]
    Ti, Wi = init_means(seed); si = stats(Ti, Wi)
    rows.append(dict(run=run, net=net, steps=meta["steps"], wd=meta["wd"], trained=st, init=si)); print(run, net, flush=True)
json.dump(rows, open(a.out, "w"))
tr = lambda f: np.array([f(r["trained"]) for r in rows]); ini = lambda f: np.array([f(r["init"]) for r in rows])
mid = slice(3, 15)
v = {
 "LQ1_trained_frac_dead15>=0.5": float(np.mean(tr(lambda s: s["dead"][15]) >= 0.5)), "LQ1_init_max_dead15": float(ini(lambda s: s["dead"][15]).max()),
 "LQ2_frac_share15>=0.9": float(np.mean(tr(lambda s: s["share"][15]) >= 0.9)), "LQ2_median_share15": float(np.median(tr(lambda s: s["share"][15]))),
 "LQ2_noise_sub_median_share15": float(np.median(tr(lambda s: s["share_noise_sub"][15]))),
 "LQ3_trained_median_J": float(np.median(tr(lambda s: np.median(s["J"][3:15])))), "LQ3_init_median_J": float(np.median(ini(lambda s: np.median(s["J"][3:15])))),
 "LQ4_trained_median_auc": float(np.median(tr(lambda s: np.median(s["auc"][3:15])))), "LQ4_init_median_auc": float(np.median(ini(lambda s: np.median(s["auc"][3:15])))),
 "n_nets": len(rows)}
v["verdicts"] = {"LQ1": bool(v["LQ1_trained_frac_dead15>=0.5"] >= 0.9 and v["LQ1_init_max_dead15"] <= 0.05), "LQ2": bool(v["LQ2_frac_share15>=0.9"] >= 0.8),
                 "LQ3": bool(v["LQ3_trained_median_J"] >= 0.3 and v["LQ3_init_median_J"] <= 0.2), "LQ4": bool(v["LQ4_trained_median_auc"] >= 0.7 and abs(v["LQ4_init_median_auc"] - 0.5) <= 0.05)}
cells = {}
for r in rows: cells.setdefault((r["steps"], r["wd"]), []).append(r)
v["cells"] = {f"{k[0]}/{k[1]}": dict(n=len(c), dead15=float(np.mean([x["trained"]["dead"][15] for x in c])), share15=float(np.mean([x["trained"]["share"][15] for x in c])),
              J=float(np.mean([np.median(x["trained"]["J"][3:15]) for x in c])), auc=float(np.mean([np.median(x["trained"]["auc"][3:15]) for x in c]))) for k, c in sorted(cells.items())}
json.dump(v, open(a.out.replace(".json", "_summary.json"), "w"), indent=1); print(json.dumps(v, indent=1))
