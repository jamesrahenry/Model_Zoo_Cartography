"""AL1 (prereg/AL1_PREREG_HTSR_SETOL_ALPHA.md): HTSR alpha / alpha-hat and the SETOL ERG gap on the 72 grid-4 nets and their inits. CPU.
usage: python arc_chain/al1_htsr_setol.py [--root ~/rosetta_data] [--out arc_chain/results/al1_htsr_setol.json]"""
import argparse, glob, json, os, sys, importlib.util
import numpy as np, torch
from scipy.stats import spearmanr, rankdata
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."), ); sys.path.insert(0, os.path.join(HERE, "..", "train"))
ap = argparse.ArgumentParser(); ap.add_argument("--root", default=os.path.expanduser("~/rosetta_data")); ap.add_argument("--out", default=os.path.join(HERE, "results", "al1_htsr_setol.json")); a = ap.parse_args()
import train_mlp_batched as tb
from mzc_toolkit.spectral import triage
N = 1024; LAYERS = range(2, 15); torch.set_num_threads(4)

def esd(W): return np.sort(np.linalg.eigvalsh(W.T @ W / N))[::-1]
def fit_alpha(lam):
    best = None
    for n in range(10, 513, 2):
        xmin = lam[n - 1]; t = lam[:n]; al = 1 + n / np.sum(np.log(t / xmin))
        if not np.isfinite(al): continue
        ts = t[::-1]; emp = np.arange(1, n + 1) / n; mod = 1 - (ts / xmin) ** (1 - al)       # model CDF of the tail
        ks = float(np.max(np.abs(emp - mod)))
        if best is None or ks < best[0]: best = (ks, al, xmin, n)
    return best
def layer_metrics(W):
    lam = esd(W.astype(np.float64)); ks, al, xmin, n = fit_alpha(lam)
    cs = np.cumsum(np.log(lam)); k = int(np.argmax(cs <= 0)) if np.any(cs <= 0) else len(lam) - 1; lerg = lam[k]
    return dict(alpha=float(al), xmin=float(xmin), n_tail=int(n), ks=ks, ahat_htsr=float(al * np.log10(lam[0])), lam_max=float(lam[0]), lam_erg=float(lerg), d_erg=float((xmin - lerg) / xmin))
def init_W(seed):
    L0, _ = tb.init_stacked(N, 16, 10, [seed]); return [L0[l][0].double().numpy() for l in range(16)]

rows = []
for wf in sorted(glob.glob(f"{a.root}/mzc_grid4/*/weights/*/net_*.npz")):
    run = os.path.basename(os.path.dirname(wf)); net = os.path.basename(wf)[:-4]; job = wf.split("/weights/")[0]
    meta = json.load(open(f"{job}/results/{run}/{net}.json")); seed = int(net.split("_")[1]); z = np.load(wf); W = [z[f"w{l}"].astype(np.float64) for l in range(16)]
    Wi = init_W(seed); tr = np.load(f"{job}/results/{run}/{net}_truth.npz"); T = tr["mean"].astype(np.float64)[-1]
    P = np.load(f"{a.root}/mzc_grid4_chain/preds/pred_{run}_{net}.npy").astype(np.float64)[-1]; e = P - T
    rows.append(dict(run=run, net=net, steps=meta["steps"], wd=meta["wd"], nla=meta["lr"] * meta["wd"] * max(meta["steps"] - 250, 0),
        rho=float(np.mean([meta["decomposition"][l]["delta_rel"] for l in range(3, 15)])), chain=triage(W)["chain_score"], slope=float((P @ e) / (P @ P)),
        trained={l: layer_metrics(W[l]) for l in LAYERS}, init={l: layer_metrics(Wi[l]) for l in LAYERS})); print(run, net, flush=True)
json.dump(rows, open(a.out, "w"))

med = lambda r, k, s: float(np.median([r[s][l][k] for l in LAYERS]))
A = np.array([med(r, "alpha", "trained") for r in rows]); AH = np.array([med(r, "ahat_htsr", "trained") for r in rows])
nla = np.array([r["nla"] for r in rows]); rho = np.array([r["rho"] for r in rows]); ch = np.array([r["chain"] for r in rows]); sl = np.array([r["slope"] for r in rows])
al_tr = np.array([r["trained"][l]["alpha"] for r in rows for l in LAYERS]); al_in = np.array([r["init"][l]["alpha"] for r in rows for l in LAYERS])
d_tr = np.array([r["trained"][l]["d_erg"] for r in rows for l in LAYERS])
def partial(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    res = lambda u: u - np.polyval(np.polyfit(rz, u, 1), rz); return float(np.corrcoef(res(rx), res(ry))[0, 1])
v = {"n_nets": len(rows),
 "AL1_init_frac_alpha>6": float(np.mean(al_in > 6)), "AL1_init_min_abs_median_dERG": float(min(abs(np.median([r["init"][l]["d_erg"] for l in LAYERS])) for r in rows)),
 "AL2_trained_frac_alpha_in_2_6": float(np.mean((al_tr > 2) & (al_tr < 6))), "AL2_trained_frac_alpha<=2": float(np.mean(al_tr <= 2)), "AL2_trained_frac_alpha>=6": float(np.mean(al_tr >= 6)),
 "AL3_spearman_alpha_vs_nla": float(spearmanr(A, nla)[0]), "AL4_spearman_alpha_vs_rho": float(spearmanr(A, rho)[0]), "AL5_spearman_alpha_vs_chain": float(spearmanr(A, ch)[0]),
 "AL6_spearman_dERG_vs_alpha": float(spearmanr(d_tr, al_tr)[0]), "AL6_frac_dERG>=0": float(np.mean(d_tr >= 0)),
 "AL7_partial_ahat_vs_slope_given_nla": partial(AH, sl, nla), "ref_spearman_nla_vs_neg_slope": float(spearmanr(nla, -sl)[0]),
 "median_alpha_trained": float(np.median(al_tr)), "median_alpha_init": float(np.median(al_in))}
v["verdicts"] = {"AL1": bool(v["AL1_init_frac_alpha>6"] >= 0.9 and v["AL1_init_min_abs_median_dERG"] > 0.1), "AL2": bool(v["AL2_trained_frac_alpha_in_2_6"] >= 0.6),
 "AL3": bool(v["AL3_spearman_alpha_vs_nla"] <= -0.5), "AL4": bool(v["AL4_spearman_alpha_vs_rho"] <= -0.5), "AL5": bool(v["AL5_spearman_alpha_vs_chain"] <= -0.4),
 "AL6": bool(v["AL6_spearman_dERG_vs_alpha"] >= 0.5 and v["AL6_frac_dERG>=0"] >= 0.7), "AL7": bool(abs(v["AL7_partial_ahat_vs_slope_given_nla"]) < 0.3)}
cells = {}
for r, x in zip(rows, A): cells.setdefault((r["steps"], r["wd"]), []).append((x, r))
v["cells"] = {f"{k[0]}/{k[1]}": dict(n=len(c), alpha=float(np.mean([x for x, _ in c])), ahat=float(np.mean([med(r, "ahat_htsr", "trained") for _, r in c])),
   d_erg=float(np.mean([med(r, "d_erg", "trained") for _, r in c])), alpha_init=float(np.mean([med(r, "alpha", "init") for _, r in c]))) for k, c in sorted(cells.items())}
json.dump(v, open(a.out.replace(".json", "_summary.json"), "w"), indent=1); print(json.dumps(v, indent=1))
