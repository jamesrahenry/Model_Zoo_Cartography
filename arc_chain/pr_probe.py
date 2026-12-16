"""Participation ratio of the pre-activation covariance per layer under N(0,I) input (Davis's 'activation collapse'), grid-4 nets vs their own inits,
vs the chain's relative error and coherent slope at the last layer."""
import glob, json, os, importlib.util
import numpy as np, torch
from scipy.stats import spearmanr
torch.backends.cuda.matmul.allow_tf32 = False; dev = "cuda"; H = os.path.expanduser("~/rosetta_data")
sp = importlib.util.spec_from_file_location("tb", os.path.expanduser("~/Source/Rosetta_Program/Model_Zoo_Cartography/train/train_mlp_batched.py")); tb = importlib.util.module_from_spec(sp); sp.loader.exec_module(tb)
X = torch.randn(8192, 1024, device=dev, generator=torch.Generator(device=dev).manual_seed(11))
LAY = (2, 4, 8, 12, 15)
def pr_by_layer(Ws):
    h = X; out = {}
    for l, W in enumerate(Ws):
        z = h @ W; h = torch.relu(z)
        if l in LAY:
            zc = (z - z.mean(0)).double(); ev = torch.linalg.eigvalsh(zc.T @ zc / len(zc)).clamp(min=0); out[l] = float(ev.sum() ** 2 / (ev ** 2).sum())
    return out
rows = []
for wf in sorted(glob.glob(f"{H}/mzc_grid4/*/weights/*/net_*.npz")):
    run = os.path.basename(os.path.dirname(wf)); net = os.path.basename(wf)[:-4]; job = wf.split("/weights/")[0]
    meta = json.load(open(f"{job}/results/{run}/{net}.json")); seed = int(net.split("_")[1])
    z = np.load(wf); W = [torch.tensor(z[f"w{l}"], device=dev) for l in range(16)]
    L0, _ = tb.init_stacked(1024, 16, 10, [seed]); W0 = [L0[l][0].to(dev) for l in range(16)]
    P = np.load(f"{H}/mzc_grid4_chain/preds/pred_{run}_{net}.npy"); tr = np.load(f"{job}/results/{run}/{net}_truth.npz"); T = tr["mean"].astype(np.float64)[-1]; e = P[-1] - T
    rows.append(dict(steps=meta["steps"], wd=meta["wd"], pr=pr_by_layer(W), pr0=pr_by_layer(W0), slope=float((P[-1] @ e) / (P[-1] @ P[-1])), rel=float(((e ** 2).sum() - tr["se2"][-1].sum()) / (T ** 2).sum()),
                     nla=meta["lr"] * meta["wd"] * max(meta["steps"] - 250, 0), rho=float(np.mean([meta["decomposition"][l]["delta_rel"] for l in range(3, 15)]))))
cells = {}
for r in rows: cells.setdefault((r["steps"], r["wd"]), []).append(r)
print("PR of pre-activation covariance (N(0,I) input). init row first, then trained cells")
print("layers:                      " + "  ".join(f"L{l:<5d}" for l in LAY))
r0 = rows[0]["pr0"]; print("own init (He)                " + "  ".join(f"{np.mean([r['pr0'][l] for r in rows]):6.1f}" for l in LAY))
for k, v in sorted(cells.items()): print(f"steps {k[0]:5d} wd {k[1]:<6g}      " + "  ".join(f"{np.mean([r['pr'][l] for r in v]):6.1f}" for l in LAY) + f"   chain slope {np.mean([r['slope'] for r in v]):+.3f}  rel {np.mean([r['rel'] for r in v]):.1e}")
A = lambda f: [f(r) for r in rows]
print("\nper-net Spearman over 72 nets (PR at layer 15 / layer 8 vs chain quantities):")
for lay in (8, 15):
    pr = A(lambda r: r["pr"][lay]); print(f"  PR_L{lay}: vs -slope {spearmanr(pr, A(lambda r: -r['slope']))[0]:+.2f} | vs rel err {spearmanr(pr, A(lambda r: r['rel']))[0]:+.2f} | vs -ln alpha {spearmanr(pr, A(lambda r: r['nla']))[0]:+.2f} | vs rho {spearmanr(pr, A(lambda r: r['rho']))[0]:+.2f}")
json.dump(rows, open(f"{H}/i1/pr_probe.json", "w"))
