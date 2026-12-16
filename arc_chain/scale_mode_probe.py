"""Own-code probe of the 'scale mode' idea: V_l = Var(|h_l|^2) / E(|h_l|^2)^2 over N(0,I) inputs, per layer, for grid-4 nets and their inits,
vs the chain's coherent shortfall slope a (e = a*pred) and relative error at the last layer."""
import glob, json, os, sys, importlib.util
import numpy as np, torch
from scipy.stats import spearmanr
torch.backends.cuda.matmul.allow_tf32 = False; dev = "cuda"
H = os.path.expanduser("~/rosetta_data")
sp = importlib.util.spec_from_file_location("tb", os.path.expanduser("~/Source/Rosetta_Program/Model_Zoo_Cartography/train/train_mlp_batched.py"))
tb = importlib.util.module_from_spec(sp); sp.loader.exec_module(tb)
X = torch.randn(8192, 1024, device=dev, generator=torch.Generator(device=dev).manual_seed(11))
def V_by_layer(Ws):
    h = X; out = []
    for W in Ws:
        h = torch.relu(h @ W); q = (h.double() ** 2).sum(1); out.append(float(q.var() / q.mean() ** 2))
    return out
rows = []
for wf in sorted(glob.glob(f"{H}/mzc_grid4/*/weights/*/net_*.npz")):
    run = os.path.basename(os.path.dirname(wf)); net = os.path.basename(wf)[:-4]; job = wf.split("/weights/")[0]
    meta = json.load(open(f"{job}/results/{run}/{net}.json")); seed = int(net.split("_")[1])
    z = np.load(wf); W = [torch.tensor(z[f"w{l}"], device=dev) for l in range(16)]
    L0, _ = tb.init_stacked(1024, 16, 10, [seed]); W0 = [L0[l][0].to(dev) for l in range(16)]
    P = np.load(f"{H}/mzc_grid4_chain/preds/pred_{run}_{net}.npy"); tr = np.load(f"{job}/results/{run}/{net}_truth.npz")
    T = tr["mean"].astype(np.float64)[-1]; e = P[-1] - T
    Vt = V_by_layer(W); V0 = V_by_layer(W0)
    rows.append(dict(steps=meta["steps"], wd=meta["wd"], V_L=Vt[-1], V_mid=Vt[8], V_L_init=V0[-1], slope=float((P[-1] @ e) / (P[-1] @ P[-1])),
                     rel=float(((e ** 2).sum() - tr["se2"][-1].sum()) / (T ** 2).sum()), nla=meta["lr"] * meta["wd"] * max(meta["steps"] - 250, 0), rho=float(np.mean([meta["decomposition"][l]["delta_rel"] for l in range(3, 15)]))))
cells = {}
for r in rows: cells.setdefault((r["steps"], r["wd"]), []).append(r)
print("cell (steps, wd)       V_L trained   V_L own init   chain slope a   chain rel err")
for k, v in sorted(cells.items()):
    print(f"  {k[0]:6d} {k[1]:6g}     {np.mean([x['V_L'] for x in v]):9.4f}     {np.mean([x['V_L_init'] for x in v]):9.4f}     {np.mean([x['slope'] for x in v]):+.3f}        {np.mean([x['rel'] for x in v]):.2e}")
A = lambda key: [r[key] for r in rows]
print("\nper-net Spearman over 72 nets:")
for name, key in (("V_L vs -slope (shortfall)", "V_L"), ("V_mid vs -slope", "V_mid"), ("-ln alpha vs -slope", "nla"), ("rho vs -slope", "rho")):
    print(f"  {name:28s} {spearmanr(A(key), [-s for s in A('slope')])[0]:+.2f}")
print("  V_L vs rel err               %+.2f" % spearmanr(A("V_L"), A("rel"))[0]); print("  V_L vs -ln alpha             %+.2f" % spearmanr(A("V_L"), A("nla"))[0]); print("  V_L vs rho                   %+.2f" % spearmanr(A("V_L"), A("rho"))[0])
json.dump(rows, open(os.path.expanduser("~/rosetta_data/i1/scale_mode_probe.json"), "w"))
