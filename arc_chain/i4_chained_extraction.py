"""I4: chained prefix/suffix-product subspaces for weights-only extraction (phase2/I4_PREREG_CHAINED_EXTRACTION.md).

Written 2026-10-29.  Part A (51 corpus nets with a stored init): capture of the true update's input subspace by (i) the chained subspaces and (ii) per-layer top singular subspaces.
Part B (the 64 dependent nets of I1): accuracy and fidelity curves of the rebuilt net.  usage: i4_chained_extraction.py OUT.json [--limit N]
"""
import argparse, glob, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.expanduser("~/Source/Rosetta_Program/Model_Zoo_Cartography/train"))
from gmm_task import make_gmm_task
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--limit", type=int); a = ap.parse_args()
H = os.path.expanduser("~/rosetta_data"); dev = "cuda"; torch.backends.cuda.matmul.allow_tf32 = False
KS = [0, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]; KS_ = 16; NS = 8192
_M0 = {}
def m0_for(nn):
    if nn not in _M0: _M0[nn] = float(torch.linalg.svdvals(torch.randn(nn, nn, device=dev, generator=torch.Generator(device=dev).manual_seed(5)) * (2.0 / nn) ** 0.5).median())
    return _M0[nn]

def chained(Ws, k):
    """V_l from prefix products, U_l from suffix products (float64, rescaled after every multiplication)."""
    D = len(Ws); Wd = [W.double() for W in Ws]; V, U = [], [None] * D
    P = None
    for l in range(D):
        P = Wd[l] if P is None else P @ Wd[l]; P = P / P.norm()
        V.append(torch.linalg.svd(P)[2][:k].T.float())
    S = None
    for l in reversed(range(D)):
        S = Wd[l] if S is None else Wd[l] @ S; S = S / S.norm()
        U[l] = torch.linalg.svd(S)[0][:, :k].float()
    return U, V

def per_layer(Ws, k):
    sv = [torch.linalg.svd(W) for W in Ws]; return [s[0][:, :k] for s in sv], [s[2][:k].T for s in sv]
def cap(Uh, Ut): return float((Uh.T @ Ut).pow(2).sum().item() / Ut.shape[1])

# ---------------- Part A: capture of the true update subspace
A = []
for wf in sorted(glob.glob(os.path.expanduser("~/Source/Rosetta_Program/Model_Zoo_Cartography/corpus/p2_w1024_d16_*/net_*.npz"))):
    z = np.load(wf)
    if "init_w0" not in z.files: continue
    W = [torch.tensor(z[f"w{l}"], device=dev) for l in range(16)]; W0 = [torch.tensor(z[f"init_w{l}"], device=dev) for l in range(16)]
    al = [float((x.double() * y.double()).sum() / (y.double() ** 2).sum()) for x, y in zip(W, W0)]; De = [W[l] - al[l] * W0[l] for l in range(16)]
    sD = [torch.linalg.svd(Dl) for Dl in De]; UD = [t[0][:, :KS_] for t in sD]; VD = [t[2][:KS_].T for t in sD]
    Uc, Vc = chained(W, KS_); Up, Vp = per_layer(W, KS_)
    L = range(3, 15)
    A.append(dict(run=os.path.basename(os.path.dirname(wf)), net=os.path.basename(wf)[:-4], alpha8=al[8],
                  cap_chain_in=float(np.mean([cap(Uc[l], UD[l]) for l in L])), cap_chain_out=float(np.mean([cap(Vc[l], VD[l]) for l in L])),
                  cap_layer_in=float(np.mean([cap(Up[l], UD[l]) for l in L])), cap_layer_out=float(np.mean([cap(Vp[l], VD[l]) for l in L]))))
    if a.limit and len(A) >= a.limit: break
print("part A nets", len(A), flush=True)

# ---------------- Part B
i1 = {(r["grid"], r["run"], r["net"]): r for r in json.load(open(f"{H}/i1/i1_results.json"))}
i3 = {(r["grid"], r["run"], r["net"]): r for r in json.load(open(f"{H}/i1/i3_results.json"))}
keys = [k for k, r in i1.items() if r["rer_init"] < 0.5 * r["full_init"] and r["k_init"] is not None]
if a.limit: keys = keys[: a.limit]
B = []
for d, run, net in keys:
    r1 = i1[(d, run, net)]; wf = glob.glob(f"{H}/{d}/*/weights/{run}/{net}.npz")
    if not wf: continue
    z = np.load(wf[0]); D = r1["D"]; n = r1["n"]; C = r1["C"]; seed = int(net.split("_")[1])
    W = [torch.tensor(z[f"w{l}"], device=dev) for l in range(D)]; head = torch.tensor(z["head_w"], device=dev)
    task = make_gmm_task(dim=n, n_classes=C, separation=3.0, seed=0); x, y = task.sample(20000, np.random.default_rng(seed + 1_500_000))
    x = torch.tensor(x, device=dev); y = torch.tensor(y, device=dev)
    X = torch.randn(NS, n, device=dev, generator=torch.Generator(device=dev).manual_seed(1234))
    def fwd(layers, inp):
        h = inp
        for Wl in layers: h = torch.relu(h @ Wl)
        return h
    acc = lambda layers: float(((fwd(layers, x) @ head).argmax(1) == y).float().mean())
    m = fwd(W, X).mean(0).double(); den = float((m ** 2).sum()); eps = lambda layers: float(((fwd(layers, X).mean(0).double() - m) ** 2).sum() / den)
    g = torch.Generator(device=dev); g.manual_seed(99); Wn = [torch.randn(n, n, device=dev, generator=g) * (2.0 / n) ** 0.5 for _ in range(D)]
    M0 = m0_for(n); ahat = [float(torch.linalg.svdvals(Wl).median()) / M0 for Wl in W]
    Uc, Vc = chained(W, n)       # full bases; use first k columns (singular vectors are ordered)
    def build(l, k):
        U, V = Uc[l][:, :k], Vc[l][:, :k]
        K = U @ (U.T @ W[l]) + (W[l] @ V) @ V.T - U @ ((U.T @ W[l] @ V) @ V.T)
        rest = Wn[l] - U @ (U.T @ Wn[l]) - (Wn[l] @ V) @ V.T + U @ ((U.T @ Wn[l] @ V) @ V.T)
        return K + ahat[l] * rest
    full = acc(W); ks = [k for k in KS if k <= n]; accs, epss = {}, {}
    for k in ks:
        layers = [build(l, k) for l in range(D)]; accs[str(k)] = acc(layers); epss[str(k)] = eps(layers)
    kn = lambda c, thr, cmp: next((k for k in KS if str(k) in c and cmp(c[str(k)], thr)), None)
    k_chain = kn(accs, 0.95 * full, lambda v, t: v >= t)
    B.append(dict(grid=d, run=run, net=net, alpha8=r1["alpha8"], k_init=r1["k_init"], k_I1=r1["k_free"], k_chain=k_chain, acc=accs, eps=epss,
                  eps_chain=i3.get((d, run, net), {}).get("eps_chain")))
    if len(B) % 10 == 1: print(f"{len(B)}/{len(keys)} {d} {run[-26:]} a8 {r1['alpha8']:.2f} k_init {r1['k_init']} k_I1 {r1['k_free']} k_chain {k_chain}", flush=True)
    if len(B) % 10 == 0: json.dump(dict(A=A, B=B), open(a.out + ".partial", "w"))
json.dump(dict(A=A, B=B), open(a.out, "w"))

# ---------------- statistics
P = {}
hi = [r for r in A if r["alpha8"] >= 0.95]
medc = lambda S, key: float(np.median([r[key] for r in S])) if S else None
P["E1"] = dict(n_undecayed=len(hi), median_cap_chain=medc(hi, "cap_chain_in"), median_cap_layer=medc(hi, "cap_layer_in"), evaluable=len(hi) >= 6)
P["E1"]["passed"] = bool(len(hi) >= 6 and P["E1"]["median_cap_chain"] >= 0.6 and P["E1"]["median_cap_chain"] - P["E1"]["median_cap_layer"] >= 0.15)
succ = lambda r: r["k_chain"] is not None and r["k_chain"] <= max(2 * r["k_init"], 32)
rate = lambda S: float(np.mean([succ(r) for r in S])) if S else None
P["E2"] = dict(n=len(B), success_rate=rate(B), evaluable=len(B) >= 6, passed=bool(len(B) >= 6 and rate(B) >= 0.30))
cb = [r for r in B if r["eps_chain"] is not None]
reach = [any(r["eps"][k] <= r["eps_chain"] for k in r["eps"] if int(k) < 1024) for r in cb]
P["E3"] = dict(n=len(cb), share_reaching=float(np.mean(reach)) if reach else None, evaluable=len(cb) >= 6, passed=bool(len(cb) >= 6 and np.mean(reach) >= 0.30))
und = [r for r in B if r["alpha8"] >= 0.95]
P["E4"] = dict(n=len(und), success_rate=rate(und), evaluable=len(und) >= 6, passed=bool(len(und) >= 6 and rate(und) >= 0.20))
print("\nFAILED FIRST:", [k for k, v in P.items() if not v["passed"]] or "none", "| PASSED:", [k for k, v in P.items() if v["passed"]] or "none")
for k, v in P.items(): print(k, json.dumps(v))
print("capture (all corpus nets): chain in/out %.2f/%.2f, per-layer in/out %.2f/%.2f" % tuple(np.mean([r[k] for r in A]) for k in ("cap_chain_in", "cap_chain_out", "cap_layer_in", "cap_layer_out")))
json.dump(P, open(a.out.replace(".json", "_summary.json"), "w"), indent=1)
