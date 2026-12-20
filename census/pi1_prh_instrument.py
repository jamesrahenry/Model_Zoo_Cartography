"""PI1 (arc_chain/prereg/PI1_PREREG_PRH_INSTRUMENT_ON_ZOO.md): PRH's instance-level agreement instrument (Rosetta_Compute rosetta_compute.geometry, imported read-only) on zoo twins.
Class means removed, k = 10 neighbour overlap, null = within-class row permutations; the permuted overlap uses a sparse neighbour-index form checked against geometry.layer_by_layer (--selftest).
usage: python census/pi1_prh_instrument.py --selftest | --out DIR [--n-perm 1000] [--n 1500] [--n-small 150]   *Written: 2026-12-19 UTC*"""
import argparse, itertools, json, os, subprocess, sys, tempfile, time
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true"); ap.add_argument("--out", default=""); ap.add_argument("--n-perm", type=int, default=1000); ap.add_argument("--n", type=int, default=1500)
ap.add_argument("--n-small", type=int, default=150); ap.add_argument("--rc", default=os.path.expanduser("~/Source/Rosetta_Compute")); ap.add_argument("--repo", default="james-ra-henry/MZC-Corpus"); ap.add_argument("--shapes", default="s256,s1024"); ap.add_argument("--only-chain", action="store_true"); a = ap.parse_args()
sys.path.insert(0, a.rc); from rosetta_compute import geometry as ge
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "train")); K = 10; MIDLO, MIDHI = 0.25, 0.75
def class_centre(A, y):
    X = A.copy()
    for c in np.unique(y): X[y == c] -= X[y == c].mean(0)
    return X
def nbr_layers(acts, y):
    out = []
    for A in acts:
        X = class_centre(A, y); G = X @ X.T; M = ge.knn_indicator(G, K); r, c = np.nonzero(M); out.append(c.reshape(len(A), K).astype(np.int32))
    return out
class Net:
    def __init__(s, nbr):
        s.nbr = nbr; s.L = len(nbr); N = nbr[0].shape[0]; s.N = N; d = np.linspace(0, 1, s.L); s.mid = np.where((d >= MIDLO) & (d <= MIDHI))[0]
        rows = np.arange(N)[:, None]; s.Mmid = np.zeros((N, N), np.float32)
        for l in s.mid: s.Mmid[rows, nbr[l]] += 1
        s.M0 = np.zeros((N, N), np.float32); s.M0[rows, nbr[0]] = 1; s.nbrmid = np.stack([nbr[l] for l in s.mid]); s.nbr0 = nbr[0]
def stats(A, B, perm):
    N = A.N; rows = np.arange(N); pinv = np.empty(N, np.int64); pinv[perm] = rows
    mid = A.Mmid[rows[None, :, None], pinv[B.nbrmid[:, perm, :]]].sum() / (len(A.mid) * len(B.mid) * N * K)
    first = A.M0[rows[:, None], pinv[B.nbr0[perm]]].sum() / (N * K); return float(mid), float(first)
def obs_matrix(A, B):
    N = A.N; rows = np.arange(N)[:, None]; S = np.zeros((A.L, B.L))
    for i in range(A.L):
        M = np.zeros((N, N), bool); M[rows, A.nbr[i]] = True
        for j in range(B.L): S[i, j] = M[rows, B.nbr[j]].sum() / (N * K)
    return S
def within_perm(y, rng):
    p = np.arange(len(y))
    for c in np.unique(y): idx = np.where(y == c)[0]; p[idx] = rng.permutation(idx)
    return p
def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj
def pair_eval(A, B, y, n_perm, seed, profile=False):
    id_ = np.arange(len(y)); mid, first = stats(A, B, id_); E = mid - first; rng = np.random.default_rng(seed); nm, nE = np.zeros(n_perm), np.zeros(n_perm)
    for t in range(n_perm): m, f = stats(A, B, within_perm(y, rng)); nm[t] = m; nE[t] = m - f
    out = dict(E=E, mid_mean=mid, first=first, null_E_mean=float(nE.mean()), null_mid_mean=float(nm.mean()), p=float((1 + (nE >= E).sum()) / (1 + n_perm)))
    if profile: out["obs"] = obs_matrix(A, B).tolist()
    return out
def selftest():
    rng = np.random.default_rng(0); N, d, L = 120, 20, 6; y = np.repeat(np.arange(4), N // 4); mk = lambda: [np.maximum(rng.standard_normal((N, d)) + 0.3 * y[:, None], 0) for _ in range(L)]
    a_, b_ = mk(), mk(); A, B = Net(nbr_layers(a_, y)), Net(nbr_layers(b_, y))
    X = class_centre(a_[0], y); G = ge.centred_gram(a_[0]); Gw = ge.within(G, y); assert np.allclose(X @ X.T, Gw, atol=1e-8), "class-centred gram != within()"
    FA = np.stack([ge.knn_indicator(class_centre(v, y) @ class_centre(v, y).T, K) for v in a_]) / np.float32(np.sqrt(N * K)); FB = np.stack([ge.knn_indicator(class_centre(v, y) @ class_centre(v, y).T, K) for v in b_]) / np.float32(np.sqrt(N * K))
    S = ge.layer_by_layer(FA, FB); assert np.allclose(S, obs_matrix(A, B), atol=1e-6), "obs matrix mismatch"
    sm = ge.summaries(S); mid, first = stats(A, B, np.arange(N)); assert abs(sm["mid_mean"] - mid) < 1e-6 and abs(sm["first"] - first) < 1e-6, (sm, mid, first)
    p = within_perm(y, rng); Sp = ge.layer_by_layer(FA, FB, p); smp = ge.summaries(Sp); mp, fp = stats(A, B, p); assert abs(smp["mid_mean"] - mp) < 1e-6 and abs(smp["first"] - fp) < 1e-6, (smp, mp, fp)
    print("selftest ok:", dict(mid=round(mid, 4), first=round(first, 4), E=round(mid - first, 4)))
if a.selftest: selftest(); sys.exit(0)
from gmm_task import make_gmm_task
from huggingface_hub import hf_hub_download
SH = {"s256": dict(run="probe_d32_c10_head", cross=None), "s1024": dict(run="p2_w1024_d16_c10", cross="p2_w1024_d16_c40")}
tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp")); t0 = time.time()
def load(run, n, fam):
    out, prov = [], None
    for i in range(n):
        p = hf_hub_download(a.repo, f"corpus/{run}/net_{i:04d}.npz", repo_type="dataset", local_dir=tmp); z = np.load(p); D = sum(1 for k in z.files if k.startswith("init_w")); key = "w" if fam == "trained" else "init_w"
        out.append([z[f"{key}{l}"].astype(np.float64) for l in range(D)]); os.remove(p)
        if prov is None: prov = json.load(open(hf_hub_download(a.repo, f"corpus/{run}/net_{i:04d}.json", repo_type="dataset", local_dir=tmp)))["task"]
    return out, prov
def fwd(ws, x):
    acts, h = [], x
    for W in ws: h = np.maximum(h @ W, 0.0); acts.append(h)
    return acts
def surrogate(acts_net, Zs, rng):
    """one surrogate net: per layer mu + (Z * s) @ Q^T from the real net's spectrum; Zs[l] given (shared) or None (independent)."""
    out = []
    for l, A in enumerate(acts_net):
        mu = A.mean(0); C = A - mu; w, V = np.linalg.eigh(C.T @ C / (len(A) - 1)); s = np.sqrt(np.clip(w, 0, None)); d = A.shape[1]
        q, r = np.linalg.qr(rng.standard_normal((d, d))); q = q * np.sign(np.diag(r)); Z = rng.standard_normal(A.shape) if Zs is None else Zs[l]; out.append(mu + (Z * s) @ q.T)
    return out
res = {"commit_rosetta_compute": subprocess.run(["git", "-C", a.rc, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(), "n_perm": a.n_perm}
for sh in a.shapes.split(","):
    cfg = SH[sh]; tw, prov = load(cfg["run"], 8, "trained"); iw, _ = load(cfg["run"], 8, "init"); xw = load(cfg["cross"], 8, "trained")[0] if cfg["cross"] else None; W0 = tw[0][0].shape[0]
    task = make_gmm_task(dim=W0, n_classes=prov["n_classes"], separation=prov["separation"], seed=prov["task_seed"])
    for tag, N, seedx in (("full", a.n, 7), ("small", a.n_small, 8)):
        if tag == "small" and (sh != "s1024" or a.only_chain): continue
        x, y = task.sample(N, np.random.default_rng(seedx)); x = x.astype(np.float64); y = np.asarray(y); sr = np.random.default_rng(41)
        ta = [fwd(w, x) for w in tw]; ia = [fwd(w, x) for w in iw]
        if a.only_chain:
            zc = [sr.standard_normal(ta[0][0].shape)]; Zc = lambda nz: [nz] * len(ta[0])
            sh0 = zc[0]; nets = {"Cind": [Net(nbr_layers(surrogate(v, Zc(sr.standard_normal(ta[0][0].shape)), sr), y)) for v in ta], "Csh": [Net(nbr_layers(surrogate(v, Zc(sh0), sr), y)) for v in ta]}
            pairs = {"S_chain_indep": [(nets["Cind"][i], nets["Cind"][j]) for i, j in itertools.combinations(range(8), 2)], "S_chain_shared": [(nets["Csh"][i], nets["Csh"][j]) for i, j in itertools.combinations(range(8), 2)]}
            R = {}
            for cond, pl in pairs.items():
                rs = [pair_eval(A, B, y, a.n_perm, 100 + k) for k, (A, B) in enumerate(pl)]; adj = holm([r["p"] for r in rs])
                R[cond] = dict(median_E=float(np.median([r["E"] for r in rs])), median_mid_mean=float(np.median([r["mid_mean"] for r in rs])), median_first=float(np.median([r["first"] for r in rs])), median_null_mid=float(np.median([r["null_mid_mean"] for r in rs])), frac_sig_holm=float(np.mean(adj < 0.05)))
                print(sh, cond, {k: round(v, 4) for k, v in R[cond].items()}, flush=True)
            res[f"{sh}_chain"] = R; continue
        nets = {"T": [Net(nbr_layers(v, y)) for v in ta], "I": [Net(nbr_layers(v, y)) for v in ia]}
        if xw: nets["X"] = [Net(nbr_layers(fwd(w, x), y)) for w in xw]
        Zsh = [sr.standard_normal(ta[0][l].shape) for l in range(len(ta[0]))]
        nets["Sind"] = [Net(nbr_layers(surrogate(v, None, sr), y)) for v in ta]; nets["Ssh"] = [Net(nbr_layers(surrogate(v, Zsh, sr), y)) for v in ta]
        pairs = {"TT": [(nets["T"][i], nets["T"][j]) for i, j in itertools.combinations(range(8), 2)], "II": [(nets["I"][i], nets["I"][j]) for i, j in itertools.combinations(range(8), 2)],
                 "TI": [(nets["T"][i], nets["I"][j]) for i, j in itertools.combinations(range(8), 2)], "S_indep": [(nets["Sind"][i], nets["Sind"][j]) for i, j in itertools.combinations(range(8), 2)],
                 "S_shared": [(nets["Ssh"][i], nets["Ssh"][j]) for i, j in itertools.combinations(range(8), 2)]}
        if xw: pairs["XT"] = [(nets["T"][i], nets["X"][i]) for i in range(8)]
        R = {}
        for cond, pl in pairs.items():
            rs = [pair_eval(A, B, y, a.n_perm, 100 + k, profile=(tag == "full")) for k, (A, B) in enumerate(pl)]; adj = holm([r["p"] for r in rs])
            for r, q in zip(rs, adj): r["p_holm"] = float(q)
            R[cond] = dict(median_E=float(np.median([r["E"] for r in rs])), median_mid_mean=float(np.median([r["mid_mean"] for r in rs])), median_first=float(np.median([r["first"] for r in rs])),
                           median_null_mid=float(np.median([r["null_mid_mean"] for r in rs])), frac_sig_holm=float(np.mean(adj < 0.05)), frac_sig_raw=float(np.mean([r["p"] < 0.05 for r in rs])), pairs=rs)
            print(sh, tag, cond, {k: round(v, 4) for k, v in R[cond].items() if k != "pairs"}, f"{time.time() - t0:.0f}s", flush=True)
        res[f"{sh}_{tag}"] = dict(N=N, width=W0, depth=len(ta[0]), conditions=R)
        if a.out: os.makedirs(a.out, exist_ok=True); json.dump(res, open(f"{a.out}/pi1.json", "w"))
def verd(sh):
    f = res[f"{sh}_full"]["conditions"]; g = lambda c, k: f[c][k]; out = {"PI1": g("TT", "frac_sig_holm") >= 0.9, "PI2": g("II", "median_E") < 0.25 * g("TT", "median_E") and g("TI", "median_E") < 0.25 * g("TT", "median_E"),
        "PI3": g("S_indep", "frac_sig_holm") <= 0.1 and g("S_indep", "median_E") <= 0.02, "PI4": g("S_shared", "median_mid_mean") >= 0.5 and g("S_indep", "median_mid_mean") <= 0.1}
    if "XT" in f: out["PI6"] = g("XT", "median_E") < 0.5 * g("TT", "median_E")
    if f"{sh}_small" in res: s = res[f"{sh}_small"]["conditions"]; out["PI5"] = s["S_indep"]["frac_sig_holm"] <= 0.1 and s["TT"]["frac_sig_holm"] >= 0.7
    return out
if a.only_chain:
    if a.out: json.dump(res, open(f"{a.out}/pi1_chain.json", "w"), indent=1)
    sys.exit(0)
res["verdicts"] = {sh: verd(sh) for sh in a.shapes.split(",")}; print(json.dumps(res["verdicts"], indent=1))
if a.out: json.dump(res, open(f"{a.out}/pi1.json", "w"), indent=1)
