"""PI2 (arc_chain/prereg/PI2_PREREG_INPUT_BASELINE.md): overlap of each net layer's neighbours with input-space baselines (IN, CM9, R9). Local CPU.
usage: python census/pi2_input_baseline.py --selftest | --out DIR   *Written: 2026-12-20 UTC*"""
import argparse, json, os, sys, tempfile
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true"); ap.add_argument("--out", default=""); ap.add_argument("--rc", default=os.path.expanduser("~/Source/Rosetta_Compute"))
ap.add_argument("--repo", default="james-ra-henry/MZC-Corpus"); ap.add_argument("--n", type=int, default=1500); a = ap.parse_args()
sys.path.insert(0, a.rc); from rosetta_compute import geometry as ge
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "train")); K = 10
def class_centre(A, y):
    X = A.copy()
    for c in np.unique(y): X[y == c] -= X[y == c].mean(0)
    return X
def nbr(A, y):
    X = class_centre(A, y); M = ge.knn_indicator(X @ X.T, K); r, c = np.nonzero(M); return c.reshape(len(A), K)
def overlap(n1, n2): return float(np.mean([len(set(p) & set(q)) / K for p, q in zip(n1, n2)]))
def selftest():
    rng = np.random.default_rng(0); y = np.repeat(np.arange(4), 30); A = rng.standard_normal((120, 20)) + y[:, None]
    n1 = nbr(A, y); assert abs(overlap(n1, n1) - 1.0) < 1e-12; n2 = nbr(rng.standard_normal((120, 20)), y); o = overlap(n1, n2); assert o < 0.3, o
    print("selftest ok", round(o, 3))
if a.selftest: selftest(); sys.exit(0)
from gmm_task import make_gmm_task
from huggingface_hub import hf_hub_download
SH = {"s256": "probe_d32_c10_head", "s1024": "p2_w1024_d16_c10"}; tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp")); res = {}
for sh, run in SH.items():
    prov = None; per = {"trained": [], "init": []}; base = None
    for i in range(8):
        p = hf_hub_download(a.repo, f"corpus/{run}/net_{i:04d}.npz", repo_type="dataset", local_dir=tmp); z = np.load(p); D = sum(1 for k in z.files if k.startswith("init_w"))
        if prov is None:
            prov = json.load(open(hf_hub_download(a.repo, f"corpus/{run}/net_{i:04d}.json", repo_type="dataset", local_dir=tmp)))["task"]; W0 = z["w0"].shape[0]
            x, y = make_gmm_task(dim=W0, n_classes=prov["n_classes"], separation=prov["separation"], seed=prov["task_seed"]).sample(a.n, np.random.default_rng(7)); x = x.astype(np.float64); y = np.asarray(y)
            mu = np.stack([x[y == c].mean(0) for c in np.unique(y)]); mu = mu - mu.mean(0); q, _ = np.linalg.qr(mu.T); U9 = q[:, :9]; R = np.random.default_rng(5).standard_normal((W0, 9)); R9, _ = np.linalg.qr(R)
            base = {"IN": nbr(x, y), "CM9": nbr(x @ U9, y), "R9": nbr(x @ R9, y)}
        for fam, key in (("trained", "w"), ("init", "init_w")):
            h = x; row = {b: [] for b in base}
            for l in range(D):
                h = np.maximum(h @ z[f"{key}{l}"].astype(np.float64), 0.0); nb = nbr(h, y)
                for b in base: row[b].append(overlap(nb, base[b]))
            per[fam].append(row)
        os.remove(p); print(sh, "net", i, flush=True)
    med = {fam: {b: np.median(np.array([r[b] for r in per[fam]]), axis=0).tolist() for b in base} for fam in per}
    res[sh] = dict(width=W0, depth=D, median_over_nets=med, per_net=per)
    if a.out: os.makedirs(a.out, exist_ok=True); json.dump(res, open(f"{a.out}/pi2.json", "w"))
pi1 = json.load(open(os.path.join(HERE, "pi1_prh_instrument.json")))
for sh in res:
    P = np.mean([np.array(p["obs"]) for p in pi1[f"{sh}_full"]["conditions"]["TT"]["pairs"]], axis=0); res[sh]["TT_diag"] = np.diag(P).tolist()
m = lambda sh, fam, b: res[sh]["median_over_nets"][fam][b][0]
res["verdicts"] = {"PI2-1": all(m(s, "trained", "IN") < 0.5 * res[s]["TT_diag"][0] for s in res if s.startswith("s")), "PI2-2": m("s1024", "init", "IN") < 0.2,
    "PI2-3": all(m(s, "trained", "CM9") - m(s, "trained", "R9") >= 0.1 for s in res if s.startswith("s")), "PI2-4": res["s1024"]["TT_diag"][0] <= 1.5 * m("s1024", "trained", "CM9")}
print(json.dumps({s: {k: round(m(s, fam, b), 4) for fam in ("trained", "init") for b in ("IN", "CM9", "R9") for k in [f"{fam}_{b}_L0"]} | {"TT_L0": round(res[s]["TT_diag"][0], 4)} for s in ("s256", "s1024")}, indent=1)); print(res["verdicts"])
if a.out: json.dump(res, open(f"{a.out}/pi2.json", "w"), indent=1)
