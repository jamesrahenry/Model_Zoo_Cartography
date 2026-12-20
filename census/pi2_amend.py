"""PI2 amendment 1 (arc_chain/prereg/PI2_PREREG_INPUT_BASELINE.md): true class-mean span (CM9T) and each net's own W0 top-9 subspace (W9) as baselines. Local CPU.   *Written: 2026-12-20 UTC*"""
import itertools, json, os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.expanduser("~/Source/Rosetta_Compute")); from rosetta_compute import geometry as ge
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "train")); K = 10
from gmm_task import make_gmm_task
from huggingface_hub import hf_hub_download
def class_centre(A, y):
    X = A.copy()
    for c in np.unique(y): X[y == c] -= X[y == c].mean(0)
    return X
def nbr(A, y): X = class_centre(A, y); M = ge.knn_indicator(X @ X.T, K); r, c = np.nonzero(M); return c.reshape(len(A), K)
def ov(a, b): return float(np.mean([len(set(p) & set(q)) / K for p, q in zip(a, b)]))
tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp")); pi1 = json.load(open(os.path.join(HERE, "pi1_prh_instrument.json"))); out = {}
for sh, run in (("s256", "probe_d32_c10_head"), ("s1024", "p2_w1024_d16_c10")):
    repo = "james-ra-henry/MZC-Corpus"; prov = json.load(open(hf_hub_download(repo, f"corpus/{run}/net_0000.json", repo_type="dataset", local_dir=tmp)))["task"]
    W0 = 256 if sh == "s256" else 1024; task = make_gmm_task(dim=W0, n_classes=prov["n_classes"], separation=prov["separation"], seed=prov["task_seed"]); x, y = task.sample(1500, np.random.default_rng(7)); x = x.astype(np.float64); y = np.asarray(y)
    tm = task.means - task.means.mean(0); C9 = np.linalg.svd(tm, full_matrices=False)[2][:9].T; R9 = np.linalg.qr(np.random.default_rng(5).standard_normal((W0, 9)))[0]
    nb_c, nb_r = nbr(x @ C9, y), nbr(x @ R9, y); rows, w9n, sub = [], [], []
    for i in range(8):
        p = hf_hub_download(repo, f"corpus/{run}/net_{i:04d}.npz", repo_type="dataset", local_dir=tmp); z = np.load(p); Wm = z["w0"].astype(np.float64)
        U9 = np.linalg.svd(Wm, full_matrices=False)[0][:, :9]; sub.append((U9, float(np.linalg.norm(U9.T @ C9) ** 2 / 9))); h = x; r = {"CM9T": [], "R9": [], "W9": []}; nbw = nbr(x @ U9, y); w9n.append(nbw)
        for l in range(3):
            h = np.maximum(h @ z[f"w{l}"].astype(np.float64), 0.0); nb = nbr(h, y); r["CM9T"].append(ov(nb, nb_c)); r["R9"].append(ov(nb, nb_r)); r["W9"].append(ov(nb, nbw))
        rows.append(r); os.remove(p); print(sh, i, flush=True)
    med = {b: np.median(np.array([r[b] for r in rows]), axis=0).tolist() for b in ("CM9T", "R9", "W9")}
    cross = float(np.median([ov(w9n[i], w9n[j]) for i, j in itertools.combinations(range(8), 2)])); span = [s for _, s in sub]; sub_tw = float(np.median([np.linalg.norm(sub[i][0].T @ sub[j][0]) ** 2 / 9 for i, j in itertools.combinations(range(8), 2)]))
    tt0 = float(np.diag(np.mean([np.array(q["obs"]) for q in pi1[f"{sh}_full"]["conditions"]["TT"]["pairs"]], axis=0))[0])
    out[sh] = dict(median_overlap_layers_0_2=med, twin_W9_neighbour_overlap=cross, W0_top9_vs_true_mean_span_median=float(np.median(span)), twin_W0_top9_subspace_overlap=sub_tw, TT_layer0_agreement=tt0)
    out[sh]["A"] = {"A1": med["CM9T"][0] - med["R9"][0] >= 0.1, "A2": med["W9"][0] >= 0.5, "A3": cross >= 0.5 * tt0, "A4": float(np.median(span)) >= 0.8}
    print(sh, json.dumps({k: v for k, v in out[sh].items()}, indent=1), flush=True)
json.dump(out, open(os.path.expanduser("~/rosetta_data/mzc_pi1/pi2_amend.json"), "w"), indent=1)
