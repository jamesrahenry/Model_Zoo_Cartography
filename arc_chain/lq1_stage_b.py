"""LQ1 Stage B (prereg/LQ1_PREREG_LIVE_QUARTER.md): per-neuron activation statistics of the 72 grid-4 nets and their inits on 2^18 N(0,I) inputs and
2^18 task-distribution (GMM, separation 3.0, 10 classes, task_seed 0) inputs, one resumable unit per net. GPU, pod-side; weights come from the HF dataset.
Output per net: $OUT/units/<run>__<net>/stats.npz with stats[cond, stat, layer, neuron]; cond = (trained,noise) (trained,task) (init,noise) (init,task);
stat = mean, second moment, active fraction. DONE written last. Analysis (LQ5, LQ6) runs afterwards on CPU from the fetched units.
usage: python arc_chain/lq1_stage_b.py --out DIR [--resume DIR] [--n 262144] [--limit N]"""
import argparse, glob, json, os, shutil, subprocess, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "train"))
import train_mlp_batched as tb
from gmm_task import make_gmm_task
from huggingface_hub import HfApi, hf_hub_download
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--resume", default=""); ap.add_argument("--n", type=int, default=2 ** 18)
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--repo", default="james-ra-henry/MZC-Corpus"); ap.add_argument("--batch", type=int, default=32768); a = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; dev = "cuda" if torch.cuda.is_available() else "cpu"
W_, D_ = 1024, 16
task = make_gmm_task(dim=W_, n_classes=10, separation=3.0, seed=0)
Xn = torch.randn(a.n, W_, device=dev, generator=torch.Generator(device=dev).manual_seed(11))
Xt = torch.tensor(task.sample(a.n, np.random.default_rng(12))[0], dtype=torch.float32, device=dev)

def stats(Ws, X):
    s = torch.zeros(3, D_, W_, dtype=torch.float64, device=dev)
    for i in range(0, len(X), a.batch):
        h = X[i:i + a.batch]
        for l, W in enumerate(Ws):
            h = torch.relu(h @ W); s[0, l] += h.double().sum(0); s[1, l] += (h.double() ** 2).sum(0); s[2, l] += (h > 0).double().sum(0)
    return (s / len(X)).float().cpu().numpy()

api = HfApi(); files = sorted(f for f in api.list_repo_files(a.repo, repo_type="dataset") if f.startswith("grid/mzc_grid4/") and "/weights/" in f and f.endswith(".npz"))
assert len(files) == 72, f"expected 72 grid-4 nets on HF, found {len(files)}"
if a.limit: files = files[:a.limit]
os.makedirs(f"{a.out}/units", exist_ok=True); t0 = time.time()
json.dump({"n": a.n, "nets": len(files), "repo": a.repo, "dev": dev, "task": "gmm sep3.0 C10 seed0", "noise_seed": 11, "task_seed": 12}, open(f"{a.out}/manifest.json", "w"))
for k, f in enumerate(files):
    run, net = f.split("/")[-2], os.path.basename(f)[:-4]; uid = f"{run}__{net}"; ud = f"{a.out}/units/{uid}"
    if os.path.exists(f"{ud}/DONE"): continue
    if a.resume and os.path.exists(f"{a.resume}/units/{uid}/DONE"): shutil.copytree(f"{a.resume}/units/{uid}", ud, dirs_exist_ok=True); continue
    os.makedirs(ud, exist_ok=True)
    tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), "lq1b_dl"); p = hf_hub_download(a.repo, f, repo_type="dataset", local_dir=tmp); z = np.load(p); Wt = [torch.tensor(z[f"w{l}"], device=dev, dtype=torch.float32) for l in range(D_)]
    L0, _ = tb.init_stacked(W_, D_, 10, [int(net.split("_")[1])]); Wi = [L0[l][0].to(dev) for l in range(D_)]
    S = np.stack([stats(Wt, Xn), stats(Wt, Xt), stats(Wi, Xn), stats(Wi, Xt)])
    np.savez(f"{ud}/stats.npz", stats=S); open(f"{ud}/DONE", "w").write("ok")
    del z; os.remove(p); print(f"[{k + 1}/{len(files)}] {uid} {time.time() - t0:.0f}s", flush=True)
