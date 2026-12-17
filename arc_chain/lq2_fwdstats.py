"""LQ2 forward statistics (prereg/LQ2_PREREG_LIVE_QUARTER_ACROSS_FAMILIES.md incl. amendment 1), pod-side. Per corpus family with stored inits, per net: per-neuron mean and active fraction, for trained and init weights,
under N(0, I) and (GMM families only) the net's own task input. One resumable unit per family: $OUT/units/<family>/fwd.npz + meta.json + DONE; float16.
usage: python arc_chain/lq2_fwdstats.py --out DIR [--resume DIR] [--families a,b] [--limit-nets N] [--n 65536]"""
import argparse, json, os, shutil, sys, tempfile, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "train"))
from gmm_task import make_gmm_task
from huggingface_hub import HfApi, hf_hub_download
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--resume", default=""); ap.add_argument("--families", default=""); ap.add_argument("--limit-nets", type=int, default=0)
ap.add_argument("--n", type=int, default=2 ** 16); ap.add_argument("--repo", default="james-ra-henry/MZC-Corpus"); ap.add_argument("--batch", type=int, default=16384); a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.backends.cuda.matmul.allow_tf32 = False
api = HfApi(); allf = api.list_repo_files(a.repo, repo_type="dataset"); fams = sorted({f.split("/")[1] for f in allf if f.startswith("corpus/") and f.endswith(".npz")})
if a.families: fams = [f for f in fams if f in a.families.split(",")]
os.makedirs(f"{a.out}/units", exist_ok=True); tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp")); t0 = time.time()
def stats(Ws, X):
    D, Wd = len(Ws), Ws[0].shape[0]; m = torch.zeros(D, Wd, dtype=torch.float64, device=dev); act = torch.zeros_like(m)
    with torch.no_grad():
        for i in range(0, len(X), a.batch):
            h = X[i:i + a.batch]
            for l, W in enumerate(Ws): h = torch.relu(h @ W); m[l] += h.double().sum(0); act[l] += (h > 0).double().sum(0)
    return torch.stack([m, act]).div(len(X)).half().cpu().numpy()
for fam in fams:
    ud = f"{a.out}/units/{fam}"
    if os.path.exists(f"{ud}/DONE"): continue
    if a.resume and os.path.exists(f"{a.resume}/units/{fam}/DONE"): shutil.copytree(f"{a.resume}/units/{fam}", ud, dirs_exist_ok=True); continue
    nets = sorted(f for f in allf if f.startswith(f"corpus/{fam}/") and f.endswith(".npz"))
    if a.limit_nets: nets = nets[:a.limit_nets]
    names, S, meta, Xn, Xt, key = [], [], [], None, None, None
    for f in nets:
        p = hf_hub_download(a.repo, f, repo_type="dataset", local_dir=tmp); z = np.load(p); D = sum(1 for k in z.files if k.startswith("init_w"))
        if D == 0: os.remove(p); continue
        Wt = [torch.tensor(z[f"w{l}"], device=dev, dtype=torch.float32) for l in range(D)]; Wi = [torch.tensor(z[f"init_w{l}"], device=dev, dtype=torch.float32) for l in range(D)]; width = Wt[0].shape[0]
        jj = json.load(open(hf_hub_download(a.repo, f[:-4] + ".json", repo_type="dataset", local_dir=tmp))); task = jj.get("task", {}); tkey = (width, task.get("family"), task.get("n_classes"), task.get("separation"), task.get("task_seed"))
        if key != tkey:
            key = tkey; Xn = torch.randn(a.n, width, device=dev, generator=torch.Generator(device=dev).manual_seed(11)); Xt = None
            if task.get("family") == "gmm": Xt = torch.tensor(make_gmm_task(dim=width, n_classes=task["n_classes"], separation=task["separation"], seed=task["task_seed"]).sample(a.n, np.random.default_rng(12))[0], dtype=torch.float32, device=dev)
        conds = [stats(Wt, Xn), stats(Wi, Xn)] + ([stats(Wt, Xt), stats(Wi, Xt)] if Xt is not None else [])
        S.append(np.stack(conds)); names.append(os.path.basename(f)[:-4]); meta.append({"architecture": jj.get("architecture"), "task": task, "outcome": jj.get("outcome"), "has_task_input": Xt is not None})
        del z; os.remove(p)
    if not names: continue
    os.makedirs(ud, exist_ok=True); np.savez(f"{ud}/fwd.npz", names=names, stats=np.stack(S))   # [net, cond(trained-noise, init-noise[, trained-task, init-task]), stat(mean, active), layer, neuron]
    json.dump(meta, open(f"{ud}/meta.json", "w")); open(f"{ud}/DONE", "w").write("ok"); print(f"{fam}: {len(names)} nets, {time.time() - t0:.0f}s", flush=True)
