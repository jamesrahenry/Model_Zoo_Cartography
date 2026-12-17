"""AD1 extraction (prereg/AD1_PREREG_ALPHA_DETECTOR.md), pod-side: per corpus family, per net and layer, eigenvalues of X = W^T W / N for the trained net and its stored init, the mzc_toolkit chain score,
rho' = mean over layers 3..D-2 of ||W - W0||_F / ||W0||_F, and provenance metadata. One resumable unit per family: $OUT/units/<family>/spec.npz + meta.json + DONE.
usage: python arc_chain/ad1_spec_extract.py --out DIR [--resume DIR] [--families a,b] [--limit-nets N] [--repo james-ra-henry/MZC-Corpus]"""
import argparse, json, os, shutil, sys, tempfile, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from mzc_toolkit.spectral import chain_score
from huggingface_hub import HfApi, hf_hub_download
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--resume", default=""); ap.add_argument("--families", default=""); ap.add_argument("--limit-nets", type=int, default=0)
ap.add_argument("--repo", default="james-ra-henry/MZC-Corpus"); a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.backends.cuda.matmul.allow_tf32 = False
api = HfApi(); allf = api.list_repo_files(a.repo, repo_type="dataset")
fams = sorted({f.split("/")[1] for f in allf if f.startswith("corpus/") and f.endswith(".npz")})
if a.families: fams = [f for f in fams if f in a.families.split(",")]
os.makedirs(f"{a.out}/units", exist_ok=True); tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp")); t0 = time.time()
def eigs(W): W = torch.tensor(W, dtype=torch.float64, device=dev); return torch.linalg.eigvalsh(W.T @ W / W.shape[0]).flip(0).float().cpu().numpy()
def tops(W):
    k = max(2, W.shape[0] // 64)
    u, s, vh = torch.linalg.svd(torch.tensor(W, dtype=torch.float64, device=dev)); return u[:, :k].cpu().numpy(), vh[:k].T.cpu().numpy()
for fam in fams:
    ud = f"{a.out}/units/{fam}"
    if os.path.exists(f"{ud}/DONE"): continue
    if a.resume and os.path.exists(f"{a.resume}/units/{fam}/DONE"): shutil.copytree(f"{a.resume}/units/{fam}", ud, dirs_exist_ok=True); continue
    nets = sorted(f for f in allf if f.startswith(f"corpus/{fam}/") and f.endswith(".npz"))
    if a.limit_nets: nets = nets[:a.limit_nets]
    names, E_t, E_i, cs_t, cs_i, rho, meta = [], [], [], [], [], [], []
    for f in nets:
        p = hf_hub_download(a.repo, f, repo_type="dataset", local_dir=tmp); z = np.load(p); D = sum(1 for k in z.files if k.startswith("init_w"))
        if D == 0: os.remove(p); continue
        W = [z[f"w{l}"] for l in range(D)]; W0 = [z[f"init_w{l}"] for l in range(D)]
        E_t.append(np.stack([eigs(w) for w in W])); E_i.append(np.stack([eigs(w) for w in W0]))
        ut, vt = zip(*[tops(w) for w in W]); ui, vi = zip(*[tops(w) for w in W0]); cs_t.append(chain_score(list(ut), list(vt))); cs_i.append(chain_score(list(ui), list(vi)))
        rho.append(float(np.mean([np.linalg.norm(W[l] - W0[l]) / np.linalg.norm(W0[l]) for l in range(3, max(D - 1, 4))])))
        try: jj = json.load(open(hf_hub_download(a.repo, f[:-4] + ".json", repo_type="dataset", local_dir=tmp)))
        except Exception: jj = {}
        meta.append({"architecture": jj.get("architecture"), "task": jj.get("task"), "training": {k: jj.get("training", {}).get(k) for k in ("lr", "weight_decay", "steps", "optimizer", "batch_size")}, "outcome": jj.get("outcome"), "final_val_acc": jj.get("final_val_acc")})
        names.append(os.path.basename(f)[:-4]); del z; os.remove(p)
    if not names: continue
    os.makedirs(ud, exist_ok=True)
    np.savez(f"{ud}/spec.npz", names=names, eig_trained=np.stack(E_t), eig_init=np.stack(E_i), chain_trained=cs_t, chain_init=cs_i, rho_prime=rho)
    json.dump(meta, open(f"{ud}/meta.json", "w")); open(f"{ud}/DONE", "w").write("ok"); print(f"{fam}: {len(names)} nets, {time.time() - t0:.0f}s", flush=True)
