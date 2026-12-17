"""AL2 stage 1: per-layer eigenvalues of X = W^T W / N (layers 2..14) for the 72 grid-4 nets and inits, and for held-out Phase-2 corpus families (fetched one at a time from HF, deleted after).
usage: python arc_chain/al2_eigs.py grid4 | heldout"""
import glob, os, sys, importlib.util, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "train")); sys.path.insert(0, os.path.join(HERE, ".."))
from spectral_fit import esd
import train_mlp_batched as tb
import torch; torch.set_num_threads(4)
H = os.path.expanduser("~/rosetta_data"); LAYERS = list(range(2, 15)); out = os.path.join(HERE, "results")
def eigs(Ws): return np.stack([esd(Ws[l].astype(np.float64)) for l in LAYERS])
if sys.argv[1] == "grid4":
    names, T, I = [], [], []
    for wf in sorted(glob.glob(f"{H}/mzc_grid4/*/weights/*/net_*.npz")):
        run = os.path.basename(os.path.dirname(wf)); net = os.path.basename(wf)[:-4]; z = np.load(wf)
        L0, _ = tb.init_stacked(1024, 16, 10, [int(net.split("_")[1])])
        T.append(eigs([z[f"w{l}"] for l in range(16)])); I.append(eigs([L0[l][0].double().numpy() for l in range(16)])); names.append(f"{run}__{net}"); print(names[-1], flush=True)
    np.savez(f"{out}/al2_eigs_grid4.npz", names=names, trained=np.stack(T), init=np.stack(I), layers=LAYERS)
else:
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(); allf = api.list_repo_files("james-ra-henry/MZC-Corpus", repo_type="dataset"); names, T, I, fams = [], [], [], []
    for fam in ["p2_w1024_d16_c10", "p2_w1024_d16_c25", "p2_w1024_d16_c40", "p2_w1024_d16_wd0_c10", "p2_w1024_d16_wd0_c40"]:
        for f in sorted(x for x in allf if x.startswith(f"corpus/{fam}/") and x.endswith(".npz")):
            tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp")); p = hf_hub_download("james-ra-henry/MZC-Corpus", f, repo_type="dataset", local_dir=tmp); z = np.load(p)
            T.append(eigs([z[f"w{l}"] for l in range(16)])); I.append(eigs([z[f"init_w{l}"] for l in range(16)])); names.append(f"{fam}__{os.path.basename(f)[:-4]}"); fams.append(fam)
            del z; os.remove(p); print(names[-1], flush=True)
    np.savez(f"{out}/al2_eigs_heldout.npz", names=names, fams=fams, trained=np.stack(T), init=np.stack(I), layers=LAYERS)
