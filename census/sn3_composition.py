"""SN3 (arc_chain/prereg/SN3_PREREG_F5_ROTATION_COMPOSITION.md): do pairwise Procrustes rotations compose across three same-task twins? torch port; GPU if present.
usage: python census/sn3_composition.py --out DIR [--shapes s256,s1024] [--n-nets 8] [--n-draw 3] [--max-layers N]   *Written: 2026-12-18 UTC*"""
import argparse, itertools, json, os, sys, tempfile, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "train"))
from gmm_task import make_gmm_task
from huggingface_hub import hf_hub_download
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--shapes", default="s256,s1024"); ap.add_argument("--n-nets", type=int, default=8); ap.add_argument("--n-draw", type=int, default=3)
ap.add_argument("--max-layers", type=int, default=0); ap.add_argument("--n-samples", type=int, default=0); ap.add_argument("--repo", default="james-ra-henry/MZC-Corpus"); a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.backends.cuda.matmul.allow_tf32 = False; DT = torch.float64; K = 9
SH = {"s256": dict(run="probe_d32_c10_head", n=4096, h0=8), "s1024": dict(run="p2_w1024_d16_c10", n=16384, h0=4)}
os.makedirs(a.out, exist_ok=True); tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp")); t0 = time.time(); gen = torch.Generator(device=dev); gen.manual_seed(31)
def load(run, n, fam):
    out, prov = [], None
    for i in range(n):
        z = np.load(hf_hub_download(a.repo, f"corpus/{run}/net_{i:04d}.npz", repo_type="dataset", local_dir=tmp)); D = sum(1 for k in z.files if k.startswith("init_w")); key = "w" if fam == "trained" else "init_w"
        out.append([torch.tensor(z[f"{key}{l}"], dtype=DT, device=dev) for l in range(D)])
        if prov is None: prov = json.load(open(hf_hub_download(a.repo, f"corpus/{run}/net_{i:04d}.json", repo_type="dataset", local_dir=tmp)))["task"]
    return out, prov
def fwd(ws, x):
    acts, h = [], x
    for W in ws: h = torch.relu(h @ W); acts.append(h)
    return acts
cen = lambda A: A - A.mean(0)
def top_ev(A): C = cen(A); w, V = torch.linalg.eigh(C.T @ C); return V[:, -K:]
def proc(fa, fb): u, _, vt = torch.linalg.svd(cen(fa).T @ cen(fb)); return u @ vt
def ov(M, Ua, Ub): return float(((M.T @ Ua).T @ Ub).pow(2).sum() / K)
def spectrum(A): mu = A.mean(0); C = cen(A); w, V = torch.linalg.eigh(C.T @ C / (len(A) - 1)); return mu, w.clamp_min(0).sqrt()
def haar(d): q, r = torch.linalg.qr(torch.randn(d, d, dtype=DT, device=dev, generator=gen)); return q * torch.sign(torch.diagonal(r))
Zn = lambda n, d: torch.randn(n, d, dtype=DT, device=dev, generator=gen)
def chains(fits, tests, N):
    """fits/tests: lists of per-net fit/test activations. Returns mean over all chains (a -> m -> b) of direct, composed, single overlaps."""
    U = [top_ev(t) for t in tests]; R = {}
    for i, j in itertools.combinations(range(N), 2): R[(i, j)] = proc(fits[i], fits[j]); R[(j, i)] = R[(i, j)].T
    d, c, s = [], [], []
    for tri in itertools.combinations(range(N), 3):
        for m in tri:
            aa, bb = [x for x in tri if x != m]
            d.append(ov(R[(aa, bb)], U[aa], U[bb])); c.append(ov(R[(aa, m)] @ R[(m, bb)], U[aa], U[bb])); s.append(ov(R[(aa, m)], U[aa], U[bb]))
    return float(np.mean(d)), float(np.mean(c)), float(np.mean(s))
out = {}
for sh in a.shapes.split(","):
    cfg = SH[sh]; tw, prov = load(cfg["run"], a.n_nets, "trained"); iw, _ = load(cfg["run"], a.n_nets, "init"); W0 = tw[0][0].shape[0]; ns = a.n_samples or cfg["n"]
    x = torch.tensor(make_gmm_task(dim=W0, n_classes=prov["n_classes"], separation=prov["separation"], seed=prov["task_seed"]).sample(ns, np.random.default_rng(7))[0], dtype=DT, device=dev); n = len(x) // 2
    Lall = len(tw[0]); Ls = list(range(a.max_layers or Lall)); res = {k: [] for k in ("trained", "init", "S_indep", "S_shared")}; N = a.n_nets
    ta, ia = [fwd(w, x) for w in tw], [fwd(w, x) for w in iw]
    for l in Ls:
        for fam, ac in (("trained", ta), ("init", ia)):
            A = [ac[i][l] for i in range(N)]; res[fam].append(chains([v[:n] for v in A], [v[n:] for v in A], N))
        A = [ta[i][l] for i in range(N)]; sp = [spectrum(v) for v in A]; ind, shd = [], []
        for _ in range(a.n_draw):
            Q = [haar(W0) for _ in range(N)]; mk = lambda mu_s, q, Z: mu_s[0] + (Z * mu_s[1]) @ q.T
            ind.append(chains([mk(sp[i], Q[i], Zn(n, W0)) for i in range(N)], [mk(sp[i], Q[i], Zn(n, W0)) for i in range(N)], N))
            Zf, Zt = Zn(n, W0), Zn(n, W0); shd.append(chains([mk(sp[i], Q[i], Zf) for i in range(N)], [mk(sp[i], Q[i], Zt) for i in range(N)], N))
        res["S_indep"].append(tuple(np.mean(ind, 0))); res["S_shared"].append(tuple(np.mean(shd, 0)))
        print(f"{sh} layer {l} {time.time() - t0:.0f}s", flush=True)
    h0 = cfg["h0"] if cfg["h0"] < len(Ls) else 0; H = {}
    for k, v in res.items():
        v = np.array(v)[h0:]; H[k] = dict(direct=float(np.median(v[:, 0])), composed=float(np.median(v[:, 1])), single=float(np.median(v[:, 2])))
    V = {"SC1": H["trained"]["direct"] - H["trained"]["composed"] <= 0.1, "SC2": H["trained"]["composed"] - H["trained"]["single"] >= 0.5, "SC3": H["trained"]["composed"] - H["S_indep"]["composed"] >= 0.3,
         "SC4": H["init"]["composed"] <= H["S_indep"]["composed"] + 0.05, "SC5": H["S_shared"]["composed"] >= 0.9}
    out[sh] = dict(config=dict(run=cfg["run"], width=W0, n_samples=ns, layers=Ls, headline_from_layer=h0, n_nets=N, n_draw=a.n_draw, chance=K / W0), headline=H, verdicts=V, per_layer={k: np.array(v).tolist() for k, v in res.items()})
    json.dump(out, open(f"{a.out}/sn3.json", "w"), indent=1); print(sh, json.dumps({"headline": H, "verdicts": V}, indent=1), flush=True)
