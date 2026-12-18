"""SN2 (arc_chain/prereg/SN2_PREREG_F5_SPECTRUM_NULL_1024.md): F5 Procrustes overlap vs spectrum-matched surrogates at 1024 x 16, torch/GPU port of procrustes_spectrum_null.py + procrustes_scramble.py.
usage: python census/sn2_spectrum_null_gpu.py --out DIR [--n-nets 8] [--n-samples 16384] [--n-draw 3] [--layers 0-15]   *Written: 2026-12-17 UTC*"""
import argparse, json, os, sys, tempfile, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "train"))
from gmm_task import make_gmm_task
from huggingface_hub import hf_hub_download
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n-nets", type=int, default=8); ap.add_argument("--n-samples", type=int, default=16384)
ap.add_argument("--n-draw", type=int, default=3); ap.add_argument("--run", default="p2_w1024_d16_c10"); ap.add_argument("--cross-run", default="p2_w1024_d16_c40"); ap.add_argument("--repo", default="james-ra-henry/MZC-Corpus")
ap.add_argument("--max-layers", type=int, default=0); a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.backends.cuda.matmul.allow_tf32 = False; DT = torch.float64; K = 9
os.makedirs(a.out, exist_ok=True); tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp")); t0 = time.time()
def load(run, n, fam):
    out, prov = [], None
    for i in range(n):
        p = hf_hub_download(a.repo, f"corpus/{run}/net_{i:04d}.npz", repo_type="dataset", local_dir=tmp); z = np.load(p); D = sum(1 for k in z.files if k.startswith("init_w")); key = "w" if fam == "trained" else "init_w"
        out.append([torch.tensor(z[f"{key}{l}"], dtype=DT, device=dev) for l in range(D)]); os.remove(p)
        if prov is None: prov = json.load(open(hf_hub_download(a.repo, f"corpus/{run}/net_{i:04d}.json", repo_type="dataset", local_dir=tmp)))["task"]
    return out, prov
def fwd(ws, x):
    acts, h = [], x
    for W in ws: h = torch.relu(h @ W); acts.append(h)
    return acts
def cen(A): return A - A.mean(0)
def top_ev(A, k=K):
    C = cen(A); w, V = torch.linalg.eigh(C.T @ C); return V[:, -k:]
def rec(fi, fj, ti, tj, Ui=None, Uj=None):
    u, _, vt = torch.linalg.svd(cen(fi).T @ cen(fj)); R = u @ vt
    Ui = top_ev(ti) if Ui is None else Ui; Uj = top_ev(tj) if Uj is None else Uj
    return float(((R.T @ Ui).T @ Uj).pow(2).sum() / K)
def spectrum(A):
    mu = A.mean(0); C = cen(A); w, V = torch.linalg.eigh(C.T @ C / (len(A) - 1)); return mu, w.clamp_min(0).sqrt()      # per-axis std along eigenvectors; surrogate uses Q instead of V
def haar(d, g):
    q, r = torch.linalg.qr(torch.randn(d, d, dtype=DT, device=dev, generator=g)); return q * torch.sign(torch.diagonal(r))
def make(mu, s, Q, Z): return mu + (Z * s) @ Q.T
gen = torch.Generator(device=dev); gen.manual_seed(21); gs = torch.Generator(device=dev); gs.manual_seed(11)
def Zn(n, d): return torch.randn(n, d, dtype=DT, device=dev, generator=gen)
def main():
    tw, prov = load(a.run, a.n_nets, "trained"); iw, _ = load(a.run, a.n_nets, "init"); xw, cprov = load(a.cross_run, a.n_nets, "trained"); W0 = tw[0][0].shape[0]
    x = torch.tensor(make_gmm_task(dim=W0, n_classes=prov["n_classes"], separation=prov["separation"], seed=prov["task_seed"]).sample(a.n_samples, np.random.default_rng(7))[0], dtype=DT, device=dev); n = len(x) // 2
    Lall = len(tw[0]); Ls = range(a.max_layers or Lall); out = {"config": dict(run=a.run, cross_run=a.cross_run, n_nets=a.n_nets, n_samples=a.n_samples, n_draw=a.n_draw, k=K, width=W0, layers=list(Ls))}
    P = [(i, j) for i in range(a.n_nets) for j in range(i + 1, a.n_nets)]
    for fam, ws in (("trained", tw), ("init", iw)):
        keys = ["true", "S_indep"] + (["S_shared", "transport", "full_scramble"] if fam == "trained" else []); res = {k: np.zeros((len(P), len(Ls))) for k in keys}
        acts = [fwd(w, x) for w in ws]
        for li, l in enumerate(Ls):
            A = [acts[i][l] for i in range(a.n_nets)]; sp = [spectrum(v) for v in A]; Ute = [top_ev(v[n:]) for v in A]
            for pi, (i, j) in enumerate(P):
                ai, aj = A[i], A[j]; res["true"][pi, li] = rec(ai[:n], aj[:n], ai[n:], aj[n:], Ute[i], Ute[j])
                if fam == "trained":
                    kk = next(k for k in [(j + t) % a.n_nets for t in range(1, a.n_nets)] if k != i and k != j)
                    u, _, vt = torch.linalg.svd(cen(ai[:n]).T @ cen(aj[:n])); R = u @ vt; res["transport"][pi, li] = float(((R.T @ Ute[i]).T @ Ute[kk]).pow(2).sum() / K)
                    res["full_scramble"][pi, li] = np.mean([rec(ai[:n], aj[:n][torch.randperm(n, generator=gs, device=dev)], ai[n:], aj[n:], Ute[i], Ute[j]) for _ in range(a.n_draw)])
                ind, sh = [], []
                for _ in range(a.n_draw):
                    Qi, Qj = haar(W0, gen), haar(W0, gen)
                    f = [make(*sp[i], Qi, Zn(n, W0)), make(*sp[j], Qj, Zn(n, W0))]; t = [make(*sp[i], Qi, Zn(n, W0)), make(*sp[j], Qj, Zn(n, W0))]; ind.append(rec(f[0], f[1], t[0], t[1]))
                    if fam == "trained":
                        Zf, Zt = Zn(n, W0), Zn(n, W0); sh.append(rec(make(*sp[i], Qi, Zf), make(*sp[j], Qj, Zf), make(*sp[i], Qi, Zt), make(*sp[j], Qj, Zt)))
                res["S_indep"][pi, li] = np.mean(ind)
                if fam == "trained": res["S_shared"][pi, li] = np.mean(sh)
            print(f"{fam} layer {l} done {time.time() - t0:.0f}s", flush=True)
        out[fam] = {k: v.mean(0).tolist() for k, v in res.items()}; out[fam + "_pairs"] = {k: v.tolist() for k, v in res.items()}
        del acts
        json.dump(out, open(f"{a.out}/sn2_partial.json", "w"))
    # cross-task: c10 twins vs c40 nets on c10 input, 8x8 ordered pairs, layers in the headline range only
    at = [fwd(w, x) for w in tw]; ax = [fwd(w, x) for w in xw]; ct, ci = [], []
    for l in [l for l in Ls if l >= 4]:
        t_, s_ = [], []
        for i in range(a.n_nets):
            for j in range(a.n_nets):
                ai, aj = at[i][l], ax[j][l]; t_.append(rec(ai[:n], aj[:n], ai[n:], aj[n:]))
                si, sj = spectrum(ai), spectrum(aj); Qi, Qj = haar(W0, gen), haar(W0, gen)
                f = [make(*si, Qi, Zn(n, W0)), make(*sj, Qj, Zn(n, W0))]; t = [make(*si, Qi, Zn(n, W0)), make(*sj, Qj, Zn(n, W0))]; s_.append(rec(f[0], f[1], t[0], t[1]))
        ct.append(float(np.mean(t_))); ci.append(float(np.mean(s_))); print(f"cross layer {l} {time.time() - t0:.0f}s", flush=True)
    out["cross_task"] = {"true": ct, "S_indep": ci, "layers": [l for l in Ls if l >= 4]}
    h0 = 4; med = lambda v: float(np.median(np.asarray(v)[h0:])); tr, ini = out["trained"], out["init"]
    H = dict(trained_true=med(tr["true"]), trained_S_indep=med(tr["S_indep"]), trained_S_shared=med(tr["S_shared"]), trained_full_scramble=med(tr["full_scramble"]), trained_transport=med(tr["transport"]),
             init_true=med(ini["true"]), init_S_indep=med(ini["S_indep"]), cross_true=float(np.median(ct)), cross_S_indep=float(np.median(ci)), chance=K / W0)
    out["headline_median_layers_4_15"] = H
    out["verdicts"] = {"SN2-1": abs(H["trained_S_indep"] - H["trained_full_scramble"]) <= 0.1, "SN2-2": (H["trained_true"] - H["trained_S_indep"] >= 0.2) and (H["init_true"] - H["init_S_indep"] <= 0.05),
        "SN2-3": H["trained_S_shared"] - H["trained_S_indep"] >= 0.1, "SN2-4": H["trained_true"] - H["trained_transport"] >= 0.2, "SN2-5": H["cross_true"] <= H["cross_S_indep"] + 0.05, "SN2-6": H["trained_S_indep"] < 0.5}
    json.dump(out, open(f"{a.out}/sn2.json", "w"), indent=1); print(json.dumps({k: out[k] for k in ("headline_median_layers_4_15", "verdicts")}, indent=1))
main()
