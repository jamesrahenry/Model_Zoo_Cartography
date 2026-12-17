"""SN1 (arc_chain/prereg/SN1_PREREG_F5_SPECTRUM_NULL_256.md): F5's Procrustes overlap against spectrum-matched surrogates (P4's control), plus pair-transport.
usage: python census/procrustes_spectrum_null.py [--n-nets 8] [--n-samples 4096] [--n-draw 3]   *Written: 2026-12-17 UTC*"""
import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(REPO / "census"))
import procrustes_overlap as po
from procrustes_overlap import forward_all_layers, top_eigvecs, load_weights, get_task
from procrustes_scramble import rec_overlap
K = po.K

def spectrum(A):
    mu = A.mean(0); _, S, Vt = np.linalg.svd(A - mu, full_matrices=False); return mu, S / np.sqrt(len(A) - 1)
def haar(d, rng):
    q, r = np.linalg.qr(rng.standard_normal((d, d))); return q * np.sign(np.diag(r))
def make(mu, s, Q, Z): return mu + (Z * s) @ Q.T
def main(a):
    rng = np.random.default_rng(7)
    prov = json.loads(next((po.CORPUS_DIR / po.TWIN_RUN).glob("net_*.json")).read_text()); task = get_task(prov["task"], 256)
    x, _ = task.sample(a.n_samples, rng); x = x.astype(np.float64); n = len(x) // 2
    sr = np.random.default_rng(21); out = {}
    def pairs(m): return [(i, j) for i in range(m) for j in range(i + 1, m)]
    for fam in ("trained", "init"):
        ws = load_weights(po.TWIN_RUN, a.n_nets, fam); acts = [forward_all_layers(w, x) for w in ws]; L = len(acts[0]); P = pairs(a.n_nets)
        res = {k: np.zeros((len(P), L)) for k in ("true", "S_indep", "S_shared", "transport")}
        for l in range(L):
            spec = [spectrum(acts[i][l]) for i in range(a.n_nets)]
            for pi, (i, j) in enumerate(P):
                ai, aj = acts[i][l], acts[j][l]; r, _ = rec_overlap(ai[:n], aj[:n], ai[n:], aj[n:], K); res["true"][pi, l] = r
                if fam == "trained":
                    kk = next(k for k in [(j + t) % a.n_nets for t in range(1, a.n_nets)] if k != i and k != j); ak = acts[kk][l]
                    u, _, vt = np.linalg.svd((ai[:n] - ai[:n].mean(0)).T @ (aj[:n] - aj[:n].mean(0))); R = u @ vt
                    res["transport"][pi, l] = float(np.sum(((R.T @ top_eigvecs(ai[n:], K)).T @ top_eigvecs(ak[n:], K)) ** 2) / K)
                ind, sh = [], []
                for _ in range(a.n_draw):
                    Qi, Qj = haar(256, sr), haar(256, sr)
                    f = [make(*spec[i], Qi, sr.standard_normal((n, 256))), make(*spec[j], Qj, sr.standard_normal((n, 256)))]
                    t = [make(*spec[i], Qi, sr.standard_normal((n, 256))), make(*spec[j], Qj, sr.standard_normal((n, 256)))]
                    ind.append(rec_overlap(f[0], f[1], t[0], t[1], K)[0])
                    if fam == "trained":
                        Zf, Zt = sr.standard_normal((n, 256)), sr.standard_normal((n, 256))
                        sh.append(rec_overlap(make(*spec[i], Qi, Zf), make(*spec[j], Qj, Zf), make(*spec[i], Qi, Zt), make(*spec[j], Qj, Zt), K)[0])
                res["S_indep"][pi, l] = np.mean(ind)
                if fam == "trained": res["S_shared"][pi, l] = np.mean(sh)
            print(fam, "layer", l, flush=True)
        out[fam] = {k: v.mean(0).tolist() for k, v in res.items()}; out[fam + "_pair_sd_headline"] = {k: float(np.std(np.median(v[:, 8:], axis=1))) for k, v in res.items()}
        del acts
    # cross-task: trained c10 twins vs mnist nets on the shared task input; S_indep from each net's own activations
    tw = load_weights(po.TWIN_RUN, a.n_nets, "trained"); mw = load_weights(po.CROSS_RUN, a.n_nets, "trained")
    at = [forward_all_layers(w, x) for w in tw]; am = [forward_all_layers(w, x) for w in mw]; ct, ci = np.zeros(24), np.zeros(24)
    for li, l in enumerate(range(8, 32)):
        t_, s_ = [], []
        for i in range(a.n_nets):
            for j in range(a.n_nets):
                ai, aj = at[i][l], am[j][l]; t_.append(rec_overlap(ai[:n], aj[:n], ai[n:], aj[n:], K)[0])
                si, sj = spectrum(ai), spectrum(aj); Qi, Qj = haar(256, sr), haar(256, sr)
                f = [make(*si, Qi, sr.standard_normal((n, 256))), make(*sj, Qj, sr.standard_normal((n, 256)))]; t2 = [make(*si, Qi, sr.standard_normal((n, 256))), make(*sj, Qj, sr.standard_normal((n, 256)))]
                s_.append(rec_overlap(f[0], f[1], t2[0], t2[1], K)[0])
        ct[li], ci[li] = np.mean(t_), np.mean(s_); print("cross layer", l, flush=True)
    out["cross_task"] = {"true": ct.tolist(), "S_indep": ci.tolist(), "layers": list(range(8, 32))}
    sc = json.loads((REPO / "census" / "procrustes_scramble.json").read_text())["conditions"]["trained"]["full"]
    med = lambda v: float(np.median(np.asarray(v)[8:])); tr, ini = out["trained"], out["init"]
    out["headline_median_layers_8_31"] = {"trained_true": med(tr["true"]), "trained_S_indep": med(tr["S_indep"]), "trained_S_shared": med(tr["S_shared"]), "trained_full_scramble": med(sc),
        "trained_transport": med(tr["transport"]), "init_true": med(ini["true"]), "init_S_indep": med(ini["S_indep"]), "cross_true": float(np.median(ct)), "cross_S_indep": float(np.median(ci))}
    h = out["headline_median_layers_8_31"]
    out["verdicts"] = {"SN1": abs(h["trained_S_indep"] - h["trained_full_scramble"]) <= 0.1, "SN2": (h["trained_true"] - h["trained_S_indep"] >= 0.2) and (h["init_true"] - h["init_S_indep"] <= 0.05),
        "SN3": h["trained_S_shared"] - h["trained_S_indep"] >= 0.1, "SN4": h["trained_true"] - h["trained_transport"] >= 0.2, "SN5": h["cross_true"] <= h["cross_S_indep"] + 0.05}
    out["written_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"); out["k"] = K; out["n_nets"] = a.n_nets
    (REPO / "census" / "procrustes_spectrum_null.json").write_text(json.dumps(out, indent=1)); print(json.dumps({k: out[k] for k in ("headline_median_layers_8_31", "verdicts")}, indent=1))
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--n-nets", type=int, default=8); p.add_argument("--n-samples", type=int, default=4096); p.add_argument("--n-draw", type=int, default=3); main(p.parse_args())
