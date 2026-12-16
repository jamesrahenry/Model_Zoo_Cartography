"""
procrustes_scramble.py -- correspondence-scramble control for F5's Procrustes overlap.

Transplants P4's within-class row scramble (preprint_v2 s3.7) onto
procrustes_overlap.pair_layer_metrics. Only the FIT half of net j is permuted;
R is refit on that, and recovered overlap is read on the untouched TEST half.
Conditions per layer (mean over twin pairs):
  true         -- the existing F5 number (identity correspondence)
  within_class -- rows of net j's fit half permuted within task class
                  (class means preserved exactly; verified, max abs diff reported)
  full         -- rows permuted globally (destroys class structure too)
  raw          -- no rotation at all
  chance       -- K/d
Reading (see notes/2026-09-25): within_class >= true => metric is floor/inheritance.

Usage: python census/procrustes_scramble.py [--n-nets 8] [--n-samples 4096] [--n-perm 3]
*Written: 2026-12-16 UTC*
"""
from __future__ import annotations
import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "census"))
import procrustes_overlap as po
from procrustes_overlap import forward_all_layers, top_eigvecs, load_weights, get_task


def rec_overlap(fit_i, fit_j, test_i, test_j, k):
    u, _, vt = np.linalg.svd((fit_i - fit_i.mean(0)).T @ (fit_j - fit_j.mean(0)))
    R = u @ vt
    Ui, Uj = top_eigvecs(test_i, k), top_eigvecs(test_j, k)
    return float(np.sum(((R.T @ Ui).T @ Uj) ** 2) / k), float(np.sum((Ui.T @ Uj) ** 2) / k)


def within_class_perm(y, rng):
    idx = np.arange(len(y))
    out = idx.copy()
    for c in np.unique(y):
        m = np.where(y == c)[0]
        out[m] = rng.permutation(m)
    return out


def main(a):
    rng = np.random.default_rng(11)
    prov = json.loads(next((po.CORPUS_DIR / po.TWIN_RUN).glob("net_*.json")).read_text())
    task = get_task(prov["task"], 256)
    x, y = task.sample(a.n_samples, rng)
    x = x.astype(np.float64); y = np.asarray(y)
    n = len(x) // 2
    y_fit = y[:n]
    res = {}
    for fam in ("trained", "init"):
        ws = load_weights(po.TWIN_RUN, a.n_nets, fam)
        acts = [forward_all_layers(w, x) for w in ws]
        L = len(acts[0])
        rows = {k: [] for k in ("true", "within_class", "full", "raw")}
        mean_dev = 0.0
        for l in range(L):
            acc = {k: [] for k in rows}
            for i in range(a.n_nets):
                for j in range(i + 1, a.n_nets):
                    ai, aj = acts[i][l], acts[j][l]
                    fi, fj, ti, tj = ai[:n], aj[:n], ai[n:], aj[n:]
                    r, raw = rec_overlap(fi, fj, ti, tj, po.K)
                    acc["true"].append(r); acc["raw"].append(raw)
                    wc, fu = [], []
                    for _ in range(a.n_perm):
                        p = within_class_perm(y_fit, rng)
                        mean_dev = max(mean_dev, max(
                            float(np.abs(fj[y_fit == c].mean(0) - fj[p][y_fit == c].mean(0)).max())
                            for c in np.unique(y_fit)))
                        wc.append(rec_overlap(fi, fj[p], ti, tj, po.K)[0])
                        fu.append(rec_overlap(fi, fj[rng.permutation(n)], ti, tj, po.K)[0])
                    acc["within_class"].append(np.mean(wc)); acc["full"].append(np.mean(fu))
            for k in rows: rows[k].append(float(np.mean(acc[k])))
        rows["class_mean_max_abs_dev"] = mean_dev
        res[fam] = rows
        del acts
        print(fam, "done", flush=True)
    out = {"k": po.K, "n_nets": a.n_nets, "n_samples": a.n_samples, "n_perm": a.n_perm,
           "chance": po.K / 256, "conditions": res,
           "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}
    (REPO_ROOT / "census" / "procrustes_scramble.json").write_text(json.dumps(out, indent=2))
    sel = [0, 1, 2, 4, 8, 16, 24, 31]
    print("layer          " + " ".join(f"L{l:<6}" for l in sel))
    for fam in res:
        for k in ("true", "within_class", "full", "raw"):
            print(f"{fam[:3]}/{k:<12} " + " ".join(f"{res[fam][k][l]:<7.3f}" for l in sel))
        print(fam, "class-mean max dev:", res[fam]["class_mean_max_abs_dev"])

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n-nets", type=int, default=8)
    p.add_argument("--n-samples", type=int, default=4096)
    p.add_argument("--n-perm", type=int, default=3)
    main(p.parse_args())
