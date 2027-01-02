"""F5P3 (arc_chain/prereg/F5P3_PREREG_SCATTERED_CLUSTERS.md): cluster decoding by depth and twin agreement on the scatter task.
usage: python census/f5p3_analysis.py --only RUN_ID   |   --verdicts     *Written: 2027-01-02 UTC*"""
import argparse, json
from pathlib import Path
import numpy as np
import f5p2_analysis as a
from f5p2_analysis import f
from procrustes_overlap import forward_all_layers

UNITS = Path.home() / "rosetta_data" / "mzc_f5" / "stage1b" / "units"
OUT = a.HERE / "f5p3"
LAYERS = [0, 1, 2, 4, 6, 8, 12, 16, 20, 24, 28, 31]
N_FIT, N_TEST = 8192, 4096


def probe(H, y, g):
    """ridge probe per class telling its clusters apart; accuracy on the test part"""
    right = total = 0
    for c in range(10):
        tr, te = np.where(y[:N_FIT] == c)[0], N_FIT + np.where(y[N_FIT:] == c)[0]
        ids = np.unique(g[tr])
        X = H[tr] - H[tr].mean(0)
        T = (g[tr][:, None] == ids[None, :]).astype(float)
        T0 = T.mean(0)
        G = X.T @ X
        W = np.linalg.solve(G + (0.1 * np.trace(G) / len(G) + 1e-12) * np.eye(len(G)), X.T @ (T - T0))
        pred = ids[((H[te] - H[tr].mean(0)) @ W + T0).argmax(1)]
        right += int((pred == g[te]).sum())
        total += len(te)
    return right / total


def instance(run_id):
    nets = a.load(UNITS / run_id)[0]
    task = a.get_task(nets[0][0]["task"], a.D)
    x, y, g = task.sample_full(N_FIT + N_TEST, np.random.default_rng(7))
    x = x.astype(np.float64)
    rng = np.random.default_rng(17)
    out = {"run_id": run_id, "layers": LAYERS, "val_acc": a.load(UNITS / run_id)[1], "n_included": len(nets)}
    for fam, key in (("trained", "w"), ("init", "init_w")):
        acts = [{l: h for l, h in enumerate(forward_all_layers(a.weights(z, key), x)) if l in LAYERS} for _, z in nets]
        out[f"{fam}_decoding"] = [[probe(acts[i][l], y, g) for l in LAYERS] for i in range(len(nets))]
        if fam == "trained":
            n = 2048
            # twin agreement on the first 4096 inputs, fit/test halves
            agree = {k: np.zeros((6, len(LAYERS))) for k in ("true", "perm_class", "perm_cluster")}
            pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
            perms = {"true": (np.arange(n), np.arange(n)),
                     "perm_class": (f.within_class_perm(y[:n], rng), f.within_class_perm(y[n:2 * n], rng)),
                     "perm_cluster": (f.within_class_perm(g[:n], rng), f.within_class_perm(g[n:2 * n], rng))}
            for li, l in enumerate(LAYERS):
                for p, (i, j) in enumerate(pairs):
                    A, B = acts[i][l][:2 * n], acts[j][l][:2 * n]
                    for name, (pf, pt) in perms.items():
                        agree[name][p, li] = f.transport_corr(f.rotation(A[:n], B[:n][pf]), A[n:], B[n:][pt])
            out["agreement"] = {k: v.mean(0).tolist() for k, v in agree.items()}
        print(run_id, fam, flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / f"{run_id}.json").write_text(json.dumps(out, indent=1))


def verdicts():
    R = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("f5s3_*.json"))}
    rows = {}
    for k, v in R.items():
        D = np.array(v["trained_decoding"])
        mean = D.mean(0)
        half = []
        for d in D:
            p = int(d.argmax())
            mid = d[p] - (d[p] - d[-1]) / 2
            half.append(next(i for i in range(p, len(d)) if d[i] <= mid))
        early = [i for i, l in enumerate(LAYERS) if l <= 8]
        gap = float(np.mean([v["agreement"]["perm_cluster"][i] - v["agreement"]["perm_class"][i] for i in early]))
        rows[k] = dict(median_val=float(np.median(v["val_acc"])), peak=float(mean.max()), peak_layer=LAYERS[int(mean.argmax())],
                       last=float(mean[-1]), fall=float(mean.max() - mean[-1]), half_positions=half, early_gap=gap)
    s2 = {k: r["peak"] >= 0.7 and r["fall"] >= 0.15 for k, r in rows.items()}
    V = {"S1": all(r["median_val"] >= 0.75 for r in rows.values()), "S2": all(s2.values()),
         "S3": all(r["early_gap"] >= 0.05 for r in rows.values()),
         "S4": all(max(r["half_positions"]) - min(r["half_positions"]) <= 2 for k, r in rows.items() if s2[k]) if any(s2.values()) else None}
    out = {"verdicts": V, "rows": rows}
    (OUT / "verdicts.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only")
    p.add_argument("--verdicts", action="store_true")
    args = p.parse_args()
    verdicts() if args.verdicts else instance(args.only)
