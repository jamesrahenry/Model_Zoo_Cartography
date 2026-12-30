"""Post hoc to F5P1 (written after its results; no predictions registered).
(1) what the shared directions at depth are: between-class variance share and correlation with input norm of each top PC;
(2) how the zero-floor held-out metrics respond to the same synthetic rho and m sweeps as the F5 overlap.
usage: python census/f5p_posthoc.py     *Written: 2026-12-29 UTC*"""
import json
from datetime import datetime, timezone
import numpy as np
import f5p_lab as f
from f5p_lab import po, K, D


def main():
    rng = np.random.default_rng(31)
    prov = json.loads(next((po.CORPUS_DIR / po.TWIN_RUN).glob("net_*.json")).read_text())
    x, y = f.get_task(prov["task"], D).sample(4096, np.random.default_rng(7))
    x, y = x.astype(np.float64), np.asarray(y)
    norm = np.linalg.norm(x, axis=1)
    within_norm = norm - np.array([norm[y == c].mean() for c in range(10)])[y]
    ws = f.load_weights(po.TWIN_RUN, 8, "trained")
    acts = [{l: h for l, h in enumerate(f.forward_all_layers(w, x)) if l in f.LAYERS} for w in ws]
    out = {"directions": {}}
    for l in f.LAYERS:
        rows = []
        for i in range(8):
            a = f.cen(acts[i][l])
            lam, V = f.eig_desc(acts[i][l])
            P = a @ V[:, :12]
            means = np.stack([P[y == c].mean(0) for c in range(10)])
            between = 1 - (P - means[y]).var(0) / P.var(0)
            within = P - means[y]
            corr = [abs(np.corrcoef(within[:, c], within_norm)[0, 1]) for c in range(12)]
            rows.append((lam[:12] / lam.sum(), between, corr))
        out["directions"][l] = {name: np.median(np.array([r[t] for r in rows]), axis=0).tolist()
                                for t, name in enumerate(["var_share", "between_class_share", "abs_corr_within_input_norm"])}

    # synthetic response of zero-floor metrics, spectra of layer 16, four pairs
    reps = [(0, 1), (2, 3), (4, 5), (6, 7)]
    spec = [f.eig_desc(acts[i][16][:2048])[0] for i in range(8)]
    bases = [(f.haar(D, rng), f.haar(D, rng)) for _ in reps]

    def run(rho, m):
        acc = {"overlap": [], "transport": [], "cka": [], "cca": []}
        for (i, j), (Qi, Qj) in zip(reps, bases):
            si, sj = np.sqrt(spec[i]), np.sqrt(spec[j])
            fi, fj = f.synth_pair(si, sj, Qi, Qj, 2048, rng, rho, m)
            ti, tj = f.synth_pair(si, sj, Qi, Qj, 2048, rng, rho, m)
            R = f.rotation(fi, fj)
            acc["overlap"].append(f.overlap(R, f.eig_desc(ti)[1], f.eig_desc(tj)[1]))
            acc["transport"].append(f.transport_corr(R, ti, tj))
            acc["cka"].append(f.cka_debiased(ti, tj))
            acc["cca"].append(f.heldout_cca(fi, fj, ti, tj))
        return {k: float(np.mean(v)) for k, v in acc.items()}

    out["rho"] = {str(r): run(r, K) for r in [0.0, 0.1, 0.3, 0.6, 1.0]}
    out["m"] = {str(m): run(1.0, m) for m in range(K + 1)}
    out["written_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    (f.REPO / "census" / "f5p_posthoc.json").write_text(json.dumps(out, indent=1))
    for l in (8, 16, 31):
        print("layer", l, {k: [round(v, 3) for v in vs] for k, vs in out["directions"][l].items()})
    for sweep in ("rho", "m"):
        for key, v in out[sweep].items():
            print(sweep, key, {k: round(x_, 3) for k, x_ in v.items()})


main()
