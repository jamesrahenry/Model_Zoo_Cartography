"""Post hoc to F5P1 (no predictions registered): does the k = 9 cutoff also produce 0.90 at 1024 x 16? Uses the locally stored p2_w1024_d16_c10 nets.
usage: python census/f5p_posthoc_1024.py     *Written: 2026-12-29 UTC*"""
import json
from datetime import datetime, timezone
import numpy as np
import f5p_lab as f
from f5p_lab import po

paths = sorted((f.REPO / "corpus" / "p2_w1024_d16_c10").glob("*.npz"))
prov = json.loads(paths[0].with_suffix(".json").read_text())
x = f.get_task(prov["task"], 1024).sample(8192, np.random.default_rng(7))[0].astype(np.float64)
ws = [[np.load(p)[f"w{l}"] for l in range(16)] for p in paths]
layers, ks, n = [4, 8, 12, 15], [8, 9, 10, 11, 12], 4096
acts = [{l: h for l, h in enumerate(f.forward_all_layers(w, x)) if l in layers} for w in ws]
out = {"nets": [p.name for p in paths], "n": len(x), "layers": {}}
for l in layers:
    te = [f.eig_desc(a[l][n:]) for a in acts]
    acc = {k: [] for k in ks}; cs = []; tc = []
    for i in range(len(ws)):
        for j in range(i + 1, len(ws)):
            R = f.rotation(acts[i][l][:n], acts[j][l][:n])
            for k in ks:
                acc[k].append(f.overlap(R, te[i][1], te[j][1], k))
            cs.append(np.linalg.svd((R.T @ te[i][1][:, :9]).T @ te[j][1][:, :9], compute_uv=False) ** 2)
            tc.append(f.transport_corr(R, acts[i][l][n:], acts[j][l][n:]))
    out["layers"][l] = {"overlap_by_k": {k: float(np.mean(v)) for k, v in acc.items()}, "cos2_at_9": np.mean(cs, axis=0).tolist(),
                        "transport_corr": float(np.mean(tc)), "var_share": (te[0][0][:12] / te[0][0].sum()).tolist()}
    print(l, {k: round(v, 3) for k, v in out["layers"][l]["overlap_by_k"].items()}, "cos2", [round(float(v), 3) for v in out["layers"][l]["cos2_at_9"]], "transport", round(out["layers"][l]["transport_corr"], 3), flush=True)
out["written_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
(f.REPO / "census" / "f5p_posthoc_1024.json").write_text(json.dumps(out, indent=1))
