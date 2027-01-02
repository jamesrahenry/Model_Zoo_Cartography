"""Post hoc to F5P2 (written after its verdicts; no predictions registered): is the untrained-net transport correlation on image
tasks carried by input length? Bias-free ReLU nets are homogeneous, so dividing activations by ||x|| equals feeding unit-length inputs.
6 nets per instance, same shared inputs as F5P2.  usage: python census/f5p2_posthoc_norm.py     *Written: 2027-01-02 UTC*"""
import json, os
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import f5p2_analysis as a
from f5p2_analysis import f

units = Path.home() / "rosetta_data" / "mzc_f5" / "stage1" / "units"
out = {}
for u in sorted(units.iterdir()):
    nets = a.load(u)[0][:6]
    x, _, _ = a.inputs(nets[0][0]["task"])
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    r = {"input_norm_cv": float(norm.std() / norm.mean())}
    for fam, key in (("trained", "w"), ("init", "init_w")):
        acts = [a.acts_for(z, key, x) for _, z in nets]
        for tag, div in (("raw", 1.0), ("unit_norm", norm)):
            vals = []
            for i in range(6):
                for j in range(i + 1, 6):
                    per = []
                    for l in a.LAYERS:
                        ai, aj = acts[i][l] / div, acts[j][l] / div
                        per.append(f.transport_corr(f.rotation(ai[:2048], aj[:2048]), ai[2048:], aj[2048:]))
                    vals.append(np.median(per))
            r[f"{fam}_{tag}"] = float(np.mean(vals))
    out[u.name] = r
    print(u.name, {k: round(v, 3) for k, v in r.items()}, flush=True)
out["written_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
(a.HERE / "f5p2" / "posthoc_norm.json").write_text(json.dumps(out, indent=1))
