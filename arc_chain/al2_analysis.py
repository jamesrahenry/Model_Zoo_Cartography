"""AL2 analysis (prereg/AL2_PREREG_SCALE_NORMALISED_ERG.md): ERG gap under N1/N2/N3 for grid-4 trained nets (+ inits), held-out Phase-2 families.
usage: python arc_chain/al2_analysis.py"""
import json, os, sys, itertools
import numpy as np
from scipy.stats import spearmanr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from spectral_fit import fit_alpha, erg_gap, scales
from mzc_toolkit.spectral import he_reference
M0 = he_reference(1024)[0]; NORMS = ("N1", "N2", "N3")
def table(E):                                   # E: [nets, layers, 1024] -> dict of arrays [nets*layers]
    out = {"alpha": [], "net": [], **{n: [] for n in NORMS}}
    for i, net in enumerate(E):
        for lam in net:
            sc = scales(lam, M0); ks, al, xmin, n = fit_alpha(lam)
            out["alpha"].append(al); out["net"].append(i)
            for nm in NORMS: s = sc[nm]; out[nm].append(erg_gap(lam * s, xmin * s))
    return {k: np.array(v) for k, v in out.items()}
def evaluate(tab, tabi=None):
    r = {}
    sg = {nm: tab[nm] >= 0 for nm in NORMS}
    r["ER1_sign_agreement"] = {f"{a}-{b}": float(np.mean(sg[a] == sg[b])) for a, b in itertools.combinations(NORMS, 2)}
    r["ER2_spearman_delta_alpha"] = {nm: float(spearmanr(tab[nm], tab["alpha"])[0]) for nm in NORMS}
    r["ER3_frac_delta>=0"] = {nm: float(np.mean(sg[nm])) for nm in NORMS}
    lo, hi = tab["alpha"] < 3, tab["alpha"] > 6
    r["ER4_median_abs_delta_alpha<3_vs_>6"] = {nm: [float(np.median(np.abs(tab[nm][lo]))) if lo.any() else None, float(np.median(np.abs(tab[nm][hi]))) if hi.any() else None] for nm in NORMS}
    near = tab["alpha"] < 2.5
    r["ER6_frac_abs_delta<0.25_given_alpha<2.5"] = {nm: (float(np.mean(np.abs(tab[nm][near]) < 0.25)) if near.any() else None) for nm in NORMS}
    r["n_layers"] = int(len(tab["alpha"])); r["n_alpha<2.5"] = int(near.sum())
    if tabi is not None: r["ER5_init_median_abs_delta"] = {nm: float(np.median(np.abs(tabi[nm]))) for nm in NORMS}
    return r
def verdicts(r):
    ok = lambda d, f: all(f(v) for v in d.values() if v is not None)
    return {"ER1": all(v >= 0.9 for v in r["ER1_sign_agreement"].values()), "ER2": ok(r["ER2_spearman_delta_alpha"], lambda v: v >= 0.5), "ER3": ok(r["ER3_frac_delta>=0"], lambda v: v >= 0.7),
            "ER4": all(a is not None and b is not None and a < b for a, b in r["ER4_median_abs_delta_alpha<3_vs_>6"].values()),
            "ER5": all(v >= 0.5 for v in r["ER5_init_median_abs_delta"].values()) if "ER5_init_median_abs_delta" in r else None,
            "ER6": all(v is not None and v >= 0.5 for v in r["ER6_frac_abs_delta<0.25_given_alpha<2.5"].values())}
res = {}
d = np.load(os.path.join(HERE, "results", "al2_eigs_grid4.npz")); tt, ti = table(d["trained"]), table(d["init"])
res["grid4"] = evaluate(tt, ti); res["grid4"]["verdicts"] = verdicts(res["grid4"])
hp = os.path.join(HERE, "results", "al2_eigs_heldout.npz")
if os.path.exists(hp):
    h = np.load(hp); ht = table(h["trained"]); res["heldout"] = evaluate(ht); res["heldout"]["verdicts_ungated"] = verdicts(res["heldout"])
json.dump(res, open(os.path.join(HERE, "results", "al2_erg_summary.json"), "w"), indent=1); print(json.dumps(res, indent=1))
