"""F5L1 (arc_chain/prereg/F5L1_PREREG_INPUT_LENGTH.md): input length as a controlled dial on the F5P2 nets.
usage: python census/f5l1_length.py --only RUN_ID   |   --verdicts     *Written: 2027-01-02 UTC*"""
import argparse, json
from pathlib import Path
import numpy as np
import f5p2_analysis as a
from f5p2_analysis import f

UNITS = Path.home() / "rosetta_data" / "mzc_f5" / "stage1" / "units"
OUT = a.HERE / "f5l1"
CVS = [0.0, 0.05, 0.1, 0.2, 0.4]
METRICS = ["transport", "cca", "cka", "knn"]


def factors(c, n, rng):
    s2 = np.log1p(c ** 2)
    return np.exp(np.sqrt(s2) * rng.standard_normal((n, 1)) - s2 / 2)


def instance(run_id):
    nets = a.load(UNITS / run_id)[0][:4]
    x, _, _ = a.inputs(nets[0][0]["task"])
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    rng = np.random.default_rng(13)
    s = {str(c): factors(c, len(x), rng) for c in CVS}
    s_other = factors(0.4, len(x), rng)
    conds = {str(c): (s[str(c)], s[str(c)]) for c in CVS} | {"indep0.4": (s["0.4"], s_other)}
    pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    n = len(x) // 2
    res = {}
    for fam, key in (("trained", "w"), ("init", "init_w")):
        acts = [{l: h / norm for l, h in a.acts_for(z, key, x).items()} for _, z in nets]
        for li, l in enumerate(a.LAYERS):
            for name, (si, sj) in conds.items():
                for p, (i, j) in enumerate(pairs):
                    A, B = acts[i][l] * si, acts[j][l] * sj
                    R = f.rotation(A[:n], B[:n])
                    v = {"transport": f.transport_corr(R, A[n:], B[n:]), "cca": f.heldout_cca(A[:n], B[:n], A[n:], B[n:]),
                         "cka": f.cka_debiased(A[n:], B[n:]), "knn": f.mutual_knn(f.knn_idx(A[n:n + 1500]), f.knn_idx(B[n:n + 1500]))}
                    for m in METRICS:
                        res.setdefault(f"{fam}/{name}/{m}", np.zeros((len(pairs), len(a.LAYERS))))[p, li] = v[m]
            print(run_id, fam, "layer", l, flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / f"{run_id}.json").write_text(json.dumps({k: float(np.mean(np.median(v, axis=1))) for k, v in res.items()}, indent=1))


def verdicts():
    R = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("f5s1_*.json"))}
    fam = lambda k: k.split("_")[1]
    init = lambda k, c: R[k][f"init/{c}/transport"]
    syn = [k for k in R if fam(k) in ("gmm", "hier", "teacher")]
    means = {m: {str(c): {g: float(np.mean([R[k][f"{m}/{c}/transport"] for k in R if fam(k) == g])) for g in sorted({fam(k) for k in R})} for c in CVS} for m in ("init", "trained")}
    V = {"L1": all(init(k, str(b)) >= init(k, str(c)) - 0.01 for k in R for c, b in zip(CVS, CVS[1:])),
         "L2": all(init(k, "0.2") >= 0.2 for k in syn),
         "L3": all(abs(R[k]["trained/0.4/transport"] - R[k]["trained/0.0/transport"]) <= 0.05 for k in syn),
         "L4": all(init(k, "indep0.4") <= 0.05 for k in R),
         "L5": all(max(means["init"][str(c)].values()) - min(means["init"][str(c)].values()) <= 0.15 for c in CVS)}
    out = {"instances": len(R), "verdicts": V, "family_means_transport": means}
    (OUT / "verdicts.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only")
    p.add_argument("--verdicts", action="store_true")
    args = p.parse_args()
    verdicts() if args.verdicts else instance(args.only)
