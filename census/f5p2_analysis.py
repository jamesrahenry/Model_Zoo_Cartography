"""F5P2 analysis (arc_chain/prereg/F5P2_PREREG_FAMILIES_256.md). One JSON per instance, then a verdict table.
usage: python census/f5p2_analysis.py --units DIR --out DIR --only f5s1_gmm_i0     (one instance; run several in parallel)
       python census/f5p2_analysis.py --units DIR --out DIR --verdicts
Choices fixed before any study net was analysed: image families take their shared inputs from the TEST split (CIFAR nets memorise
the train split); composition uses 24 random ordered triples; cross-instance pairs are net i of instance a with net i of instance a+1,
on a's input.     *Written: 2027-01-01 UTC*"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "train"))
os.environ.setdefault("MZC_DATA_FROM_HF", "1")
import f5p_lab as f
from procrustes_overlap import forward_all_layers
from run_activation_census import get_task
from procrustes_scramble import within_class_perm

LAYERS, N, DEPTH, D = [8, 12, 16, 20, 24, 28, 31], 4096, 32, 256
KS = [1, 2, 4, 6, 8, 9, 10, 11, 12, 16, 24]
METRICS = ["overlap9", "overlap10", "transport", "cca", "cka", "knn"]


def load(unit):
    nets = []
    for js in sorted(unit.glob("net_*.json")):
        prov = json.loads(js.read_text())
        nets.append((prov, js.with_suffix(".npz")))
    accs = np.array([p["final_val_acc"] for p, _ in nets])
    keep = [(p, z) for (p, z), a in zip(nets, accs) if a >= np.median(accs) - 0.02 and a >= 0.20]
    return keep, accs.tolist()


def weights(path, key):
    d = np.load(path)
    return [d[f"{key}{l}"] for l in range(DEPTH)]


def inputs(task_desc):
    """x, class labels, sub-cluster ids (hier only)"""
    task = get_task(task_desc, D)
    rng = np.random.default_rng(7)
    g = None
    if hasattr(task, "sample_full"):
        x, y, g = task.sample_full(N, rng)
    else:
        x, y = getattr(task, "sample_val", task.sample)(N, rng)
    return x.astype(np.float64), np.asarray(y), g


def acts_for(path, key, x):
    return {l: h for l, h in enumerate(forward_all_layers(weights(path, key), x)) if l in LAYERS}


def surrogate(spec, Q, n, rng):
    s = np.sqrt(spec)
    return (rng.standard_normal((n, len(s))) * s) @ Q.T, (rng.standard_normal((n, len(s))) * s) @ Q.T


def measure(fi, fj, ti, tj, R, Ui, Uj, knn_i, knn_j, perm_knn=None):
    return {"overlap9": f.overlap(R, Ui, Uj, 9), "overlap10": f.overlap(R, Ui, Uj, 10),
            "transport": f.transport_corr(R, ti, tj), "cca": f.heldout_cca(fi, fj, ti, tj),
            "cka": f.cka_debiased(ti, tj), "knn": f.mutual_knn(knn_i, knn_j, perm_knn)}


def instance(a):
    unit = Path(a.units) / a.only
    assert (unit / "DONE").exists(), f"{unit} is not complete"
    nets, accs = load(unit)
    out = {"run_id": a.only, "val_acc": accs, "n_included": len(nets)}
    if len(nets) < 8:
        save(a, out)
        return
    rng = np.random.default_rng(int.from_bytes(a.only.encode(), "little") % 2**32)
    x, y, g = inputs(nets[0][0]["task"])
    n, n_knn = N // 2, 1500
    M = len(nets)
    pairs = [(i, j) for i in range(M) for j in range(i + 1, M)]
    triples = [tuple(rng.choice(M, 3, replace=False)) for _ in range(24)]
    res = {}          # key -> array [pairs or triples, layers]

    def put(key, p, li, v, count):
        res.setdefault(key, np.zeros((count, len(LAYERS))))[p, li] = v

    for fam, wkey in (("trained", "w"), ("init", "init_w")):
        acts = [acts_for(z, wkey, x) for _, z in nets]
        for li, l in enumerate(LAYERS):
            A = [acts[i][l] for i in range(M)]
            fit = [f.eig_desc(v[:n]) for v in A]
            Ute = [f.eig_desc(v[n:])[1] for v in A]
            nb = [f.knn_idx(v[n:n + n_knn]) for v in A]
            sur = [surrogate(fit[i][0], f.haar(D, rng), n, rng) for i in range(M)]
            sU = [f.eig_desc(s[1])[1] for s in sur]
            snb = [f.knn_idx(s[1][:n_knn]) for s in sur]
            Rs, Rss = {}, {}
            for p, (i, j) in enumerate(pairs):
                fi, fj, ti, tj = A[i][:n], A[j][:n], A[i][n:], A[j][n:]
                R = Rs[(i, j)] = f.rotation(fi, fj)
                for m, v in measure(fi, fj, ti, tj, R, Ute[i], Ute[j], nb[i], nb[j]).items():
                    put(f"{fam}/true/{m}", p, li, v, len(pairs))
                (sfi, sti), (sfj, stj) = sur[i], sur[j]
                S = Rss[(i, j)] = f.rotation(sfi, sfj)
                for m, v in measure(sfi, sfj, sti, stj, S, sU[i], sU[j], snb[i], snb[j]).items():
                    put(f"{fam}/surrogate/{m}", p, li, v, len(pairs))
                if fam != "trained":
                    continue
                for k in KS:
                    put(f"ksweep/true/{k}", p, li, f.overlap(R, Ute[i], Ute[j], k), len(pairs))
                    put(f"ksweep/surrogate/{k}", p, li, f.overlap(S, sU[i], sU[j], k), len(pairs))
                F = f.predicted_floor(fit[i][0], fit[j][0], rng, 10)
                put("floor/abs_diff", p, li, abs(F - res["trained/surrogate/overlap9"][p, li]), len(pairs))
                perms = {"perm_full": (rng.permutation(n), rng.permutation(n), rng.permutation(n_knn)),
                         "perm_within": (within_class_perm(y[:n], rng), within_class_perm(y[n:], rng), within_class_perm(y[n:n + n_knn], rng))}
                if g is not None:
                    perms["perm_sub"] = (within_class_perm(g[:n], rng), within_class_perm(g[n:], rng), within_class_perm(g[n:n + n_knn], rng))
                for name, (pf, pt, pk) in perms.items():
                    f2, t2 = fj[pf], tj[pt]
                    R2 = f.rotation(fi, f2)
                    for m, v in measure(fi, f2, ti, t2, R2, Ute[i], f.eig_desc(t2)[1], nb[i], nb[j], pk).items():
                        put(f"trained/{name}/{m}", p, li, v, len(pairs))
            if fam == "trained":
                def rot(store, i, j):
                    return store[(i, j)] if i < j else store[(j, i)].T
                for t, (i, m, j) in enumerate(triples):
                    put("composition/composed", t, li, f.transport_corr(rot(Rs, i, m) @ rot(Rs, m, j), A[i][n:], A[j][n:]), len(triples))
                    put("composition/direct", t, li, f.transport_corr(rot(Rs, i, j), A[i][n:], A[j][n:]), len(triples))
                    put("composition/surrogate_composed", t, li, f.transport_corr(rot(Rss, i, m) @ rot(Rss, m, j), sur[i][1], sur[j][1]), len(triples))
            print(a.only, fam, "layer", l, flush=True)
        if fam == "trained":
            # cross-instance: same family, next instance's nets, this instance's input
            stem, idx = a.only.rsplit("_i", 1)
            other = Path(a.units) / f"{stem}_i{(int(idx) + 1) % 3}"
            if (other / "DONE").exists():
                onets, _ = load(other)
                count = min(M, len(onets))
                for c in range(count):
                    o = acts_for(onets[c][1], "w", x)
                    for li, l in enumerate(LAYERS):
                        ai, aj = acts[c][l], o[l]
                        R = f.rotation(ai[:n], aj[:n])
                        put("cross_instance/transport", c, li, f.transport_corr(R, ai[n:], aj[n:]), count)
        del acts
    # per pair: median over layers; per instance: mean over pairs
    out["summary"] = {k: float(np.mean(np.median(v, axis=1))) for k, v in res.items() if k != "floor/abs_diff"}
    out["summary"]["floor/abs_diff"] = float(np.median(res["floor/abs_diff"]))
    out["pair_sd"] = {k: float(np.std(np.median(v, axis=1))) for k, v in res.items()}
    out["per_layer"] = {k: v.mean(0).tolist() for k, v in res.items()}
    save(a, out)


def save(a, out):
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"{a.only}.json").write_text(json.dumps(out, indent=1))


def verdicts(a):
    R = {p.stem: json.loads(p.read_text()) for p in sorted(Path(a.out).glob("f5s1_*.json"))}
    ok = {k: v["summary"] for k, v in R.items() if "summary" in v}
    fam = lambda k: k.split("_")[1]
    ex = lambda s, who, m: s[f"{who}/true/{m}"] - s[f"{who}/surrogate/{m}"]
    rows, surv, q3 = {}, {}, {}
    for k, s in ok.items():
        te = ex(s, "trained", "transport")
        surv[k] = (s["trained/perm_within/transport"] - s["trained/perm_full/transport"]) / (s["trained/true/transport"] - s["trained/perm_full/transport"])
        # absent when the neighbouring instance was dropped; reported as null and left out of Q3
        cross = s["cross_instance/transport"] - s["trained/surrogate/transport"] if "cross_instance/transport" in s else None
        if cross is not None:
            q3[k] = cross <= 0.5 * te
        rows[k] = dict(n=R[k]["n_included"], transport_excess=te, cca_excess=ex(s, "trained", "cca"), init_transport_excess=ex(s, "init", "transport"),
                       init_cca_excess=ex(s, "init", "cca"), floor_abs_diff=s["floor/abs_diff"], cross_instance_excess=cross, within_class_survival=surv[k],
                       overlap9=s["trained/true/overlap9"], overlap10=s["trained/true/overlap10"], composed=s["composition/composed"], direct=s["composition/direct"],
                       surrogate_composed=s["composition/surrogate_composed"])
    mean_surv = {f_: float(np.mean([v for k, v in surv.items() if fam(k) == f_])) for f_ in {fam(k) for k in ok}}
    V = {"Q1": all(r["transport_excess"] >= 0.2 and r["cca_excess"] >= 0.2 and r["init_transport_excess"] <= 0.1 and r["init_cca_excess"] <= 0.1 for r in rows.values()),
         "Q2": all(r["floor_abs_diff"] <= 0.03 for r in rows.values()), "Q3": all(q3.values()),
         "Q4": all(mean_surv.get(f_, 9) < mean_surv.get("gmm", -9) for f_ in ("mnist", "fashion", "cifar")),
         "Q5": all(s["trained/perm_sub/transport"] - s["trained/perm_within/transport"] >= 0.05 for k, s in ok.items() if fam(k) == "hier"),
         "Q6": all(r["overlap10"] >= 0.97 for k, r in rows.items() if fam(k) == "gmm"),
         "Q7": all(r["composed"] >= r["direct"] - 0.05 and r["surrogate_composed"] <= 0.05 for r in rows.values())}
    out = {"instances_analysed": len(ok), "dropped": [k for k, v in R.items() if "summary" not in v], "rows": rows, "family_within_class_survival": mean_surv, "verdicts": V}
    (Path(a.out) / "verdicts.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--units", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--only")
    p.add_argument("--verdicts", action="store_true")
    a = p.parse_args()
    verdicts(a) if a.verdicts else instance(a)
