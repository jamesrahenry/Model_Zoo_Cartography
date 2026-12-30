"""F5P1 (arc_chain/prereg/F5P1_PREREG_FLOOR_MECHANISM_AND_METRICS.md): floor mechanism, calibration and metric/null audit for F5.
usage: python census/f5p_lab.py [--smoke]     *Written: 2026-12-29 UTC*"""
import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "census"))
import procrustes_overlap as po
from procrustes_overlap import forward_all_layers, load_weights, get_task
from procrustes_scramble import within_class_perm

K, D = 9, 256
LAYERS = [8, 12, 16, 20, 24, 28, 31]
KS = [1, 2, 4, 6, 8, 9, 10, 12, 16, 24]


def cen(a):
    return a - a.mean(0)


def eig_desc(a):
    """covariance eigenvalues and eigenvectors, descending"""
    c = cen(a)
    w, v = np.linalg.eigh(c.T @ c / (len(a) - 1))
    return np.clip(w[::-1], 0, None), v[:, ::-1]


def polar(m):
    u, _, vt = np.linalg.svd(m)
    return u @ vt


def rotation(fi, fj):
    return polar(cen(fi).T @ cen(fj))


def overlap(R, Ui, Uj, k=K):
    return float(np.sum(((R.T @ Ui[:, :k]).T @ Uj[:, :k]) ** 2) / k)


def cos2(R, Ui, Uj):
    return np.linalg.svd((R.T @ Ui[:, :K]).T @ Uj[:, :K], compute_uv=False) ** 2


def predicted_floor(li, lj, rng, draws=20):
    si, sj = np.sqrt(li), np.sqrt(lj)
    return float(np.mean([np.sum(polar(si[:, None] * rng.standard_normal((len(si), len(sj))) * sj)[:K, :K] ** 2) / K for _ in range(draws)]))


def haar(d, rng):
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    return q * np.sign(np.diag(r))


def synth_pair(si, sj, Qi, Qj, n, rng, rho=0.0, m=K):
    """two activation matrices; latents 0..m-1 correlated rho, all others independent"""
    Zi, Zj = rng.standard_normal((n, len(si))), rng.standard_normal((n, len(sj)))
    Zj[:, :m] = rho * Zi[:, :m] + np.sqrt(1 - rho ** 2) * Zj[:, :m]
    return (Zi * si) @ Qi.T, (Zj * sj) @ Qj.T


def synth_overlap(li, lj, Qi, Qj, n, rng, rho=0.0, m=K):
    si, sj = np.sqrt(li), np.sqrt(lj)
    fi, fj = synth_pair(si, sj, Qi, Qj, n, rng, rho, m)
    ti, tj = synth_pair(si, sj, Qi, Qj, 2048, rng, rho, m)
    return overlap(rotation(fi, fj), eig_desc(ti)[1], eig_desc(tj)[1])


# ---- other metrics (all evaluated on the test half) ----
def transport_corr(R, ti, tj):
    a, b = cen(ti) @ R, cen(tj)
    return float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def cka_debiased(ti, tj):
    def gram(a):
        g = a @ a.T
        np.fill_diagonal(g, 0)
        return g

    def hsic(K_, L_):
        n = len(K_)
        return (np.sum(K_ * L_) + K_.sum() * L_.sum() / ((n - 1) * (n - 2)) - 2 * np.dot(K_.sum(0), L_.sum(0)) / (n - 2)) / (n * (n - 3))

    Kx, Ky = gram(cen(ti)), gram(cen(tj))
    return float(hsic(Kx, Ky) / np.sqrt(hsic(Kx, Kx) * hsic(Ky, Ky)))


def heldout_cca(fi, fj, ti, tj):
    out = []
    Vi, Vj = eig_desc(fi)[1][:, :K], eig_desc(fj)[1][:, :K]
    Pi, Pj = cen(fi) @ Vi, cen(fj) @ Vj
    Wi = np.linalg.qr(Pi)
    Wj = np.linalg.qr(Pj)
    u, _, vt = np.linalg.svd(Wi[0].T @ Wj[0])
    Bi, Bj = np.linalg.solve(Wi[1], u), np.linalg.solve(Wj[1], vt.T)
    a, b = cen(ti) @ Vi @ Bi, cen(tj) @ Vj @ Bj
    for c in range(K):
        out.append(np.corrcoef(a[:, c], b[:, c])[0, 1])
    return float(np.mean(out))


def knn_idx(a, knn=10):
    g = a @ a.T
    sq = np.diag(g)
    d = sq[:, None] + sq[None, :] - 2 * g
    np.fill_diagonal(d, np.inf)
    return np.argpartition(d, knn, axis=1)[:, :knn]


def mutual_knn(ni, nj, perm=None, knn=10):
    """neighbour sets of sample a in net i vs those of its partner in net j; perm re-pairs net j's samples"""
    if perm is not None:
        inv = np.argsort(perm)
        nj = inv[nj[perm]]
    n = len(ni)
    Mi = np.zeros((n, n), bool)
    Mj = np.zeros((n, n), bool)
    rows = np.arange(n)[:, None]
    Mi[rows, ni] = True
    Mj[rows, nj] = True
    return float(np.sum(Mi & Mj) / (n * knn))


def med_over_layers(store):
    """store[key][layer] = list over pairs -> median over layers of pair means"""
    return {k: float(np.median([np.mean(v[l]) for l in v])) for k, v in store.items()}


def main(a):
    rng = np.random.default_rng(29)
    nnets = 3 if a.smoke else 8
    layers = [8, 31] if a.smoke else LAYERS
    N = 1024 if a.smoke else 4096
    n_knn = 500 if a.smoke else 1500
    prov = json.loads(next((po.CORPUS_DIR / po.TWIN_RUN).glob("net_*.json")).read_text())
    task = get_task(prov["task"], D)
    x, y = task.sample(N, np.random.default_rng(7))
    x, y = x.astype(np.float64), np.asarray(y)
    n = N // 2
    pairs = [(i, j) for i in range(nnets) for j in range(i + 1, nnets)]
    out = {"config": dict(k=K, n_nets=nnets, N=N, layers=layers, n_knn=n_knn, smoke=a.smoke)}
    spectra = {}

    for fam in ("trained", "init"):
        ws = load_weights(po.TWIN_RUN, nnets, fam)
        acts = [{l: h for l, h in enumerate(forward_all_layers(w, x)) if l in layers} for w in ws]
        store, extra, kc, cs, mech = {}, {}, {}, [], []

        def put(key, l, v):
            store.setdefault(key, {}).setdefault(l, []).append(v)

        for l in layers:
            fit = [eig_desc(acts[i][l][:n]) for i in range(nnets)]
            te = [eig_desc(acts[i][l][n:]) for i in range(nnets)]
            nb = [knn_idx(acts[i][l][n:n + n_knn]) for i in range(nnets)]
            spectra[(fam, l)] = [f[0] for f in fit]
            for i, j in pairs:
                fi, fj, ti, tj = acts[i][l][:n], acts[j][l][:n], acts[i][l][n:], acts[j][l][n:]
                Ui, Uj = te[i][1], te[j][1]
                R = rotation(fi, fj)
                pf, pt = rng.permutation(n), rng.permutation(n)
                wf, wt = within_class_perm(y[:n], rng), within_class_perm(y[n:], rng)
                # surrogate with each net's spectrum, independent latents and bases
                si, sj = np.sqrt(fit[i][0]), np.sqrt(fit[j][0])
                Qi, Qj = haar(D, rng), haar(D, rng)
                sfi, sfj = synth_pair(si, sj, Qi, Qj, n, rng)
                sti, stj = synth_pair(si, sj, Qi, Qj, n, rng)
                Rs = rotation(sfi, sfj)
                sUi, sUj = eig_desc(sti)[1], eig_desc(stj)[1]
                conds = {"true": (fj, tj), "perm_full": (fj[pf], tj[pt]), "perm_within": (fj[wf], tj[wt])}
                for name, (f2, t2) in conds.items():
                    R2 = R if name == "true" else rotation(fi, f2)
                    put(f"overlap/{name}", l, overlap(R2, Ui, eig_desc(t2)[1]))
                    put(f"transport/{name}", l, transport_corr(R2, ti, t2))
                    put(f"cka/{name}", l, cka_debiased(ti, t2))
                    put(f"cca/{name}", l, heldout_cca(fi, f2, ti, t2))
                    perm = None if name == "true" else (rng.permutation(n_knn) if name == "perm_full" else within_class_perm(y[n:n + n_knn], rng))
                    put(f"knn/{name}", l, mutual_knn(nb[i], nb[j], perm))
                put("overlap/fit_only", l, overlap(rotation(fi, fj[pf]), Ui, Uj))
                put("overlap/surrogate", l, overlap(Rs, sUi, sUj))
                put("transport/surrogate", l, transport_corr(Rs, sti, stj))
                put("cka/surrogate", l, cka_debiased(sti, stj))
                put("cca/surrogate", l, heldout_cca(sfi, sfj, sti, stj))
                put("knn/surrogate", l, mutual_knn(knn_idx(sti[:n_knn]), knn_idx(stj[:n_knn])))
                F = predicted_floor(fit[i][0], fit[j][0], rng, 5 if a.smoke else 20)
                mech.append((abs(F - store["overlap/fit_only"][l][-1]), abs(F - store["overlap/surrogate"][l][-1]), F))
                cs.append(np.sort(cos2(R, Ui, Uj))[::-1])
                for k in KS:
                    kc.setdefault(("true", k), {}).setdefault(l, []).append(overlap(R, Ui, Uj, k))
                    kc.setdefault(("surrogate", k), {}).setdefault(l, []).append(overlap(Rs, sUi, sUj, k))
            print(fam, "layer", l, flush=True)
        mech = np.array(mech)
        out[fam] = {
            "metrics": med_over_layers(store),
            "per_layer": {key: {l: float(np.mean(v)) for l, v in d.items()} for key, d in store.items()},
            "mechanism": {"abs_F_minus_fit_scramble": float(np.median(mech[:, 0])), "abs_F_minus_surrogate": float(np.median(mech[:, 1])), "F": float(np.median(mech[:, 2]))},
            "principal_cos2_median": np.median(np.array(cs), axis=0).tolist(),
            "k_sweep": {w: {k: float(np.median([np.mean(v) for v in kc[(w, k)].values()])) for k in KS} for w in ("true", "surrogate")},
        }
        dump(out, a)

    # ---- M2, M3, G1-G3 on the trained spectra ----
    reps = [(l, i, j) for l in ([16] if 16 in layers else [8]) + ([] if a.smoke else [8, 31]) for i, j in ([(0, 1)] if a.smoke else [(0, 1), (2, 3), (4, 5), (6, 7)])]
    bases = [(haar(D, rng), haar(D, rng)) for _ in reps]

    def over_reps(n_fit, rho=0.0, m=K):
        vals = [synth_overlap(spectra[("trained", l)][i], spectra[("trained", l)][j], Qi, Qj, n_fit, rng, rho, m) for (l, i, j), (Qi, Qj) in zip(reps, bases)]
        return float(np.mean(vals))

    ns = [1024, 4096] if a.smoke else [1024, 4096, 16384, 65536]
    out["M2_floor_by_n"] = {str(v): over_reps(v) for v in ns}
    flat = np.ones(D)
    out["M3_flat"] = float(np.mean([synth_overlap(flat, flat, haar(D, rng), haar(D, rng), 2048, rng) for _ in range(4)]))
    out["M3_power"] = {}
    for al in [0, 0.5, 1, 2, 4]:
        lam = np.arange(1, D + 1, dtype=float) ** -al
        out["M3_power"][str(al)] = predicted_floor(lam, lam, rng)
    out["G_rho"] = {}
    for n_fit in ([2048] if a.smoke else [2048, 65536]):
        out["G_rho"][str(n_fit)] = {str(r): over_reps(n_fit, rho=r) for r in [0.0, 0.03, 0.1, 0.3, 0.6, 1.0]}
    out["G_m"] = {str(m): over_reps(2048, rho=1.0, m=m) for m in range(0, K + 1)}
    dump(out, a)
    print(json.dumps({f: out[f]["metrics"] for f in ("trained", "init")}, indent=1))
    print(json.dumps({k: out[k] for k in ("M2_floor_by_n", "M3_flat", "M3_power", "G_rho", "G_m")}, indent=1))
    for f in ("trained", "init"):
        print(f, out[f]["mechanism"], [round(v, 3) for v in out[f]["principal_cos2_median"]], out[f]["k_sweep"])


def dump(out, a):
    out["written_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    path = (Path(a.smoke_out) if a.smoke else REPO / "census" / "f5p_lab.json")
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-out", default="/home/jhenry/tmp/claude-1000/s/072665931298/scratchpad/f5p_smoke.json")
    main(p.parse_args())
