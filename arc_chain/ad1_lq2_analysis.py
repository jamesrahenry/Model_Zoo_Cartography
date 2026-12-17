"""AD1 + LQ2 analysis (prereg/AD1_PREREG_ALPHA_DETECTOR.md, prereg/LQ2_PREREG_LIVE_QUARTER_ACROSS_FAMILIES.md), frozen thresholds, CPU.
Alpha = AL1 fit (spectral_fit.fit_alpha) with tail sizes 10..min(512, width/2) step 2 (the AL1 cap of 512 equals width/2 at 1024; extended proportionally for narrower nets: analysis-time deviation, dated 2026-12-17).
usage: python arc_chain/ad1_lq2_analysis.py [--root ~/rosetta_data/mzc_h200]"""
import json, os, sys, glob, argparse
import numpy as np
from multiprocessing import Pool
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")
ap = argparse.ArgumentParser(); ap.add_argument("--root", default=os.path.expanduser("~/rosetta_data/mzc_h200")); a = ap.parse_args()
AD = glob.glob(f"{a.root}/*ad1-spec/ad1/units")[0]; LQ = glob.glob(f"{a.root}/*lq2-fwdstats/lq2/units")[0]

def fit_alpha(lam, cap):
    lam = np.asarray(lam, float); best = None
    for n in range(10, min(cap, len(lam)) + 1, 2):
        xmin = lam[n - 1]
        if xmin <= 0: break
        t = lam[:n]; al = 1 + n / np.sum(np.log(t / xmin))
        if not np.isfinite(al): continue
        emp = np.arange(1, n + 1) / n; mod = 1 - (t[::-1] / xmin) ** (1 - al); ks = float(np.max(np.abs(emp - mod)))
        if best is None or ks < best[0]: best = (ks, float(al))
    return np.nan if best is None else best[1]
def alpha_layers(E):                     # E (D, width) eigenvalues, descending
    w = E.shape[1]; return np.array([fit_alpha(E[l], min(512, w // 2)) for l in range(E.shape[0])])
def med_alpha(al, D, lo=2): return float(np.nanmedian(al[lo:D - 1]))

def unit(fam):
    z = np.load(f"{AD}/{fam}/spec.npz"); meta = json.load(open(f"{AD}/{fam}/meta.json")); rows = []
    for i, nm in enumerate(z["names"]):
        D, w = z["eig_trained"].shape[1:]; at = alpha_layers(z["eig_trained"][i]); ai = alpha_layers(z["eig_init"][i]); m = meta[i]; tr = m["training"]
        wd = tr.get("weight_decay"); lr = tr.get("lr") or 0; steps = tr.get("steps") or 0
        rows.append(dict(fam=fam, name=str(nm), D=int(D), w=int(w), outcome=m["outcome"], lr=lr, wd=wd, steps=steps,
                         nla=(lr * wd * max(steps - 250, 0)) if wd is not None else 0.0, wd_known=wd is not None,
                         a_t=med_alpha(at, D), a_i=med_alpha(ai, D), a01_t=float(np.nanmedian(at[:2])), a01_i=float(np.nanmedian(ai[:2])),
                         cs_t=float(z["chain_trained"][i]), cs_i=float(z["chain_init"][i]), rho=float(z["rho_prime"][i]),
                         task=(m["task"] or {}).get("family")))
    return rows

if __name__ == "__main__":
    cache = f"{RES}/ad1_alpha_table.json"
    if os.path.exists(cache): R = json.load(open(cache))
    else:
        with Pool(20) as p: R = [r for rs in p.map(unit, sorted(os.listdir(AD)), chunksize=1) for r in rs]
        json.dump(R, open(cache, "w"))
    # calibration (grid 4)
    g = np.load(f"{RES}/al2_eigs_grid4.npz", allow_pickle=True); al1 = json.load(open(f"{RES}/al1_htsr_setol.json"))
    with Pool(20) as p:
        gt = p.map(alpha_layers, list(g["trained"])); gi = p.map(alpha_layers, list(g["init"]))
    gt_med = np.array([np.nanmedian(x) for x in gt]); gi_med = np.array([np.nanmedian(x) for x in gi])
    chk = np.array([np.median([v["alpha"] for v in r["trained"].values()]) for r in al1]); order = {str(r["run"]) + "__" + r["net"]: k for k, r in enumerate(al1)}
    t = float(np.percentile(gi_med, 1)); nla_g = np.array([r["nla"] for r in al1])
    nm = [str(x) for x in g["names"]]; idx = [order.get(n) for n in nm]
    ok = all(i is not None for i in idx); consist = float(np.max(np.abs(gt_med - chk[idx]))) if ok else None
    cal = dict(t=t, init_median=float(np.median(gi_med)), trained_median=float(np.median(gt_med)), n_names_matched=sum(i is not None for i in idx), max_abs_diff_vs_AL1=consist)
    # decay estimator: OLS log(nla+1) ~ median alpha over grid-4 trained
    sel = [i for i in range(len(gt_med)) if idx[i] is not None] if ok else range(len(gt_med))
    y = np.log(nla_g[idx] + 1) if ok else None
    if ok: b, c = np.polyfit(gt_med, y, 1); cal.update(ols_slope=float(b), ols_icpt=float(c))
    # held-out
    P2 = {"p2_w1024_d16_c10", "p2_w1024_d16_c25", "p2_w1024_d16_c40", "p2_w1024_d16_wd0_c10", "p2_w1024_d16_wd0_c40"}
    def evalset(rows, tag):
        out = {"tag": tag}; T = [r for r in rows if r["outcome"] != "stalled"]; I = rows   # inits of all nets (init is unlabelled by outcome)
        y = np.r_[np.ones(len(T)), np.zeros(len(I))]
        s = -np.r_[[r["a_t"] for r in T], [r["a_i"] for r in I]]
        out["n_trained"], out["n_init"] = len(T), len(I)
        out["AD1_auroc"] = float(roc_auc_score(y, s))
        tpr = float(np.mean([r["a_t"] < t for r in T])); fpr = float(np.mean([r["a_i"] < t for r in I])); out["AD2"] = dict(tpr=tpr, fpr=fpr)
        # AD3
        Tn = [r for r in T if r["nla"] > 0]
        if len(Tn) > 5 and b is not None:
            pred = b * np.array([r["a_t"] for r in Tn]) + c; true = np.log(np.array([r["nla"] for r in Tn]) + 1)
            out["AD3"] = dict(n=len(Tn), spearman=float(spearmanr(pred, true)[0]), per_width={int(w): float(spearmanr(*[ [x for x, r in zip(v, Tn) if r["w"] == w] for v in (pred, true)])[0]) for w in sorted({r["w"] for r in Tn}) if sum(r["w"] == w for r in Tn) >= 6})
        # AD4 at widths >= 128
        T4 = [r for r in T if r["w"] >= 128]; k = lambda r: max(2, r["w"] // 64) / r["w"]
        ch = np.array([r["cs_t"] >= 10 * k(r) for r in T4]); al = np.array([r["a_t"] < t for r in T4]); miss = ~ch
        out["AD4"] = dict(n=len(T4), chain_tpr=float(ch.mean()), chain_miss=int(miss.sum()), alpha_catches_chain_misses=float(al[miss].mean()) if miss.any() else None,
                          alpha_tpr=float(al.mean()), union_tpr=float((ch | al).mean()),
                          chain_fpr_init=float(np.mean([r["cs_i"] >= 10 * k(r) for r in rows if r["w"] >= 128])))
        # AD5
        s5 = -np.r_[[r["a01_t"] for r in T], [r["a01_i"] for r in I]]; out["AD5"] = dict(auroc_layers01=float(roc_auc_score(y, s5)), auroc_layers2plus=out["AD1_auroc"])
        # AD6
        gp = {}
        for key, fn in (("width", lambda r: r["w"]), ("depth", lambda r: r["D"])):
            for v in sorted({fn(r) for r in rows}):
                Tv = [r for r in T if fn(r) == v]; Iv = [r for r in I if fn(r) == v]
                if len(Tv) >= 6 and len(Iv) >= 6:
                    yy = np.r_[np.ones(len(Tv)), np.zeros(len(Iv))]; ss = -np.r_[[r["a_t"] for r in Tv], [r["a_i"] for r in Iv]]
                    gp[f"{key}={v}"] = dict(auroc=float(roc_auc_score(yy, ss)), n_t=len(Tv), n_i=len(Iv), tpr=float(np.mean([r["a_t"] < t for r in Tv])), fpr=float(np.mean([r["a_i"] < t for r in Iv])))
        out["AD6"] = gp
        return out
    held = [r for r in R if r["fam"] not in P2]
    AD = dict(calibration=cal, primary=evalset(held, "held-out, Phase-2 ERG families excluded"), incl_p2=evalset(R, "all corpus families"),
              no_comp=evalset([r for r in held if not r["fam"].startswith("comp_")], "held-out minus comp_ frozen-layer families"),
              n_wd_unknown=sum(not r["wd_known"] for r in R))
    json.dump(AD, open(f"{RES}/ad1_results.json", "w"), indent=1)
    # ---------------- LQ2
    byname = {(r["fam"], r["name"]): r for r in R}; L = []
    dead = lambda T: float(np.mean(T < 0.1 * np.sqrt(np.mean(T ** 2)))); jac = lambda A, B: len(set(A) & set(B)) / len(set(A) | set(B))
    for fam in sorted(os.listdir(LQ)):
        z = np.load(f"{LQ}/{fam}/fwd.npz"); S = z["stats"].astype(np.float64); meta = json.load(open(f"{LQ}/{fam}/meta.json"))
        for i, nm in enumerate(z["names"]):
            st = S[i]; D, w = st.shape[2], st.shape[3]; K = w // 4; r = byname.get((fam, str(nm)), {})
            mean = lambda c, l: st[c, 0, l]
            d_tn = [dead(mean(0, l)) for l in range(D)]; d_in = [dead(mean(1, l)) for l in range(D)]
            live = lambda c, l: np.argsort(mean(c, l))[-K:]
            Jl = [jac(live(0, l), live(0, l + 1)) for l in range(D - 1)]; Ji = [jac(live(1, l), live(1, l + 1)) for l in range(D - 1)]
            ov = jac(live(2, D - 1), live(0, D - 1)) if st.shape[0] > 2 else None
            ovf = (len(set(live(2, D - 1)) & set(live(0, D - 1))) / K) if st.shape[0] > 2 else None
            L.append(dict(fam=fam, name=str(nm), w=w, D=D, outcome=meta[i]["outcome"], task=(meta[i]["task"] or {}).get("family"), steps=r.get("steps"), dead_tr_last=d_tn[-1], dead_in_last=d_in[-1],
                          J_tr=float(np.mean(Jl)), J_in=float(np.mean(Ji)), overlap=ovf, a_t=r.get("a_t"), rho=r.get("rho")))
    json.dump(L, open(f"{RES}/lq2_net_table.json", "w"))
    fams = sorted({r["fam"] for r in L}); med = lambda v: float(np.median(v)); out = {}
    ser = ["b2_d8_c10", "b2_d16_c10", "probe_d32_c10_head", "b2_d48_c10", "b2_d64_c10"]
    out["LQ2-1"] = {f: dict(depth=[r["D"] for r in L if r["fam"] == f][0], med_init_dead_last=med([r["dead_in_last"] for r in L if r["fam"] == f]), n=sum(r["fam"] == f for r in L)) for f in ser if any(r["fam"] == f for r in L)}
    v = [out["LQ2-1"][f]["med_init_dead_last"] for f in ser if f in out["LQ2-1"]]; out["LQ2-1_monotone"] = bool(all(x < y for x, y in zip(v, v[1:]))); out["LQ2-1_ge03_at_d32plus"] = bool(all(out["LQ2-1"][f]["med_init_dead_last"] >= 0.3 for f in ser if f in out["LQ2-1"] and out["LQ2-1"][f]["depth"] >= 32))
    C = [r for r in L if r["outcome"] == "converged"]; out["LQ2-2"] = dict(n=len(C), frac_trained_gt_init=float(np.mean([r["dead_tr_last"] > r["dead_in_last"] for r in C])),
          per_family_below_90=[f for f in fams if any(r["fam"] == f for r in C) and np.mean([r["dead_tr_last"] > r["dead_in_last"] for r in C if r["fam"] == f]) < 0.9][:40])
    ev = [f for f in fams if sum(r["fam"] == f for r in L) >= 6]
    gf = [f for f in ev if any(r["fam"] == f and r["overlap"] is not None for r in L)]; ovm = {f: med([r["overlap"] for r in L if r["fam"] == f and r["overlap"] is not None]) for f in gf}
    out["LQ2-3"] = dict(n_fam=len(gf), frac_fam_ge07=float(np.mean([v >= 0.7 for v in ovm.values()])) if ovm else None, fam_overlap=ovm)
    sf = [f for f in ev if (lambda s: s is not None and s <= 30000)(next(r["steps"] for r in L if r["fam"] == f))]
    jm = {f: med([r["J_tr"] for r in L if r["fam"] == f]) for f in sf}; out["LQ2-4"] = dict(n_fam=len(sf), frac_within_005=float(np.mean([abs(v - 0.143) <= 0.05 for v in jm.values()])) if jm else None, median_J=jm,
          init_J_median=med([r["J_in"] for r in L]))
    grp = {}
    for r in L:
        if r["outcome"] != "stalled" and r["a_t"] is not None and r["rho"] is not None: grp.setdefault((r["w"], r["D"]), []).append(r)
    q5 = {f"{w}x{D}": dict(n=len(v), spearman=float(spearmanr([x["a_t"] for x in v], [x["rho"] for x in v])[0])) for (w, D), v in sorted(grp.items()) if len(v) >= 20}
    out["LQ2-5"] = dict(groups=q5, frac_le_m05=float(np.mean([g["spearman"] <= -0.5 for g in q5.values()])) if q5 else None)
    wser = ["b1_w64_c10", "b1_w128_c10", "probe_d32_c10_head", "b1_w512_c10"]
    out["LQ2-6"] = {f: dict(w=[r["w"] for r in L if r["fam"] == f][0], D=[r["D"] for r in L if r["fam"] == f][0], med_trained_dead_last=med([r["dead_tr_last"] for r in L if r["fam"] == f]), n=sum(r["fam"] == f for r in L)) for f in wser if any(r["fam"] == f for r in L)}
    out["LQ2-6_n_within_015_of_071"] = sum(abs(v["med_trained_dead_last"] - 0.71) <= 0.15 for v in out["LQ2-6"].values())
    out["n_nets"] = len(L); out["n_families"] = len(fams); out["task_families"] = sorted({str(r["task"]) for r in L})
    json.dump(out, open(f"{RES}/lq2_results.json", "w"), indent=1)
    print(json.dumps(AD, indent=1)); print(json.dumps(out, indent=1))
