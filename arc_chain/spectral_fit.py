"""Shared spectral helpers (AL1 definitions): ESD of X = W^T W / N, power-law MLE tail fit with KS-minimising xmin, SETOL ERG gap under a scale convention."""
import numpy as np
N_DEFAULT = 1024
def esd(W, n=N_DEFAULT): return np.sort(np.linalg.eigvalsh(W.T @ W / n))[::-1]
def fit_alpha(lam):
    best = None
    for n in range(10, 513, 2):
        xmin = lam[n - 1]; t = lam[:n]; al = 1 + n / np.sum(np.log(t / xmin))
        if not np.isfinite(al): continue
        ts = t[::-1]; emp = np.arange(1, n + 1) / n; mod = 1 - (ts / xmin) ** (1 - al); ks = float(np.max(np.abs(emp - mod)))
        if best is None or ks < best[0]: best = (ks, float(al), float(xmin), n)
    return best                                                   # (ks, alpha, xmin_value, n_tail)
def erg_gap(lam, xmin):
    cs = np.cumsum(np.log(lam)); k = int(np.argmax(cs <= 0)) if np.any(cs <= 0) else len(lam) - 1
    return float((xmin - lam[k]) / xmin)
def scales(lam, m0, n=N_DEFAULT):
    return {"N0": 1.0, "N1": 1.0 / float(np.mean(lam)), "N2": 1.0 / float(np.median(lam)), "N3": n / m0 ** 2}
