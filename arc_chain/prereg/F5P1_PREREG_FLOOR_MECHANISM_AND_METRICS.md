# F5P1: why the overlap has a floor, what the metric is calibrated to, and how other metrics behave

*Written: 2026-12-29 UTC (commit time gives the exact order), before `census/f5p_lab.py` has been run on anything. Work packages W1 and W2 of `notes/2026-12-28_f5-paper-plan.md`. Existing nets only (8 trained and init twins, `probe_d32_c10_head`, 256 x 32), which are discovery data; nothing here is the confirmatory study. Local CPU.*

## Derivation being tested
Centred activations A_i = Z_i Λ_i^½ V_i^T. The fitted rotation is the polar factor of A_i^T A_j = V_i Λ_i^½ (Z_i^T Z_j) Λ_j^½ V_j^T. With no real correspondence, G = Z_i^T Z_j / n is noise that tends to (i.i.d. Gaussian)/√n. The polar factor ignores scale, so the fitted rotation on noise does **not** become uniformly random, or vanish, as n grows. It pairs high-variance axes with high-variance axes. The floor is then
F(Λ_i, Λ_j) = E‖polar(Λ_i^½ X Λ_j^½)[:k, :k]‖²_F / k,  X i.i.d. N(0,1),
a function of the two spectra only.

## Setup
k = 9, N = 4096 shared task inputs (fit/test halves), layers {8, 12, 16, 20, 24, 28, 31}, headline = median over those layers of the mean over the 28 pairs. F is computed from fit-half covariance eigenvalues with 20 draws.

## W1 predictions
- **M1 (mechanism).** Per pair, F differs from the measured full-scramble value by <= 0.03 (median over pairs and layers), and from the spectrum surrogate by <= 0.03.
- **M2 (no decay with n).** The surrogate floor changes by <= 0.03 between n_fit = 1024 and n_fit = 65536.
- **M3 (spectrum shape).** Flat spectra give k/d within 0.01; power-law spectra λ_m ∝ m^-a give a floor that rises monotonically over a in {0, 0.5, 1, 2, 4}.

## Calibration predictions (synthetic pairs with measured spectra; independent random bases)
Score s = (value - floor) / (ceiling - floor), ceiling = the value with all top-k latents identical.
- **G1 (correlation is not read linearly).** With correlation ρ on all top-k latents, n_fit = 2048: s >= 0.8 already at ρ = 0.3.
- **G2 (more samples saturate it).** At n_fit = 65536: s >= 0.8 already at ρ = 0.1.
- **G3 (count of shared dimensions).** With m of the top k latents shared exactly (rest independent), s is monotone in m and within 0.1 of m/k at every m.
If G1-G2 pass, "75% of the way from floor to ceiling" cannot be read as an amount of sharing, and the paper must not say it.

## W2 predictions
Metrics: (a) the F5 subspace overlap; (b) held-out transport correlation tr((A_i R)^T A_j) / (‖A_i‖‖A_j‖) on the test half, R from the fit half; (c) debiased linear CKA; (d) held-out CCA on the top-k components (mean correlation); (e) mutual kNN, k_nn = 10, 1500 test samples.
Nulls: fit-only full scramble (as before); full permutation of both halves; spectrum surrogate; within-class permutation of both halves.
- **A1.** For (a), the three no-correspondence nulls agree within 0.03 (its test step never uses pairing).
- **A2.** For (b)-(e), full permutation and surrogate are within 0.02 of their chance value (0 for b-d; k_nn/N for e).
- **A3.** For every metric, trained minus surrogate is larger than init minus surrogate.
- **A4.** Share of the trained excess that survives within-class permutation, (within - full)/(true - full): >= 0.5 for (a), (b), (c); <= 0.25 for (e).

## Where the 0.90 comes from
- **K1.** The principal cos² between R^T U_i and U_j at the headline layers is not spread evenly: at least 8 of the 9 are >= 0.9 and the smallest is <= 0.4 (median over pairs and layers).
- Also reported, not predicted: true and surrogate overlap for k in {1, 2, 4, 6, 8, 9, 10, 12, 16, 24}.

## Commitments
Failed predictions first; thresholds frozen; deviations dated.
