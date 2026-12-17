# AL2 preregistration: SETOL's ERG condition under scale-normalised ERG gap

*Written: 2026-12-17 UTC (see commit time), before any normalised ERG gap is computed. Line 1 of `notes/2026-12-17_h200-test-plan.md`. Follows AL1 (`AL1_RESULTS.md`), whose AL6 was degenerate: at stored scale every layer has lambda_max < 1, so the log-sum condition holds from the first term and delta_ERG reduces to a function of the fitted tail start.*

## Question
SETOL (arXiv 2507.17912) says an ideal layer has tail eigenvalues with sum ln(lambda) = 0 (det X = 1) where alpha = 2, and that delta = lambda_xmin - lambda_(det=1) closes as alpha approaches 2 from above. Is that testable and true on trained MLP layers once the stored-scale degeneracy is removed?

## Definitions (fixed here)
X = W^T W / N, N = 1024; alpha, xmin from the AL1 fit (continuous power-law MLE, KS-minimising xmin over tail sizes 10..512, step 2; code `al1_htsr_setol.py`). Three scale conventions, applied to the eigenvalues before the ERG step (alpha and xmin's rank are scale-invariant; only lambda values move):
- **N1** (mean-1): X / mean(eig X). **N2** (median-1): X / median(eig X). **N3** (He-referenced): X / (m0^2 / N) with m0 the median singular value of a He-Gaussian 1024 x 1024 matrix (`mzc_toolkit.spectral.he_reference`): a fresh layer's bulk sits near 1, a decayed layer's bulk stays shrunk.
lambda_ERG = eigenvalue at which the cumulative sum of ln(lambda), largest first, first becomes <= 0 (if the sum never becomes <= 0 within the spectrum, lambda_ERG = smallest eigenvalue). delta = (xmin_value - lambda_ERG) / xmin_value with xmin_value scaled the same way.
Layers L2..L14 (13 per net). Trained set: the 72 grid-4 nets. Controls: their 72 inits. Held-out set: the 40 nets of Phase-2 corpus families `p2_w1024_d16_c10`, `_c25`, `_c40`, `_wd0_c10`, `_wd0_c40` (8 nets each), fetched one family at a time from HF `james-ra-henry/MZC-Corpus` and deleted after use (local disk is tight).

## Predictions (each evaluated under each of N1, N2, N3 separately, on the 72 trained grid-4 nets pooled over layers; held-out set reported with the same thresholds)
**ER1 (scale robustness).** The sign of delta agrees between every pair of conventions in >= 90% of trained layers.
**ER2 (SETOL's link).** Spearman(delta, alpha) >= 0.5.
**ER3 (sign).** delta >= 0 in >= 70% of trained layers (the paper's "alpha stays above 2 and so does the gap").
**ER4 (approach to zero).** Median |delta| of layers with alpha < 3 is smaller than the median |delta| of layers with alpha > 6.
**ER5 (inits).** In the inits, median |delta| >= 0.5.
**ER6 (crossing).** Among trained layers with alpha < 2.5, the fraction with |delta| < 0.25 is >= 50% (the condition "holds" where alpha is near 2).
A prediction counts as passed only if it holds under all three conventions. Held-out: reported per prediction, not gated.

## Reading
All of ER1-ER4 pass: SETOL's ERG condition is testable and consistent on a non-SOTA family. ER1 fails: the condition depends on the scale convention in practice, which is itself the result (the paper's weight normalisation then matters and must be matched). ER2-ER4 fail with ER1 passing: the ERG link is specific to the paper's setting.

## Commitments
Failed predictions first; thresholds frozen; deviations dated and labelled. CPU only. Exploration phase: results in `arc_chain/AL2_RESULTS.md`; no write-up edited. Eigenvalues saved to `results/al2_eigs_*.npz` for reuse by AL3 (detector) and later lines.
