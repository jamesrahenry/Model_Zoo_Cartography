# SN1 preregistration: F5's Procrustes overlap against a spectrum-matched null (256-wide, CPU)

*Written: 2026-12-17 UTC (see commit time), before any surrogate overlap is computed. Line 4 (256-wide part) of `notes/2026-12-17_h200-test-plan.md`. Follows the 2026-12-16 scramble result (`notes/2026-12-16_f5-correspondence-scramble-result.md`: trained twins true 0.90, within-class 0.83-0.85, full scramble 0.54-0.62; init true 0.39 vs scrambled 0.37 at depth). The 1024-wide grid-4 version is a separate H200 job (SN2, preregistered when written).*

## Question
P4's strongest control replaces the models by independent random bases that carry each model's real activation spectrum. Does that surrogate reproduce F5's floor, and how much of the trained-twin overlap is left above it? Does the fitted rotation transport to other pairs?

## Data
`probe_d32_c10_head` (8 same-task twins, depth 32, width 256; same inputs, split and k = 9 as `census/procrustes_scramble.py`), trained and init; cross-task: the same twins vs `mnist_d32` nets (as `census/procrustes_overlap.py`). Layers 0..31; headline = median over layers 8..31.
## Surrogates (per net and layer, from the net's own activations A on the shared inputs)
Mean mu and covariance eigendecomposition C = U L U^T of A (full 256 dims). **S_indep:** A~ = mu + Z L^{1/2} Q^T with Z standard normal (n x 256), Q a fresh Haar-random orthogonal matrix, independent across nets, new draw for fit and test halves of the same net (so no per-sample correspondence exists). **S_shared:** the same but Z shared between the two nets of a pair (per-sample latent correspondence preserved, bases still independent; fit and test halves are separate draws with the same Z structure per pair). Everything downstream is identical to `pair_layer_metrics` (R from the centred cross-covariance of the fit half; recovered overlap on the test half; k = 9).
**Transport (out-of-basis):** for twin pairs (i, j) and (i, k), R_ij fit on the fit half of the pair (i, j) is applied to net k's test-half eigenvectors: overlap = ||U_i^T R_ij U_k||^2 / k.

## Predictions
**SN1.** For trained twins, |S_indep - full-scramble| <= 0.1 (median over layers 8..31): the floor is a spectrum effect.
**SN2.** True - S_indep >= 0.2 for trained twins and <= 0.05 for init twins (median over layers 8..31).
**SN3.** S_shared - S_indep >= 0.1 for trained twins (latent correspondence alone, with independent bases, still lifts the metric: the metric rewards shared latent structure, not a shared code).
**SN4.** Transport: in-pair overlap minus transport overlap >= 0.2 for trained twins (median over layers 8..31): the rotation is pair-specific.
**SN5.** Cross-task (c10 vs MNIST) true overlap <= S_indep + 0.05 (median over layers 8..31).

## Reading
SN1 + SN2 pass: F5's floor is the spectrum, and the trained-twin excess over it (>= 0.2) is real shared structure. SN1 fails: the scramble floor is something other than the spectrum, and the scramble and surrogate controls disagree, which would need a third control. SN3 passing without SN2's excess being class-level would mean latent structure, not code identity, is what the metric reads. SN4 failing would mean a single rotation serves all twins.

## Commitments
Failed predictions first; thresholds frozen; deviations dated. CPU only, 8 nets, 3 surrogate draws per pair-layer, seeds fixed (surrogates 21, 22, 23). No confidence intervals are computed beyond the spread over the 3 draws and 28 pairs, which is reported. Exploration phase; results in `notes/` and `census/procrustes_spectrum_null.json`.
