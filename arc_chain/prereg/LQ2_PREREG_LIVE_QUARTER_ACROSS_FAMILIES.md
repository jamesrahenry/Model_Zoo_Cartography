# LQ2 preregistration: does the live-quarter picture hold across widths, depths, tasks and training length?

*Written: 2026-12-17 UTC (see commit time), before any non-grid-4 forward statistic is computed. Line 3 of `notes/2026-12-17_h200-test-plan.md`. Builds on LQ1 Stages A and B (grid 4, 1024 x 16, GMM): inits already ~47% off at layer 15, trained 71-80%, live set not carried neuron-to-neuron, live set independent of input law.*

## Data and measurement
H200 job (`mzc-lq2-fwdstats`, generalising `arc_chain/lq1_stage_b.py`): every corpus family on `james-ra-henry/MZC-Corpus` `corpus/` that stores its init. Per net, per layer: per-neuron mean, second moment, active fraction, for trained and init weights, under N(0, I) and under the net's own task input (task reconstructed from the provenance json via `census/run_activation_census.get_task`), 2^16 samples each. Plus: mean over layers 3..D-2 of rho' = ||W - W0||_F / ||W0||_F, and median alpha (AL1 definition) from the weights. Outputs a few hundred MB. Definitions: dead = fraction of neurons with mean < 0.1 rms of the layer's means; live set = the top quarter of neurons by mean; J = Jaccard of live sets between adjacent layers (chance 0.143 for quarter-sized random sets, any width); overlap = |live(task) intersect live(noise)| / |live|.
"Converged" families are those whose provenance outcome is `converged`; a family needs >= 6 nets to be evaluable.
Depth series (width 256, GMM, 10 classes): `b2_d8_c10`, `b2_d16_c10`, `probe_d32_c10_head`, `b2_d48_c10`, `b2_d64_c10` (the last two are partial/stalled; their inits count, their trained nets are reported but not gated).

## Predictions
**LQ2-1 (depth, inits).** The median last-layer dead fraction of inits rises monotonically across the depth series (8 < 16 < 32 < 48 < 64) and is >= 0.3 at depth >= 32.
**LQ2-2 (training adds off-ness).** In >= 90% of nets from converged families, the trained last-layer dead fraction exceeds that net's own init value.
**LQ2-3 (input independence).** The median task-vs-noise live-set overlap at the last layer is >= 0.7 in >= 90% of evaluable families.
**LQ2-4 (no persistence).** In >= 80% of evaluable families with <= 30000 training steps, |median J - 0.143| <= 0.05 (live-set membership is not carried between layers).
**LQ2-5 (alpha transfers).** Within each (width, depth) shape group having >= 20 trained nets pooled over families, Spearman(median alpha, rho') <= -0.5, in >= 80% of such groups.
**LQ2-6 (width).** The trained last-layer dead fraction is within 0.15 of its 1024 x 16 grid-4 value (0.71) in the width series `b1_w64_c10`, `b1_w128_c10`, `probe_d32_c10_head`, `b1_w512_c10` for >= 3 of 4 widths (reported with depth differences noted; not a claim of equivalence).

## Reading
Passes of LQ2-1..4 say the live-quarter picture is a general property of deep bias-free ReLU MLPs, not of grid 4. LQ2-1 failing means the ~47% init off-fraction is specific to depth 16 at 1024 wide. LQ2-5 failing says alpha's link to update size is family-specific.

## Limits
The frozen ARC chain exists only for 1024 x 16, so the chain-error share (LQ2 of the grid-4 line) is not repeated here. Task input for MNIST/Fashion families uses their whitened-MNIST task from provenance.

## Commitments
Failed predictions first; thresholds frozen; deviations dated. Exploration phase; results in `arc_chain/LQ2_RESULTS.md`.

## Amendment 1 (2026-12-17 UTC, before any LQ2 data exist)
1. The pod can only reach GitHub and HF, so the whitened-MNIST / Fashion-MNIST task input cannot be built there. Families with task family `mnist_whitened` / `fashion_whitened` get **noise input only**; LQ2-3 (task-vs-noise overlap) is evaluated on GMM families only. Everything else applies to all families.
2. Alpha and rho' are not recomputed by the forward-statistics job; they come from the AD1 spectrum-extraction job (same nets, same definitions) and are joined by net id in analysis. The job stores per-neuron mean and active fraction in float16 (not the second moment) to keep outputs a few hundred MB.
