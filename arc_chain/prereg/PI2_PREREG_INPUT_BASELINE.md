# PI2 preregistration: is block-0 agreement shared input geometry or a learned shared subspace?

*Written: 2026-12-20 14:42 UTC, before any net's neighbours have been compared with an input-space baseline. Follows PI1 (`notes/2026-12-20_pi1-prh-instrument-on-zoo-result.md`): at 1024 x 16 trained twins already agree at block 0 (0.425) so PRH's E (mid minus first block) is about 0; cross-task trained nets read 0.008 at block 0, init twins 0.055. Speculation recorded there: the first layer collapses within-class variation into a few shared directions (within-class participation ratio 56 at layer 0 and 14 at layer 1, init 460 and 331), so layer-0 neighbour structure is a learned subspace, not the input's.*

## Question
Is the layer-0 (and later) neighbour structure of a trained net explained by the neighbour structure of the raw input, by the span of the class means, or by neither?

## Baselines (computed per sample set, N = 1500, rng seed 7, same inputs as PI1; class means removed as in PI1)
- **IN**: neighbours of the class-centred raw input x (k = 10, cosine on the centred Gram, self excluded).
- **CM9**: neighbours of the class-centred input projected onto the 9-dimensional span of the sample class means (means minus the grand mean; orthonormal basis by QR).
- **R9**: neighbours of the class-centred input projected onto a random 9-dimensional subspace (control; one draw, seed 5).
Overlap of a net layer with a baseline = mean over rows of |kNN_net(r) intersect kNN_baseline(r)| / k. Chance = k / (N - 1) = 0.0067 (class structure aside).

## Data
`probe_d32_c10_head` (256 x 32) and `p2_w1024_d16_c10` (1024 x 16), 8 twins each, trained and init; overlaps per net, per layer; reported as medians over the 8 nets. PI1's trained-twin agreement by layer (the 28-pair mean of the diagonal, in `census/pi1_prh_instrument.json`) is the comparison: layer 0 is 0.28 (256) and 0.42 (1024).

## Predictions (frozen now)
**PI2-1.** Trained layer-0 overlap with IN is below 0.5 x the trained-twin layer-0 agreement, at both shapes (below 0.14 at 256 and below 0.21 at 1024): twins' block-0 agreement is not the input's neighbourhood structure.
**PI2-2.** Init layer-0 overlap with IN is below 0.2 at 1024 (a random wide layer does not even preserve input neighbours at this n and dimension).
**PI2-3.** Trained layer-0 overlap with CM9 exceeds trained layer-0 overlap with R9 by at least 0.1, at both shapes (the learned subspace contains the class-mean directions).
**PI2-4.** At 1024, the trained-twin layer-0 agreement is not larger than 1.5 x the median trained layer-0 overlap with CM9 (i.e. the class-mean subspace accounts for most of block-0 agreement). A failure means twins share something at layer 0 that neither the input nor the class-mean span explains.

## Reading
PI2-1 and PI2-3 pass: block 0 of a trained net has already left input geometry and moved into a learned, task-aligned subspace, which is why subtracting it removes real agreement; PRH's embedding-layer baseline (shallow content before any block) is a different object and should not be assumed to behave like block 0. PI2-4 failing: the shared layer-0 structure is something finer than the class-mean span. PI2-1 failing: block-0 agreement is mostly input geometry and the speculation in PI1 was wrong.

## Commitments
Failed predictions first; thresholds frozen; deviations dated. Local CPU, 8 twins per shape, one baseline draw. Exploration phase; results in `notes/` and `census/pi2_input_baseline.json`. Not included: the nuisance-input-dimension test (it needs new training) and per-net agreement vs participation ratio.
