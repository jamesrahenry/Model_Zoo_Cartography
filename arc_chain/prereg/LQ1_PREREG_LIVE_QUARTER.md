# LQ1 preregistration: the live quarter of a trained 1024 x 16 net

*Written: 2026-12-16 UTC (see commit time), before any live-quarter statistic is computed on the 72 grid-4 nets. Hopper t4b9971d4.*

## Why
The Phase 2 write-up (`WRITEUP_POST_2026-10-28.md`, fig. 2) says that in trained nets about three quarters of each layer is effectively off and 96-99% of the
frozen chain's error sits on the remaining ("live") quarter. That was measured on 17 nets, was not preregistered, and the 17 are a subset of the nets used here
(overlap is disclosed, not removed; the write-up numbers are the only prior). This file fixes definitions and thresholds first.

## Data (all N(0, I) input, the chain's own input law)
Grid 4: 72 nets (9 cells = steps {3000, 20000, 60000} x three weight-decay levels, 8 seeds, 1024 x 16, 10-class GMM). Per net: Monte Carlo truth
`truth["mean"]` (16 x 1024, per-neuron mean activation), its `se2`, and the frozen chain's prediction `pred` (16 x 1024). Own init (He, same seed) via `train_mlp_batched.init_stacked`.

## Definitions
For layer l: T = true mean activation per neuron, rms = sqrt(mean T^2). dead_l = fraction of neurons with T < 0.1 rms. Live set S_l = the 256 neurons with the largest T.
share_l = sum over S_l of (pred - T)^2 divided by the sum over all neurons. Jaccard J_l = |S_l intersect S_{l+1}| / |union| (chance for random 256-sets: 0.143).
Layers reported: all 16; the headline layer is 15 (last), as in the write-up.

## Stage A (existing data; CPU)
**LQ1 (off fraction).** dead_15 >= 0.5 in at least 90% of the 72 trained nets, AND dead_15 <= 0.05 in every one of the 72 inits.
**LQ2 (error concentration).** share_15 >= 0.9 in at least 80% of the trained nets. Control: on the inits share_15 is within 0.25 +/- 0.15 (error spread evenly; chance share = 0.25).
Also reported, not tested: the same share with the truth's own MC noise (`se2`) subtracted.
**LQ3 (persistence of the live set).** Median over trained nets and layers 3..14 of J_l is >= 0.3 (the neuron identities persist, not only the 16-direction relay); inits: median J_l <= 0.2.
**LQ4 (weights-only predictability).** Score each neuron of layer l by the L2 norm of its incoming column of W_l (no data, no init). The AUC of this score for membership in S_l,
median over trained nets and layers 3..14, is >= 0.7. Control: on inits the same AUC is within 0.5 +/- 0.05.

## Stage B (H200; written and committed before submission)
Forward the 72 trained nets and their inits on 2^18 N(0, I) inputs and 2^18 task-distribution inputs; store per-neuron mean, second moment and active fraction per layer (a few MB).
**LQ5 (input law).** At layer 15, |S_15(task) intersect S_15(N(0, I))| / 256 >= 0.7 in the median trained net.
**LQ6 (noise floor).** All of LQ1-LQ3 recomputed from the high-N truth keep their verdicts (a verdict flip is reported as a failure of the Stage A claim).

## Groups and reading
Cell-level breakdown (steps x wd) is reported but thresholds apply to the pooled 72. A group with fewer than 6 nets is not evaluable. LQ1-LQ2 pass: the live-quarter picture holds
beyond the 17 nets. LQ3 fails with LQ1-2 passing: the live set moves between layers, and "live quarter" is a per-layer statement only. LQ4 fails: the live set is not read off column norms; it needs data.

## Commitments
Failed predictions are listed first. No threshold changes after seeing data; deviations labelled. Stage B is not run until Stage A is reported.

## Amendment 1 (2026-12-16 UTC, before Stage A was run)
The LQ2 init control needs the chain's prediction on each init, and only one init (seed 777) has one; running the chain on 72 inits is not part of Stage A. The LQ2 init control is therefore
dropped from Stage A (LQ2's trained-net criterion is unchanged) and is evaluated on the seed-777 init only if its prediction files are at hand, labelled n=1. For the inits, the live set and
dead fraction (LQ1, LQ3, LQ4 controls) come from a CPU forward on 4096 N(0, I) inputs, not from stored truth. Nothing else changes.
