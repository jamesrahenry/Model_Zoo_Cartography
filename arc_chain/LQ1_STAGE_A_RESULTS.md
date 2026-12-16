# LQ1 Stage A results: the live quarter on the 72 grid-4 nets

*Written: 2026-12-16 UTC (after the 2026-12-16 20:03 UTC preregistration `prereg/LQ1_PREREG_LIVE_QUARTER.md`, commit a55db37, plus amendment 1). Script `lq1_stage_a.py`; data `results/lq1_stage_a.json`, `results/lq1_stage_a_summary.json`. CPU, N(0, I) input; Stage B (H200) not yet run.*

## Failed predictions (first)
- **LQ1 failed.** dead_15 >= 0.5 holds in 55 of 72 trained nets (76%; needed 90%), and the init control failed outright: **inits are not near-fully alive**. dead_15 in the 72 inits is 0.45 to 0.49 (median 0.47), against the preregistered <= 0.05.
  The 17 failures are every 3000-step net with wd 0.72 or 2.15 (16) and one 3000-step wd 0 net.
- **LQ2 failed.** share_15 >= 0.9 in 49 of 72 trained nets (68%; needed 80%). The median is 0.972 (noise-subtracted 0.972), so the write-up's 96-99% holds for the typical net. The 23 failures are the same 3000-step cells (24 nets,
  of which 7 wd 0 sit just under 0.9).
- **LQ3 failed.** Median adjacent-layer Jaccard of the live sets is 0.144 for trained nets, the same as the inits (0.144) and the chance value for random 256-sets (0.143). The live set does **not** persist neuron-by-neuron
  between layers. Exceptions are the 60000-step nets (0.16 / 0.26 / 0.32 at wd 0 / 0.033 / 0.099), where it begins to.

## Passed
- **LQ4 passed (pooled).** The L2 norm of a neuron's incoming column (no data, no init) separates the live quarter with median AUC 0.747 (inits 0.510). The pooled pass hides a large spread: by cell AUC is 0.47 (3000 steps, wd 0) up to 0.995 (20000 steps, wd 0.3).

## What the failures say
1. **The "off" fraction is mostly depth, not training.** Median dead fraction by layer, inits: 0 at L0, 0.14 at L2, 0.28 at L4, 0.40 at L8, 0.47 at L15 (a deep random bias-free ReLU net already concentrates its mean activation on part of each layer). Trained: 0.58 at L1, about 0.8 from L4 to L14, 0.71 at L15.
   Training moves the figure from about 0.47 to 0.71-0.80 at L15; it does not switch off a layer that was alive. The write-up's wording ("training switches most of the layer off") overstates the training effect; "training roughly doubles an off fraction a deep random net already has" is what the data support.
2. **The error concentration is real and mostly a trained-and-converged phenomenon.** It is 0.97-1.00 in the 20000- and 60000-step cells and 0.73-0.88 at 3000 steps.
3. **The live quarter is a per-layer statement.** Its membership is not carried from layer to layer at the neuron level, which is consistent with the channel-turning relay of write-up fig. 1.
4. **Hypothesis, not tested:** weight decay shrinks the incoming columns of neurons that carry no gradient, which would explain LQ4's rise with wd (0.75 undecayed, 0.995 at wd 0.3) and make column norm a decay marker as much as a live-set marker.

## Not done / caveats
Init statistics come from 4096 samples (LQ1 init values are close to the 0.1 rms cut and could move with N; Stage B on 2^18 resolves this). No chain predictions on inits exist, so the LQ2 init control is not evaluated (amendment 1).
The 17-net write-up subset overlaps these 72 (disclosed in the preregistration). Cell-level numbers are descriptive; no thresholds were applied below the pooled level.
