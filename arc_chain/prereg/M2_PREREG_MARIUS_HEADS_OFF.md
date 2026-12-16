# M2 preregistration: are Marius's learned heads what breaks his estimator on trained nets?

*Written: 2026-10-29 17:24 UTC, before any variant run. M1 (`M1_PREREG_MARIUS_ON_TRAINED.md`, 8ac6a4ae...): his estimator's relative error on trained nets is 0.08-0.21 in all nine grid-4 cells
(7-44x our chain's), coherent, and large even without decay. Hypothesis (James): his estimator is specialised to ARC's random MLPs; ours is more generic.*

## Test
Switch off his learned components exactly as his own ablation script does for the variant `all_learned_off` (registry overrides `r8_output_scale = [0,0,0]`, `k21_slot_v2e_lambda = 0`,
`joint_amplitude = 0`, plus his source patch zeroing the geometry output scale), using `phase2/harness/marius_variant_runner.py`, which copies his override and patch logic and setup call (width 1024, depth 16,
seed 0, api_version v2-phase2). Nothing is retrained. Variants: `base` (unmodified; must reproduce the earlier `pred_any.py` output) and `all_learned_off`.
Nets: grid-4 cells (20 000 steps) wd 0 (alpha 1) and wd 0.3 (alpha ~0.17), seeds 20-23 (8 nets), plus the 4 public random nets he0-he3.
Metrics as in M1 (final-layer relative error, noise-debiased; slope; alignment). Reference: our frozen chain on the same nets.

## Predictions
**H0 (runner valid).** `base` on grid-4 net 20 (wd 0.3) reproduces the earlier M1 prediction to within 1e-3 relative on every neuron (max abs difference / max abs prediction).
**H1 (the switch works).** On the 4 random nets, `all_learned_off` raises the final-layer MSE by at least 10% over `base` (his Table 5: +25.5% on 32 nets).
**H2 (heads cause the trained-net error, decayed cell).** In the wd 0.3 cell, cell-mean relative error of `all_learned_off` is <= 1/3 of `base`'s.
**H3 (same, undecayed cell).** In the wd 0 cell, `all_learned_off` <= 1/3 of `base`.
**H4 (what remains is generic).** In the wd 0.3 cell, `all_learned_off` relative error <= 0.05 (within 3x of our chain's 0.017).
Failed predictions first. If H0 fails, the rest is void.

## Reading
H2-H4 pass: the heads, fitted on random nets, account for most of the off-distribution error, supporting "specialised versus generic". H2 fails: the closure itself breaks on trained weights, and the heads are not the cause.
