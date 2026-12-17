# 04. The "live quarter": off at init, more off after training, independent of the input

*Written: 2026-12-17 16:44 UTC. Tier: preregistered (`arc_chain/prereg/LQ1_PREREG_LIVE_QUARTER.md`, with one amendment). Results: `arc_chain/LQ1_STAGE_A_RESULTS.md` (CPU, existing data) and `LQ1_STAGE_B_RESULTS.md` (H200, 2^18 samples). 72 grid-4 nets (1024 x 16, GMM C = 10) and their own inits.*

**Claim.** In a deep bias-free ReLU net much of each layer carries almost no mean activation. A random init is already about 47% "off" at the last layer, training takes it to about 71-80%, the chain's error sits almost entirely on the remaining live quarter, and the live set is a property of the weights, not the input.

**Evidence (all 72 nets, N(0, I) input unless noted).**
- Dead fraction (neurons with mean below 0.1 x layer rms): inits 0.45-0.49 at layer 15; trained median 0.71, 76% of nets at or above 0.5. Active fraction per input at layer 15: trained 0.22, init 0.49.
- 97% of the frozen chain's squared error at layer 15 is on the top-256 neurons (median); at or above 90% in 68% of nets (all the shortfall is in the 3000-step cells).
- Task input vs noise input: the live set overlaps 0.977 (min 0.855) and the dead fractions match, so it is not an artifact of the chain's input law.
- The live set is not carried neuron-to-neuron between layers: adjacent-layer overlap 0.145 (chance 0.143), except after 60000 steps (0.22-0.34).

**Preregistered predictions that failed (listed first in the notes).** Inits near-fully alive (LQ1), error share >= 0.9 in 80% of nets (LQ2), live-set persistence across layers (LQ3). The wording "training switches most of a layer off" is therefore wrong: depth already does about half of it.

**Passed.** Task-input independence (LQ5); column norm predicts live membership (median AUC 0.75, 0.995 at wd = 0.3; likely a weight-decay marker, untested); all Stage A verdicts unchanged at 2^18 samples (LQ6).

**How measured.** `arc_chain/lq1_stage_a.py`, `lq1_stage_b.py` (pod job), `lq1_stage_b_analysis.py`; data `arc_chain/results/lq1_*`.

**Caveats.** One shape and task family; the chain exists only for 1024 x 16, so the error-share claim cannot be repeated elsewhere. Preregistered follow-up across families: `arc_chain/prereg/LQ2_PREREG_LIVE_QUARTER_ACROSS_FAMILIES.md` (not yet run).

## References

- He, K., Zhang, X., Ren, S. & Sun, J. (2015). Delving deep into rectifiers (He initialisation). [arXiv:1502.01852](https://arxiv.org/abs/1502.01852)
