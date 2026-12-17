# LQ1 Stage B results: the live quarter at 2^18 samples, on the H200, noise vs task input

*Written: 2026-12-17 UTC. Preregistration `prereg/LQ1_PREREG_LIVE_QUARTER.md` (a55db37, amendment 1); Stage A results `LQ1_STAGE_A_RESULTS.md`. Job `20261217-0444-mzc-lq1-stageb` (Rosetta_Compute a9db8a5; MZC code pinned c59fa32), run 04:44-04:54 UTC on the pod, 72/72 units in 311 s;
outputs in HF `james-ra-henry/Rosetta-Runs-2` under `runs/20261217-0444-mzc-lq1-stageb/` (the pod writes to Runs-2, not Runs). Analysis `lq1_stage_b_analysis.py`, data `results/lq1_stage_b.json`, `results/lq1_stage_b_summary.json`. Exploration phase: no write-up edited.*

## Failed predictions (first)
None new. **LQ6 passed in the sense preregistered: every Stage A verdict is unchanged at 2^18 inputs.** That means LQ1, LQ2 and LQ3 still **fail**:
- LQ1: dead_15 >= 0.5 in 76% of trained nets (55/72), identical to Stage A; inits 0.448-0.491 dead (not <= 0.05). The "inits are already ~47% off at L15" result is not a small-sample artifact (Stage A used 4096 CPU samples).
- LQ2: share_15 >= 0.9 in 68% of nets (49/72), median 0.972, identical to Stage A.
- LQ3: median adjacent-layer Jaccard 0.145 for trained and for inits (chance 0.143); only the 60000-step cells rise (0.22-0.34).

## Passed
- **LQ5 passed (0.98 vs 0.7 needed).** The live quarter at layer 15 is the same set whether the input is N(0, I) or task data: median overlap 0.977, minimum 0.855 over 72 nets (0.92-0.95 in the 60000-step cells, 0.98-0.99 elsewhere).
  The off fraction under task input matches noise input (trained 0.723 vs 0.711; init 0.468 vs 0.468). So the live set is a property of the weights, not of the chain's N(0, I) input law, which removes the obvious objection to the Phase 2 write-up's picture.

## Additional descriptive numbers (not preregistered)
- Fraction of layer-15 neurons active per input: trained 0.22, init 0.49. So a typical input switches on a fifth of a trained layer's neurons against half of a random one: a stronger, input-level statement than the mean-activation dead fraction.
- Cell pattern as in Stage A: dead fraction and error share rise with training length (0.39-0.52 / 0.73-0.88 at 3000 steps; 0.80-0.87 / 0.99-1.00 at 60000), and the live set starts to persist across layers only at 60000 steps (J 0.22-0.34).

## Pipeline notes
Local test of the same spec through Monitor's runner matched the independent 4M-sample Monte Carlo truth (corr 0.9998) before the pod run. A runner-store gotcha: `gpuctl`/pod state is in `Rosetta-Runs-2`, so `gpu_runner status/logs/fetch` against `Rosetta-Runs` shows `pending` forever.
