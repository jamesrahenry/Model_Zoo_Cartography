# PI1 preregistration: PRH's instance-level agreement instrument on the zoo twins (ground-truth validation)

*Written: 2026-12-20 03:12 UTC, before the instrument has been run on any zoo net. Context: `papers/prh-validation/PRH_LADDER_PROTOCOL.md` (instrument, statistic E, random-weights control), `rosetta_compute/{geometry,cross_model,controls}.py` in `Rosetta_Compute` (imported read-only, commit recorded in the result). MZC and Rosetta_Compute both belong to Rosetta_Program; this is a validation of the shared instrument on nets whose ground truth we control, not evidence for or against the Platonic hypothesis.*

## Question
PRH's instrument (centred Gram per layer; k = 10 nearest-neighbour overlap between layer i of model A and layer j of model B; null by permuting instances; E = mid-depth mean over relative depth 0.25-0.75 minus the first-block value) fits no rotation, so it does not share the Procrustes floor problem. Does it behave as its protocol assumes on nets with known structure: separate trained twins from init twins, read shared latents as shared and independent latents as not, and stay calibrated when n is far below d?

## Data
`probe_d32_c10_head` (8 twins, 256 wide, 32 deep) and `p2_w1024_d16_c10` (8 twins, 1024 wide, 16 deep), trained and stored init, from HF `james-ra-henry/MZC-Corpus`; cross-task partner `p2_w1024_d16_c40` (1024 only). Inputs: **N = 1500** samples of the c10 task (rng seed 7), class labels y available. Layers: every post-ReLU layer output (layer 0 = first block).

## Adaptation to the zoo (the instrument has no arms here)
PRH's documented fallback for sets with no shared instance across arms (ladder protocol section 4): each row is its own instance, **class means are removed, and the null permutes rows within class**. Rows are centred by class mean (equivalent to the instrument's `within_arm` view with class as the arm); neighbours exclude only the row itself; k = 10; **null = 1000 within-class permutations** of one net's rows (seed 0; 1000 so that Holm across 28 pairs can be reached). Statistics via `geometry.summaries` on the observed layer-by-layer matrix; the overlap on permuted rows is computed with a sparse neighbour-index form equivalent to `geometry.layer_by_layer` (checked against it on random data before the zoo run). E = `mid_excess`. "Significant" = Holm-corrected permutation p < 0.05 over the 28 pairs of a condition (E's own null).

## Conditions (28 pairs each unless noted)
**TT** trained x trained twins; **II** init x init; **TI** trained i x init j (i < j); **S_indep** and **S_shared** spectrum-matched surrogates of the trained nets as in SN1/SN2 (one draw; per layer: mu + Z L^{1/2} Q^T with fresh Haar Q per net; independent Z for S_indep, shared Z for S_shared); **XT** (1024 only, 8 pairs) c10 twin i x c40 net i on the c10 input.
Small-n repeat: the same at **N = 150** (rng seed 8), 1024 shape only.

## Predictions (thresholds frozen now)
**PI1.** TT: E significant in >= 90% of pairs, at both shapes.
**PI2 (PRH's random-weights criterion on init twins).** Median E(II) < 0.25 x median E(TT) and median E(TI) < 0.25 x median E(TT), at both shapes. I do not know what init twins will read, since both nets see the same input; this is a real test of whether block-0 subtraction removes shared-input agreement.
**PI3 (negative control).** S_indep: E significant in <= 10% of pairs and median E <= 0.02.
**PI4 (positive control, on mid_mean, not E).** S_shared mid_mean >= 0.5 and S_indep mid_mean <= 0.1. (E is expected to be about 0 for S_shared by construction, because the shared latents are present at layer 0 as well, so E is not the right readout for this control; reported, not predicted.)
**PI5 (small n).** At N = 150, 1024 shape: S_indep significant in <= 10% of pairs (calibration), and TT E still significant in >= 70% of pairs.
**PI6 (cross-task).** At 1024: median E(XT) < 0.5 x median E(TT).

## Reading
PI1 + PI3 + PI4 pass: the instrument sees structure where it exists and not where it does not. PI2 failing means block-0 subtraction does not remove shared-input agreement and the random-weights control threshold (0.25 x E_ref) is not met by a network with no training; that is a result about the instrument's controls, not about PRH. PI5 failing means the instrument is miscalibrated at n << d. PI6 compares with SN2's small cross-task Procrustes excess (0.065). Neither reading touches the Platonic hypothesis.

## Commitments
Failed predictions first; thresholds frozen; deviations dated. No edits to `Rosetta_Compute`; its commit is recorded. Local CPU. Exploration phase; results in `notes/` and `census/pi1_prh_instrument.json`.

## Amendment 1 (2026-12-20 04:31 UTC, after the main PI1 run, which is committed unchanged as `census/pi1_prh_instrument.json`)
The main run's S_shared surrogate read first-block agreement 0.97 but mid_mean 0.06 (256) and 0.12 (1024), so **PI4 failed as registered**. Cause, found by inspection after seeing it: in the surrogate each layer was generated with its own independent latent draw, so only same-layer pairs share latents; the instrument averages all layer pairs inside the mid band, and those cross-layer pairs share nothing by construction. The control as built cannot show cross-layer agreement, so PI4's failure is a property of my surrogate, not evidence about the instrument. PI4 stays recorded as failed.
**Exploratory control, post hoc, does not replace PI4:** build surrogates with **one latent matrix Z per net, reused across all of that net's layers** (each layer still has its own spectrum s_l and fresh Haar Q_l). **S_chain_shared:** the same Z across the 8 nets too. **S_chain_indep:** independent Z per net. Prediction written now, before running: S_chain_shared mid_mean >= 0.3 and Holm-significant in >= 90% of pairs; S_chain_indep not significant in >= 90% of pairs. Run at both shapes (N = 1500), same null and k. If it fails, the instrument is not reading shared latents through these surrogates at all.
