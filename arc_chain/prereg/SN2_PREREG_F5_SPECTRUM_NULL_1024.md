# SN2 preregistration: F5's Procrustes overlap against a spectrum-matched null at 1024 x 16 (H200)

*Written: 2026-12-18 00:47 UTC, before any 1024-wide surrogate overlap is computed. Line 4 (1024-wide part) of `notes/2026-12-17_h200-test-plan.md`. Repeats SN1 (`SN1_PREREG_F5_SPECTRUM_NULL_256.md`, all of SN1-SN5 passed at 256 x 32) on the ARC Phase-2 shape.*

## Question
Does SN1's picture (floor = activation spectrum; trained twins sit above it; init twins do not; rotations are pair-private) hold at width 1024, depth 16, where activations have a much higher-dimensional ambient space (k = 9 in 1024 dims; chance k/d = 0.0088)?

## Data
HF `james-ra-henry/MZC-Corpus`: `corpus/p2_w1024_d16_c10/net_0000..0007` (8 same-task twins, 10-class GMM), trained and stored init. Cross-task: those twins against `corpus/p2_w1024_d16_c40/net_0000..0007` (40-class GMM), both evaluated on the c10 task input. Inputs: 16384 samples from the c10 task (seed 7), first half fit, second half test; k = 9 throughout (as SN1). Layers 0..15; **headline = median over layers 4..15** (the SN1 headline range 8..31 scaled to depth 16). float64 on GPU.

## Conditions (same definitions as SN1, torch port)
**true**; **S_indep** (per-net spectrum surrogate, fresh Haar bases, independent latents; 3 draws); **S_shared** (shared latents, independent bases; 3 draws); **transport** (R fit on pair (i, j) applied to a third net k); **full scramble** (rows of net j's fit half permuted globally; 3 permutations; here computed on the same data rather than borrowed from an earlier run). Seeds: surrogates 21, 22, 23 base; scramble 11. Eigenvectors via the symmetric eigendecomposition of the centred covariance (identical to the SVD up to sign; overlaps are sign-invariant).

## Predictions (thresholds frozen from SN1)
**SN2-1.** For trained twins, |S_indep - full scramble| <= 0.1 (the floor is the spectrum).
**SN2-2.** True - S_indep >= 0.2 for trained twins and <= 0.05 for init twins.
**SN2-3.** S_shared - S_indep >= 0.1 for trained twins.
**SN2-4.** True - transport >= 0.2 for trained twins.
**SN2-5.** Cross-task true <= cross-task S_indep + 0.05.
**SN2-6 (scale).** The SN1 floor rose with the ratio of effective spectrum rank to k; so the S_indep floor at 1024 is **lower** than at 256 (0.610): S_indep(1024) < 0.5. (If it fails the floor is not simply a function of k/d.)

## Reading
All pass: F5's reading from SN1 is not an artefact of the 256-wide shape. SN2-2 failing with SN2-1 passing means the trained-twin excess over the floor shrinks at width 1024 (the "shared code" is less visible where the null is stronger). SN2-1 failing means the scramble and spectrum controls disagree at this width.

## Commitments
Failed predictions first; thresholds frozen; deviations dated. 8 nets, 28 pairs per condition; pair spread reported, no further intervals. Exploration phase; results in `notes/` and `census/procrustes_spectrum_null_1024.json`.

## Smoke-test disclosure (2026-12-18 00:59 UTC, before the real run)
The script was smoke-tested locally on 3 nets, 2048 samples, 1 draw, layers 0-5 (headline taken over layers 4-5 only), through the same code path. It ran end to end; the numbers (trained true 0.97, S_indep 0.68, full scramble 0.68, init true 0.045 = S_indep, transport at chance, cross-task true 0.273 = S_indep) are from a different configuration and are **not** used as results. I saw them, so SN2-6 (S_indep < 0.5) may well fail; it stays in the prereg as written. Nothing else changes.
