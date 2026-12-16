# I4 preregistration: chained-product subspaces for weights-only extraction

*Written: 2026-10-29 17:05 UTC, before the method is run on any net. Earlier attempts: I1 (per-layer singular subspaces; 3 of 64 dependent nets succeed), I2 (one shared subspace;
0 of 54); I3 (fidelity in ARC's metric: weights-only methods reach the chain's error before keeping everything in 7% of dependent nets).*

## Idea
A shared update that is too small to stand out of the random bulk in any single layer should compound across layers. Per net, weights only:
- V_l = top-k right singular vectors of the prefix product P_l = W_0 W_1 ... W_l (output-side directions that receive the most accumulated gain), rescaled each multiplication.
- U_l = top-k left singular vectors of the suffix product S_l = W_l W_{l+1} ... W_{L-1} (input-side directions the remaining layers amplify most).
- alpha-hat per layer from the bulk (as in I1). Extraction at rank k: keep the part of W_l touching U_l (rows) and V_l (columns), replace the rest by a fresh He draw at alpha-hat
  (the I1 builder with these subspaces). Control: I1's random-subspace result on the same nets.

## Data and baselines
(A) The 51 corpus nets that store their init (ground truth Delta = W - alpha W0). (B) The 64 "dependent" nets of I1 (init-based re-randomised accuracy < 0.5 x full); baselines
k_init and I1's result from `i1_results.json`; chain relative error eps_chain and the fidelity metric exactly as in I3 (eps = relative squared error of mean final activations over paired N(0,I) draws).
k = 16 for the capture statistic; k grid {0,2,...,1024} for extraction. Success rule as before: k_chain <= max(2 * k_init, 32), k_chain = smallest k restoring >= 0.95 x full accuracy.

## Predictions
**I4-E1 (capture).** On corpus nets with layer-8 alpha >= 0.95, the median capture of the true update's input subspace (mean over layers 3..depth-2, k = 16) by the chained subspaces is >= 0.6 AND exceeds the capture
by the per-layer top singular subspaces of W (same nets) by >= 0.15.
**I4-E2 (accuracy extraction works).** Success rate among dependent nets >= 30% (I1: 3 of 64 = 4.7%; I2: 0%).
**I4-E3 (fidelity).** Among dependent nets with a chain prediction, the share reaching eps <= eps_chain at some k < 1024 is >= 30% (I1 and I2: 7%).
**I4-E4 (undecayed nets).** Success rate among dependent nets with layer-8 alpha >= 0.95 is >= 20% (I1: 0 of 43).
Groups with fewer than 6 nets: not evaluable.

## Reading
E1-E4 pass: the cross-layer product recovers what no single layer shows, so weights-only extraction is possible (at least by this route). E1 passes and E2-E4 fail: the subspaces are found but the random-looking remnant entries that matter are not.
All fail: the product adds nothing; the structure is not recoverable by spectral routes from W alone (still only one family of methods).

## Commitments
Failed predictions first; no threshold changes after seeing data; deviations labelled.
