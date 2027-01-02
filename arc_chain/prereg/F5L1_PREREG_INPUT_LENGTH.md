# F5L1: input length as a controlled dial

*Written: 2027-01-02 UTC (commit time gives the order), before the script has run. Existing F5P2 nets (18 instances, first 4 included nets of each, 6 pairs). Laptop CPU. Exploratory stream; predictions are frozen all the same.*

## Design
Every shared input is first set to one common length, then multiplied by a random factor s (log-normal, mean 1, coefficient of variation c), c in {0, 0.05, 0.1, 0.2, 0.4}. Both nets of a pair get the same factors. Control: independent factors for the two nets at c = 0.4. The nets are bias-free ReLU, so this is exact: activations are those of the unit-length input times s.
Measures, as in F5P2 (layers 8-31, 4096 inputs, fit/test halves, median over layers, mean over pairs): transport correlation, held-out CCA, debiased CKA, mutual kNN; trained and untrained.

## Already seen (so not a prediction)
At one common length, untrained transport correlation was 0.014-0.020 on F5P2's inputs (post hoc, `census/f5p2_posthoc_norm.py`).

## Predictions
- **L1.** Untrained transport correlation rises with c (each step up, no fall of more than 0.01) in all 18 instances.
- **L2.** At c = 0.2 it is >= 0.2 in every instance of the synthetic families (gmm, hier, teacher), where the native spread is only 0.04.
- **L3.** Trained transport correlation on the synthetic families changes by <= 0.05 between c = 0 and c = 0.4.
- **L4.** With independent factors at c = 0.4, untrained transport correlation is <= 0.05.
- **L5.** At each c, the six family means of untrained transport correlation span <= 0.15: length spread, not the dataset, sets it.

No prediction for trained nets on image families, or for CCA, CKA and kNN (reported).
