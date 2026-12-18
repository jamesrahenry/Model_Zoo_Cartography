# F5 against a spectrum-matched null at 1024 x 16 (SN2)

*Written: 2026-12-18 14:01 UTC. Preregistration `arc_chain/prereg/SN2_PREREG_F5_SPECTRUM_NULL_1024.md` (b28dedb, smoke-test disclosure included); script `census/sn2_spectrum_null_gpu.py` (829d8d6); data `census/procrustes_spectrum_null_1024.json`; H200 job `20261218-0059-mzc-sn2` (34 min, HF Rosetta-Runs-2). 8 twins of `p2_w1024_d16_c10` (28 pairs), 16384 shared inputs, k = 9, 3 draws.*

## Failed predictions (first)
- **SN2-5 (cross-task true <= S_indep + 0.05): FAIL, narrowly.** c10 twins vs c40 nets on the c10 input: true 0.422, S_indep 0.357, excess 0.065. Unlike SN1's cross-task case (0.739 vs 0.724, at the floor), there is a small excess here. Both nets see the same c10 inputs, so shared input geometry, not a shared code, is a candidate explanation; not tested.
- **SN2-6 (S_indep floor below 0.5): FAIL.** The floor at 1024 x 16 is **0.685**, not lower than at 256 x 32 (0.610). The "floor falls as the ambient dimension grows" reasoning behind the prediction was wrong: the floor is set by the low effective rank of the activation spectrum, not by k/d.

## Passed
| Median over layers 4-15 | 1024 x 16 (SN2) | 256 x 32 (SN1) |
|---|---|---|
| trained, true | 0.901 | 0.901 |
| trained, S_indep | 0.685 | 0.610 |
| trained, full scramble | 0.685 | 0.606 |
| trained, S_shared | 0.998 | 0.9995 |
| trained, transport | 0.011 (chance 0.009) | 0.045 (chance 0.035) |
| init, true / S_indep | 0.119 / 0.080 | 0.348 / 0.312 |
| cross-task, true / S_indep | 0.422 / 0.357 | 0.739 / 0.724 |
- **SN2-1 pass:** S_indep and the full scramble agree to 0.0004 (0.685 vs 0.685); the floor is the spectrum at this width too.
- **SN2-2 pass, with a thinner margin than at 256:** trained twins sit 0.216 above the floor (SN1: 0.29); init twins 0.039 above (limit 0.05).
- **SN2-3 pass:** shared latents lift the surrogate from 0.685 to 0.998.
- **SN2-4 pass:** the rotation fit on one pair transports at chance (0.011); a single rotation does not serve all twins (it does not test whether rotations compose; see SN3).

## Reading
SN1's picture survives the move to 1024 x 16: the floor is the spectrum, the scramble and surrogate controls agree to 4 decimals, trained twins keep a real excess over the floor, and no single rotation serves all twins (composition across three nets is SN3). Two things differ: the excess is smaller (0.22 vs 0.29) because the floor is higher, and cross-task pairs show a small excess rather than none. The trained-twin "true" value (0.901) is identical at both shapes, which is a coincidence worth noting but not interpreting. Per-layer: true falls from about 1.0 in layers 0-3 to 0.90 by layer 8 and holds; the surrogate floor is 0.66-0.69 from layer 2 on; layers 0-1 are not informative (the floor itself is 0.24 and 0.59, the input is shared).

## Caveats
One task family (10-class GMM), 8 nets, one shape; pair standard deviation of the headline: true 0.011, S_indep 0.006, scramble 0.008 (28 pairs). Gaussian surrogate (idealised null). The cross-task partner is a 40-class net evaluated on c10 input, with k = 9 for both. SN2-6's reasoning was written before the run and was wrong; the prediction is reported as failed, not revised.

*Updated: 2026-12-18 17:00 UTC. "Pair-private" replaced by "no single rotation serves all twins": the transport test cannot show that rotations fail to compose.*
