# F5P2: what same-task twins share, across six task families (256 x 32)

*Written: 2027-01-01 UTC (commit time gives the order), before any confirmatory net is trained. Stage 1 of `notes/2026-12-28_f5-paper-plan.md`. Predictions are written so they can be read under either framing of the paper (a twin-sharing result or an instrument result); that choice is open.*

## Nets
Bias-free ReLU MLPs, 256 x 32, He init, Adam lr 3e-4, no weight decay, 20000 steps, batch 512 (the settings of the discovery nets).
Families (10 classes each): `gmm` (isotropic, task seeds 101-103), `hier` (101-103), `teacher` (101-103), `mnist` (projection seeds 101-103), `fashion` (101-103), `cifar` (101-103). 12 nets per instance, all with new init seeds: 10000*f + 100*i + 0..11 for family f = 1..6 in the order above and instance i = 0..2. 216 nets.
**Inclusion:** a net counts if final validation accuracy >= (instance median - 0.02) and >= 0.20. An instance with fewer than 8 included nets is dropped and reported.

## Measures
Layers {8, 12, 16, 20, 24, 28, 31}; 4096 shared inputs from the instance's own task, fit/test halves; per pair, median over layers; per instance, mean over pairs. **The instance is the unit of replication** (18 in all); pair spread is shown, not used as a sample size.
Held-out CCA (top 9), transport correlation, F5 overlap at k = 9 and 10 (sweep reported), debiased CKA, mutual kNN. Nulls: spectrum surrogate; full permutation of both halves. "Excess" = trained minus surrogate.

## Predictions
- **Q1 (sharing is general).** In every included instance, trained excess >= 0.2 for both transport correlation and held-out CCA, and init excess <= 0.1.
- **Q2 (floor).** In every instance, the two-spectra floor formula is within 0.03 of the surrogate overlap (k = 9).
- **Q3 (task-bound).** For pairs from different instances of one family, evaluated on the first one's input, transport correlation excess is <= half the within-instance excess, in all six families.
- **Q4 (sample level).** The share of the transport excess that survives within-class permutation is lower for each of mnist, fashion and cifar than for gmm (family means).
- **Q5 (ground truth).** In `hier`, permuting within sub-cluster keeps more transport correlation than permuting within class, by >= 0.05, in all three instances.
- **Q6 (cutoff).** For `gmm`, overlap at k = 10 is >= 0.97 in all three instances. No prediction for other families.
- **Q7 (composition).** For trained nets, transport correlation using R_am R_mb is within 0.05 of using R_ab directly, in every instance; for surrogates the composed value is <= 0.05.

## Commitments
Analysis code is committed before it is first run on these nets. Failed predictions are reported first; thresholds are frozen; deviations are dated. Laptop accuracy pilots on `hier`, `teacher`, `cifar` use task seed 0 and init seeds 9000+, which are not in this study.
