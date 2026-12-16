# M1 preregistration: how does the field's best random-net estimator do on trained nets?

*Written: 2026-10-29 16:37 UTC, before any cell other than one has been run. Disclosed first observation (one net, run by James via pred_any.py): Marius Binner's public estimator (#337501, MIT,
marbinner/arc-whitebox-challenge-2026-submission-marius-binner, posted 2026-10-29) on grid-4 net wd 0.3 / 20 000 steps / seed 20: finite, 0.060 of budget, relative final-layer error 0.200, slope
a = -0.764 (e = a*pred), alignment 0.920; our frozen chain on the same net: 0.0153, -0.132, 0.882. Control on public random net 0 (public truth): 1.3e-8 relative (MSE 1.24e-8), slope 0.0000, alignment 0.013, budget 0.120.*

## Design
Estimator: `submission-337501/estimator.py` unchanged, run through `pred_any.py` (flopscope 0.12.3, numpy 2.4.6; his pins are numpy 2.2.6, noted as a possible nuisance variable; the control net reproduces his reported MSE and budget).
Nets: grid-4 cells (9: steps 3 000 / 20 000 / 60 000 x the three decay levels of PREREG3/4), seeds 20-23 (4 nets per cell = 36 nets), plus public random nets 0-3 (public truth, 1e9 samples).
Reference: our frozen 331937 chain on the same nets (predictions on disk). Metrics per net at the final layer: relative error (noise-debiased), slope a, alignment share (e.m)^2/(|m|^2|e|^2); non-finite output counted.

## Predictions
**M1 (the harness reproduces his claim).** On the 4 random nets, relative error <= 3e-8 on every net and alignment share <= 0.1.
**M2 (it degrades far more than ours).** In each of the three alpha ~ 0.17 cells (wd 2.15 / 0.3 / 0.099), the cell-mean relative error of his estimator is >= 10x our chain's on the same nets.
**M3 (the failure is coherent).** In those three cells, alignment share >= 0.5 on at least 90% of nets.
**M4 (it tracks decay like ours).** Across the 9 cells, Spearman(mean -ln alpha_pred, cell-mean |a| of his estimator) >= 0.7.
**M5 (it stays finite).** Non-finite output on at most 20% of nets in every cell (overflow warnings were seen on the first trained net).
Groups: a cell with fewer than 3 finite outputs is not evaluable. Failed predictions first.

## Reading
All pass: the best random-net estimator inherits and amplifies the trained-net failure (its learned heads, fitted on random nets, do not transfer). M1 fails: the harness, not the estimator, is suspect, and everything else is void.
