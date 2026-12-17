# AL2 results: SETOL's ERG condition under scale-normalised ERG gap

*Written: 2026-12-17 UTC (prereg `prereg/AL2_PREREG_SCALE_NORMALISED_ERG.md`, commit 45e8dc8; scripts `al2_eigs.py`, `al2_analysis.py`, `spectral_fit.py` committed before any gap was computed; data `results/al2_eigs_grid4.npz`, `results/al2_eigs_heldout.npz`, `results/al2_erg_summary.json`). CPU. 72 grid-4 nets (936 trained layers, L2..L14) + 72 inits; held-out: 40 Phase-2 nets (520 layers). Exploration phase.*

## Failed predictions (first)
- **ER1 failed (scale robustness).** Sign of the gap agrees between N1 and N2 in 100% of layers but N3 (He-referenced, scale-preserving) disagrees with both in 31% (agreement 0.693). Held-out: 0.87 / 0.66 / 0.52.
  So the ERG condition **depends on the scale convention in practice**: the data-dependent rescalings (mean 1, median 1) and the init-referenced scale give different answers. Per the prereg this is itself the result: the paper's weight normalisation has to be matched exactly to test the condition, and it is not specified here beyond "X = W^T W / N with the stored W".
- **ER3 failed (sign).** delta >= 0 in 100% of layers under N1 and N2 but only 69.3% under N3 (needed >= 70% under all three; N3 misses by 0.7 points). Held-out N3: 52%.
- **ER4 failed (approach to zero).** Median |delta| for alpha < 3 vs alpha > 6: N1 0.69 vs 0.94 (passes alone), N2 0.98 vs 0.99 (no separation: both near 1), N3 2.3 vs 0.88 (reversed). Required under all three.
- **ER6 failed (crossing).** Among 34 trained layers with alpha < 2.5, |delta| < 0.25 in 24% (N1), 0% (N2), 0% (N3). The gap does not close where alpha is near 2; nowhere in the data does a layer sit at det X = 1 with alpha ~ 2. (Held-out, 180 such layers: 62% under N1 only, 0% under N2/N3.)

## Passed
- **ER2 passed.** Spearman(delta, alpha) = 0.99 (N1), 0.97 (N2), 0.88 (N3) on grid 4; held-out 0.99 / 0.86 / 0.76.
- **ER5 passed.** Inits sit far from the condition: median |delta| 0.95 (N1), 0.99 (N2), 0.99 (N3).

## What it says
- The gap and alpha are close to the same variable (0.97-0.99 under the scale-free conventions). That is what SETOL says should hold; it is also what you would get if both were just summaries of how heavy the spectral tail is, so ER2 alone is weak evidence for SETOL's mechanism.
- The quantitative claim (gap goes to zero at alpha = 2) is not seen. Median |delta| is about 0.7-1.0 everywhere under N1/N2, and our nets have almost no layers near alpha = 2 (34 of 936 below 2.5; none below 2). These nets sit in the heavy-tail class (alpha in 2..6) without approaching the paper's "ideal" point, so on this family the condition is neither confirmed nor reached.
- The scale-dependence (ER1) is the most useful result: weights as stored (decayed, small) versus rescaled give different signs for 31% of layers, so any weights-only use of the ERG gap needs a declared normalisation.

## Caveats
One architecture and task family (plus held-out Phase-2 nets from the same family). The N3 convention is ours, not the paper's. The ERG definition (first return of the cumulative log-sum to <= 0 from the top) follows the paper's description in Sec. 6.3 but we did not verify it against the authors' code. Alpha fits use the same KS-minimising xmin as AL1; a different tail-selection rule would move some layers.
