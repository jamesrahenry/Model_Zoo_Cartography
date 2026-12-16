# AL1 preregistration: do HTSR / SETOL layer metrics see what the MZC census sees?

*Written: 2026-12-16 UTC (see commit time), before any HTSR/SETOL statistic is computed on any MZC net. Hopper t4b9971d4. Paper: Martin and Hinrichs, SETOL, arXiv 2507.17912v2 (archived in `papers/shared/external_papers/martin_hinrichs/`).*

## Why
SETOL/HTSR predicts a layer's quality from the tail of its weight spectrum alone: power-law exponent alpha (ideal at 2), alpha-hat = alpha * log10(lambda_max), and the ERG condition (sum of ln of the tail eigenvalues = 0).
MZC knows things about the same weights from other instruments: AdamW decay shrinks the bulk by a closed-form factor (F7, Q1), a 16-direction cross-layer relay sits inside the bulk (I2), and the update size rho predicts dependence on the random draw (decomposition).
This line asks which of those the HTSR metrics recover, using only exact definitions from the paper. Naming: HTSR's alpha-hat is written `ahat_htsr` here, never `alpha_hat`, which in this repo is the surviving bulk amplitude (`mzc_toolkit`).

## Definitions (fixed here)
Per layer W (1024 x 1024, as stored, `x @ W`): X = W^T W / N with N = 1024 (WeightWatcher / paper convention), eigenvalues lambda_1 >= ... >= lambda_N.
- **alpha**: continuous power-law MLE on the tail, alpha = 1 + n / sum ln(lambda_i / xmin) over lambda_i >= xmin; xmin chosen from candidates at tail sizes n in {10, 12, ..., 512} by minimum Kolmogorov-Smirnov distance (Clauset et al.). Density convention rho(lambda) ~ lambda^-alpha.
- **ahat_htsr** = alpha * log10(lambda_max).
- **ERG**: lambda_ERG = the eigenvalue at which the cumulative sum of ln lambda_i, taken from the largest down, first becomes <= 0. delta_ERG = (fitted xmin) - lambda_ERG, normalised by xmin (relative). Scale caveat: X depends on the stored scale of W, as in the paper; reported on W as stored.
- Nets: the 72 grid-4 nets (9 cells, 8 seeds), 1024 x 16, and each net's own He init (`init_stacked`). Headline layers L2..L14 (L0-L1 are rewritten by training; L15 is the head-side layer); medians over those layers per net.
- Reference quantities, all existing: nla = lr * wd * max(steps - 250, 0) (-ln of the closed-form decay factor); rho = mean over layers 3..14 of `decomposition[l].delta_rel` from the net's json; chain score from `mzc_toolkit.triage` (relay, chance 0.016);
  the chain's coherent shortfall slope at L15 (write-up Q-series; `pred_*.npy` and truth, as in `pr_probe.py`).

## Predictions
**AL1 (inits).** In the inits, fitted alpha > 6 in >= 90% of L2..L14 layers (MP bulk; the paper's "weakly heavy" class), and no init has median ERG relative gap within 0.1 of zero.
**AL2 (trained, heavy class).** Alpha lies in (2, 6) in >= 60% of trained L2..L14 layers (paper: 80-90% in SOTA nets).
**AL3 (decay).** Median-layer alpha has Spearman <= -0.5 against nla over the 72 nets (decay shrinks the bulk, so the fitted tail moves to the spikes and gets heavier).
**AL4 (update size).** Median-layer alpha has Spearman <= -0.5 against rho.
**AL5 (relay).** Median-layer alpha has Spearman <= -0.4 against the toolkit chain score (does the metric see the relay at all).
**AL6 (SETOL's own claim).** Across all trained L2..L14 layers, Spearman(delta_ERG, alpha) >= 0.5 (as alpha falls toward 2, the ERG gap closes); and delta_ERG >= 0 in >= 70% of layers.
**AL7 (does it add to what we have).** Partial correlation of median-layer ahat_htsr with the L15 coherent shortfall slope after regressing out nla is |r| < 0.3 (the decay law already carries it; write-up: Spearman 0.85 for nla).

## Reading
Passes of AL3-AL5 mean the HTSR metrics recover decay, update size and relay from the spectrum alone, so they can stand in for the toolkit's triage on nets we have not seen. Fails mean they see something else (or nothing) in this regime; the reasons will be read per cell
(steps x wd). AL6 tests SETOL's internal link on a net family it was not built for. AL7 fails would mean the metrics carry information about the chain's error beyond decay: that would be the interesting outcome.

## Commitments
Failed predictions listed first. No threshold changes after seeing data; deviations labelled and dated. CPU only; no new training. Groups of fewer than 6 nets are not evaluable. Exploration phase: results go in `arc_chain/AL1_RESULTS.md`; no write-up is edited.
