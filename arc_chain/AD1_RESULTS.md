# AD1 results: alpha as a weights-only detector and decay estimator

*Written: 2026-12-17 19:31 UTC.* Prereg: `prereg/AD1_PREREG_ALPHA_DETECTOR.md` (+ amendment 1), frozen before any held-out spectrum existed. Data: H200 job `20261217-1629-mzc-ad1-spec` (1h54m, 135 families, 2,449 nets, outputs in HF `Rosetta-Runs-2`). Analysis: `ad1_lq2_analysis.py`, `results/ad1_results.json`, `results/ad1_alpha_table.json`. Exploration phase.

## Verdict: the grid-4 threshold does not transfer. Alpha is not a width-free detector.
Of six predictions, **AD1, AD2 and AD6 fail; AD3, AD4 and AD5 pass, and AD4's pass is vacuous** (see below).

## Failed predictions first
- **AD1 (pooled AUROC >= 0.95): FAIL, 0.865** (2,333 trained vs 2,409 inits; Phase-2 ERG families excluded, as the prereg's "minus" reads). Sensitivity: 0.869 with those five families included, 0.833 excluding the `comp_` frozen-layer families.
- **AD2 (TPR >= 0.90 and FPR <= 0.05 at t): FAIL.** t = 19.06 (1st percentile of 72 grid-4 inits). TPR 1.00 but **FPR 0.90**: nearly every narrow init has median alpha below 19, so the rule calls them trained.
- **AD6 (AUROC >= 0.90 in each group with >= 6 trained and >= 6 init nets): FAIL.** Width 64: **0.47** (no better than chance), 128: 0.79, 256: 0.984, 512: 0.965, 1024: 1.000. Depth 8: 1.000, 16: 1.000, 32: 0.84, 48: 0.85, 64: 0.80. Depth 32 and above are dominated by 64 to 256 wide nets, so the depth failures are mostly the width failure.

## Passed predictions
- **AD3 (Spearman of predicted vs true log(nla+1) >= 0.6): pass, 0.85** (n = 203 nets with nla > 0; width 256: 0.974; width 1024 is constant so undefined). Caveats: only a few families have wd > 0, 21 nets have no recorded weight decay and were set to nla = 0, and the OLS was fitted on grid 4 and applied unchanged.
- **AD5 (layers 0-1 alone worse than layers 2..D-2): pass**, 0.822 vs 0.865.
- **AD4 (complementarity): passes on paper, vacuous in substance.** At widths >= 128 (2,013 trained nets) the chain-score rule (>= 10 x k/n) detects only 18.6% (misses 1,638) with 0.0% false positives on inits. Alpha at t catches 100% of those misses and the union is 100%. But alpha at t also flags 90% of inits, so it catches everything by flagging everything. The honest reading: chain score is a very specific but insensitive detector, and the alpha rule as frozen is not a usable partner.

## Why it fails (post hoc, exploratory, not part of the prereg)
Median alpha of the **inits** scales with width: 4.2 (w64), 6.3 (w128), 9.3 (w256), 14.3 (w512), 20.7 (w1024), nearly independent of depth. Trained nets reach about 4 to 5 at every width where training moves the weights, so the trained-vs-init gap closes as width shrinks. At width 64 trained and init are identical (4.26 vs 4.23): the width-64 nets here barely leave the bulk by this statistic. A threshold calibrated at 1024 wide therefore cannot transfer. Within a width the separation is strong (AUROC 0.97 to 1.0 from width 256), so a **width-conditioned or width-normalised alpha** is the obvious follow-up (new prereg needed, it was not tested here).

## Deviations and caveats
- Tail sizes: the AL1 fit uses 10..512 at width 1024. For narrower nets I used 10..min(512, width/2), the same fraction of the spectrum. Dated 2026-12-17, analysis-time, thresholds untouched. Recomputing grid-4 alpha with this code reproduces AL1 to 6e-13.
- "Minus the five Phase-2 families" read as excluded; the inclusive variant is reported.
- `stalled` nets (76) excluded from trained counts; their inits are used.
- Pooled results are weighted by family size (the 256 x 32 shape is 1,153 of 2,449 nets).
