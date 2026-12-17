# LQ2 results: does the live-quarter picture hold across widths, depths, tasks and training length?

*Written: 2026-12-17 19:31 UTC.* Prereg: `prereg/LQ2_PREREG_LIVE_QUARTER_ACROSS_FAMILIES.md` (+ amendment 1). Data: H200 job `20261217-1630-mzc-lq2-fwdstats` (1h16m, 135 families, 2,449 nets; HF `Rosetta-Runs-2`), alpha and rho' joined from the AD1 job by (family, net). Analysis: `ad1_lq2_analysis.py`, `results/lq2_results.json`, `results/lq2_net_table.json`. Exploration phase.

## Verdict: the "no persistence, input-independent" half generalises; the "training switches neurons off" half does not.

## Failed predictions first
- **LQ2-2 (training adds off-ness): FAIL, 27%** of 1,769 converged nets have a last-layer dead fraction above their own init (needed 90%). Median trained vs init dead fraction by shape: 1024x16: 0.62 vs 0.44 (97% up); 256x8: 0.55 vs 0.38 (100%); 256x16: 0.51 vs 0.44 (94%); but 256x32: 0.45 vs 0.51 (12%), 512x32: 0.33 vs 0.50 (32%), 128x32: 0.24 vs 0.51 (1%), 64x32: 0.19 vs 0.52 (0%). In deep, narrow nets training **reduces** the dead fraction. The grid-4 result (inits about 47% off, trained 71%) is a property of depth 16 at 1024 wide (and of shallow nets), not general.
- **LQ2-5 (alpha tracks update size within shape groups): FAIL, 4 of 9 groups** (44% vs 80%) have Spearman(median alpha, rho') <= -0.5. By shape: 1024x16 -0.97, 512x32 -0.83, 256x48 -0.83, 256x64 -0.81 pass; 256x32 -0.32, 128x32 +0.16, 256x16 +0.19, 256x8 0.00, 64x32 +0.08 fail. Same pattern as AD1: alpha follows update size only where the nets are wide enough to separate from the bulk.
- **LQ2-6 (width series within 0.15 of 0.71): FAIL, 0 of 4.** Median trained last-layer dead fraction: w64 0.31, w128 0.41, w256 0.48, w512 0.55 (all depth 32). Monotone in width and still below 0.71, so as a trend it points toward the 1024 value but the prediction as written fails; depths differ from the grid-4 shape.

## Passed predictions
- **LQ2-1 (init dead fraction rises with depth, >= 0.3 at depth >= 32): pass.** Median last-layer init dead fraction at depth 8/16/32/48/64: 0.385, 0.439, 0.514, 0.523, 0.527.
- **LQ2-3 (task vs noise live-set overlap >= 0.7 in >= 90% of families): pass, 130 of 130 GMM families** (lowest family median 0.92). The live set does not depend on the input law, now across widths, depths, class counts and training lengths. MNIST and Fashion families had noise input only (amendment 1).
- **LQ2-4 (|median J - 0.143| <= 0.05 in >= 80% of families with <= 30,000 steps): pass, 98.4% (125 of 127).** The two exceptions are the 2-class Phase-2 families (J about 0.3). Live-set membership is not carried between layers in general.

## Caveats
- Last layer = layer D-1 index; dead and live-set definitions as LQ1. The first run of this analysis joined alpha, rho' and steps by net name alone (names repeat across families), producing identical correlations across groups; caught on inspection, fixed to a (family, net) key and rerun before any write-up. LQ2-1, 2, 3, 6 never used that join; LQ2-4 and LQ2-5 did and are the corrected values.
- Pooled counts are dominated by the 256x32 shape and the `comp_` families; the by-shape numbers above are the ones to read.
