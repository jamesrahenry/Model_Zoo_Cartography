# AD1 preregistration: alpha as a calibrated, init-free detector and decay estimator

*Written: 2026-12-17 UTC (see commit time), before any held-out net's spectrum is extracted. Line 2 of `notes/2026-12-17_h200-test-plan.md`. Builds on AL1 (alpha tracks update size -0.95, relay score -0.93, decay -0.77 on the 72 grid-4 nets).*

## Question
Can median-layer HTSR alpha (computed from one net's weights, no init, no data) serve as a deployable weights-only detector of "this net was trained" and estimator of how much it was trained, calibrated on grid 4 and tested untouched on other families, and does it add to `mzc_toolkit` triage (chain score >= 10x chance)?

## Data
**Calibration (frozen after use):** the 72 grid-4 trained nets (label 1) and their 72 inits (label 0); eigenvalues from `results/al2_eigs_grid4.npz` (layers 2..14).
**Held-out (never used for any threshold):** all corpus families on HF `james-ra-henry/MZC-Corpus` other than `grid/` that store their init (`init_w*` keys), minus the five Phase-2 families used as AL2's held-out set only for ERG. Extraction by an H200 job (`mzc-spec-extract`): per net and per layer (all layers, so layers 0-1 can be compared), eigenvalues of X = W^T W / N (N = layer width), the same for the init, `mzc_toolkit.triage` chain score, mean over layers 3..D-2 of ||W - W0||_F / ||W0||_F (rho'), and metadata (width, depth, task, lr, wd, steps, outcome) from the provenance json. Output a few hundred MB.
Median alpha is taken over layers 2..D-2 (D = depth) of the AL1 fit. Nets with outcome `stalled` are reported but excluded from gated predictions; trained label is 1 for all others.

## Frozen decision rules (set on calibration data before held-out data exist)
- Detection statistic: median alpha over layers 2..D-2; a net is called "trained" if it is below threshold t. **t = the 1st percentile of the 72 grid-4 init statistics** (so calibration FPR is about 1%).
- Decay estimator: ordinary least squares of log(nla + 1) on median alpha over the 72 grid-4 trained nets, nla = lr * wd * max(steps - 250, 0).

## Predictions (held-out, pooled over families unless stated)
**AD1.** AUROC of median alpha for trained vs init >= 0.95.
**AD2.** At t: TPR >= 0.90 and FPR <= 0.05.
**AD3.** Spearman(predicted log(nla + 1), true log(nla + 1)) >= 0.6 over held-out nets whose family has nla > 0 and non-constant across nets or families (pooled); reported per width group.
**AD4 (complementarity).** The chain-score detector (chain score >= 10x chance, `mzc_toolkit.triage`) misses at least one held-out trained net, alpha at t catches at least half of those, and the union detects >= 98% of held-out trained nets.
**AD5 (layer 0-1).** AUROC using layers 0-1 alone is lower than AUROC using layers 2..D-2 (the known layers-0-1 failure of weights-only measures).
**AD6 (width and depth).** AD1 holds (AUROC >= 0.90) separately in each of the width groups {64, 128, 256, 512} and depth groups {8, 16, 32, 48, 64} that contain >= 6 trained and >= 6 init nets.

## Reading
AD1-AD2 pass: alpha is a usable weights-only trained-vs-random test across the corpus. AD3 passes: it also estimates training amount. AD4 passes: it is worth combining with triage. Failures are reported per group; a threshold that does not transfer across width or depth (AD6) is itself the result.

## Commitments
Failed predictions first; thresholds and t frozen here; no refit on held-out data; deviations dated. Exploration phase; results in `arc_chain/AD1_RESULTS.md`.

## Amendment 1 (2026-12-17 UTC, before any held-out spectrum exists)
`mzc_toolkit.triage` uses k = 16, whose chance level k/n is 0.25 at width 64 and 0.0625 at width 256, so its "10x chance" rule is undefined below width 160. For AD4 the chain score is therefore computed in the extraction job with **k = max(2, n/64)** (k = 16 at the validated width 1024, constant chance 1/64 for widths >= 128; width 64 uses k = 2, chance 1/32, reported but not gated), and the chain detector is "chain score >= 10 x k/n". AD4 is evaluated at widths >= 128. Nothing else changes. Local smoke test of the extraction script (2 nets of `b1_w64_c10`) ran before this amendment; it computed only the old k = 16 score and no statistic was inspected beyond shapes.
