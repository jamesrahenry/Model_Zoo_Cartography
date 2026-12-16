# AL1 results: HTSR / SETOL metrics on the 72 grid-4 nets

*Written: 2026-12-16 UTC (after prereg `prereg/AL1_PREREG_HTSR_SETOL_ALPHA.md`, commit 54fbdf8; script `al1_htsr_setol.py`; data `results/al1_htsr_setol.json`, `results/al1_htsr_setol_summary.json`). CPU, exploration phase: no write-up edited.*

## Failed predictions (first)
- **AL6 failed, and the failure is uninformative.** delta_ERG >= 0 in 0% of layers (needed 70%); Spearman(delta_ERG, alpha) = 0.93 passes its half. Cause: at the stored weight scale **every** layer has lambda_max < 1 (trained median 0.012, inits 0.008), so the cumulative sum of ln lambda is
  <= 0 from the first term, lambda_ERG = lambda_max, and delta_ERG reduces to (xmin - lambda_max)/xmin: a function of the fitted tail start, not an independent test of SETOL's det X = 1 condition. The prereg named the scale caveat but did not foresee it makes the condition degenerate here.
  SETOL's ERG claim is therefore **not tested** by this run. A scale-normalised variant (eigenvalues rescaled so the bulk sits at 1, or the ERG condition applied after matching the paper's weight normalisation) would need to be preregistered as AL2.

## Passed
| | Result |
|---|---|
| AL1 inits | alpha > 6 in 100% of init layers (median 21.3, MP bulk). Borderline on the second clause: smallest median |delta_ERG| over inits 0.106 vs the 0.1 limit (itself affected by the scale issue above). |
| AL2 heavy class | alpha in (2, 6) in 76% of trained layers; none <= 2; 24% >= 6 (all the low-training / low-decay cells). Median trained alpha 3.84. |
| AL3 decay | Spearman(alpha, nla) = -0.77. |
| AL4 update size | Spearman(alpha, rho) = -0.95. |
| AL5 relay | Spearman(alpha, toolkit chain score) = -0.93. |
| AL7 beyond decay | partial Spearman of alpha-hat with the L15 shortfall slope given nla = 0.29 (< 0.3, **barely**). Reference: nla alone gives 0.93 vs the slope, alpha 0.67, rho 0.63, chain score 0.62. Alpha-hat is negative for every layer at stored scale (log10 lambda_max < 0), so it is not interpretable as in the paper. |

## What it says (post-hoc checks, labelled; not preregistered)
- Alpha is not just a decay marker. Controlling for nla: alpha vs rho -0.89, alpha vs chain score -0.84 (rho vs chain 0.83). The spectral tail exponent, from one SVD-class computation per layer with no init, tracks how much training rewrote the weights and the cross-layer relay more tightly than the decay factor does (-0.77).
- By cell, alpha falls with training amount (9.3 at 3000 steps wd 0 to 2.5-2.6 at wd 0.3 / 0.099 / 2.15) and sits at 2.5-2.6 where the bulk is decayed: the fit is landing on the spike set there, as predicted in AL3's rationale; it does not read as SETOL's "ideal at 2" (it approaches 2 but never goes below).
- For the chain's error (the ARC question) decay still wins: nla 0.93 vs alpha 0.67. HTSR metrics do not explain the coherent shortfall beyond decay (AL7, by a hair).
- Practical: alpha is a plausible cheap, init-free stand-in for `mzc_toolkit` triage on nets whose init or decay recipe is unknown; it was not compared head-to-head for detection (chain score >= 10x chance catches 92% of nets; alpha has no calibrated threshold yet).

## Not done / caveats
One architecture (1024 x 16 bias-free ReLU MLP, GMM task, AdamW). Alpha fits use 10-512 tail points chosen by KS; fit quality (KS) is stored but not analysed. Only grid 4; the 1569-net Phase-1 corpus (width 256) and the 88 Phase-2 nets are untouched.
Follow-ups worth registering: AL2 (scale-normalised ERG); alpha vs relay score at other widths/depths in the corpus; alpha as a triage detector with a calibrated threshold.
