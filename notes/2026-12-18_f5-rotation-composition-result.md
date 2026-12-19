# Do F5's pairwise rotations compose across three nets? (SN3)

*Written: 2026-12-19 04:33 UTC. Preregistration `arc_chain/prereg/SN3_PREREG_F5_ROTATION_COMPOSITION.md` (76af2ef, smoke-test disclosure included); script `census/sn3_composition.py` (fe3b82b); data `census/sn3_composition.json`; H200 job `20261218-1700-mzc-sn3` (22 min, HF Rosetta-Runs-2). 8 twins, 56 triples x 3 chains, 3 surrogate draws, k = 9. Headline = median over layers (256 x 32: 8..31; 1024 x 16: 4..15).*

## Failed predictions (first)
None: SC1-SC5 pass at both shapes. The thinnest margin is SC3 at 1024 x 16 (0.38 against a 0.3 limit).

| Median over headline layers | direct R_ab | composed R_am R_mb | single R_am |
|---|---|---|---|
| **256 x 32** trained twins | 0.901 | **0.899** | 0.043 |
| init twins | 0.348 | 0.201 | 0.042 |
| S_indep surrogate | 0.607 | 0.422 | 0.035 |
| S_shared surrogate | 1.000 | 1.000 | 0.036 |
| **1024 x 16** trained twins | 0.901 | **0.901** | 0.011 |
| init twins | 0.119 | 0.053 | 0.013 |
| S_indep surrogate | 0.682 | 0.520 | 0.009 |
| S_shared surrogate | 0.999 | 0.999 | 0.009 |

## Reading
1. **The rotations compose, with no loss.** Chaining the rotation from a to m with the one from m to b recovers 0.899 (256) and 0.901 (1024), the same as fitting a to b directly (0.901 at both). The single-rotation transport that read at chance (SN1, SN2) fails because it skips the chain, not because the nets' codes are unrelated.
2. **Composition separates trained twins from the controls.** Independent-latent surrogates lose 0.18 (256) and 0.16 (1024) when chained, because each pairwise fit is partly fitting floor noise; init twins lose 0.15 and 0.07. Trained twins lose 0.002 and 0.000. The pairwise fits on trained twins are mutually consistent: one family of rotations, not independent per-pair solutions.
3. **What it does not show.** S_shared composes perfectly (it is a rotated copy of one latent by construction), so this test cannot tell "one code in different bases" from "one set of latent variables read through different bases". The positive control (SC5) passing means the test could see composition; the 0.90 ceiling (not 1.0) is the same gap to S_shared as before: trained twins carry the shared structure on about 0.9 of the top-9 eigenspace, with the rest net-specific.
4. **Wording consequence.** The earlier "pair-private" reading is retired. Better: the nets' depth representations are related by a consistent family of rotations (composition holds to three decimals), no single rotation serves all pairs, and the shared part is about 0.90 of the top-9 eigenspace against a spectrum floor of 0.61 (256) or 0.68 (1024).
5. Per layer: trained composed is 1.0 in layers 0-2 (the shared input dominates), settles at 0.90 from about layer 4, and stays there; the S_indep composed curve stays at 0.40-0.54.

## Caveats
One task family (10-class GMM), 8 nets per shape, Gaussian surrogates. Spread over chains and pairs was not computed beyond what is in the per-layer arrays. The match of composed to direct (0.899 vs 0.901) is good enough that I would not read any difference in it.
