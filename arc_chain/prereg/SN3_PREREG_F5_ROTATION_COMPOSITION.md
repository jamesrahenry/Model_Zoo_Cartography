# SN3 preregistration: do F5's pairwise rotations compose across three nets?

*Written: 2026-12-18 16:58 UTC, before any composition overlap is computed. Follows SN1 (256 x 32) and SN2 (1024 x 16), whose transport test (one rotation R_ij applied to a third net) read at chance. That shows no single rotation serves all twins; it does not test whether rotations chain. If twins share one code up to rotation, R_ik should equal R_ij R_jk.*

## Question
For three same-task twins i, j, k: does the rotation fitted on (i, j) composed with the rotation fitted on (j, k) align i with k as well as the rotation fitted directly on (i, k)? Is that composition specific to trained twins, or does it appear in the controls too?

## Definitions (same data, split, k = 9 and eigenvector convention as SN1/SN2)
Fit-half Procrustes R_ab from the SVD u s v^T of the centred cross-covariance of nets a, b; R = u v^T (so A_a R_ab ~ A_b; R_ba = R_ab^T). Overlap of a rotation M mapping a to b: ov(M; a, b) = ||(M^T U_a)^T U_b||^2 / k with U the top-k eigenvectors of each net's test-half activations. For every unordered triple of the 8 twins and each choice of middle net m (so 56 x 3 chains a -> m -> b):
- **direct**: ov(R_ab; a, b)
- **composed**: ov(R_am R_mb; a, b)
- **single**: ov(R_am; a, b) (SN1/SN2 transport)
Conditions: **trained** twins; **init** twins; **S_indep** (spectrum-matched surrogate per net, independent Haar bases and independent latents, 3 draws); **S_shared** (shared latents, independent bases, 3 draws). Surrogates built per net exactly as in SN1/SN2.
Shapes: **256 x 32** (`probe_d32_c10_head`, 4096 inputs, headline = median over layers 8..31) and **1024 x 16** (`p2_w1024_d16_c10`, 16384 inputs, headline = median over layers 4..15). Headline statistic per condition = median over layers of the mean over chains.

## Predictions (each at both shapes)
**SC1.** Trained: direct - composed <= 0.1 (composition is nearly as good as fitting the pair directly).
**SC2.** Trained: composed - single >= 0.5 (composition recovers what a single rotation cannot).
**SC3.** Trained: composed - composed(S_indep) >= 0.3 (composition is not available to spectrum-matched surrogates with no shared latents).
**SC4.** Init: composed <= composed(S_indep) + 0.05.
**SC5 (positive control).** S_shared composed >= 0.9. If SC5 fails the test cannot see composition even when it exists by construction, and SC1-SC4 are uninformative.

## Reading
SC1-SC3 pass: the rotations compose, so the trained twins' activations are one code in different bases at the level this metric can see, and "pair-private" was the wrong word (a pair's rotation is private only in that it is not reusable without chaining). SC1 fails with SC5 passing: each pair fits a rotation but they are not mutually consistent, and "one code up to rotation" is not supported. SC5 passing also reminds us (SN1) that S_shared composes too: this test separates a consistent family of rotations from independent pairwise fits, not shared codes from shared latent variables.

## Commitments
Failed predictions first; thresholds frozen; deviations dated. 8 nets, 56 triples, pair-and-chain spread reported. Exploration phase; results in `notes/` and `census/sn3_composition.json`. Executes on the H200 (both shapes in one job).

## Smoke-test disclosure (2026-12-18 17:00 UTC, before the real run)
The script was smoke-tested locally at 256 x 32 only, with 4 nets, 1024 inputs, 1 draw, layers 0-11 (headline over layers 8-11). It ran end to end. I saw its output (trained direct 0.926 / composed 0.925 / single 0.045; S_indep composed 0.42; S_shared composed 0.999; init composed 0.12) and all five checks passed on it. These are not used as results; they mean SC1, SC2 and SC5 are unlikely to fail at 256, and the open questions are the 1024 shape and the S_indep margin in SC3. Thresholds unchanged.
