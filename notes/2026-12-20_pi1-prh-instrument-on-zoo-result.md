# PRH's instance-level instrument on the zoo twins (PI1)

*Written: 2026-12-20 05:14 UTC. Preregistration `arc_chain/prereg/PI1_PREREG_PRH_INSTRUMENT_ON_ZOO.md` (b78c2b2, amendment 1 added after the main run); script `census/pi1_prh_instrument.py`; data `census/pi1_prh_instrument.json`, `census/pi1_chain_controls.json`. Instrument: `Rosetta_Compute` `rosetta_compute.geometry` at commit 5a9dfee-era HEAD (recorded in the json), imported read-only. Local CPU, 8 twins per shape (28 pairs), N = 1500 (and 150), k = 10, 1000 within-class permutations. This is a validation of the instrument on nets with known structure; it says nothing for or against the Platonic hypothesis.*

## Failed predictions (first)
- **PI1 at 1024 x 16: FAIL.** Trained twins' E (mid-depth mean minus first-block value) is 0.015 and significant in 0 of 28 pairs (needed >= 90%). At 256 x 32 it passes: E = 0.228, 28 of 28 significant.
- **PI4 (shared-latents surrogate, mid_mean >= 0.5): FAIL at both shapes** (0.06 and 0.12). The cause is my surrogate, not the instrument (below).
- **PI5 at N = 150 (1024): FAIL on power, not calibration.** The independent-latents surrogate is never significant (calibration holds at n << d), but trained twins are not detected either (E = -0.04, 0 of 28).
- **PI2 and PI6 at 1024 pass by the registered rule but are vacuous:** E(trained twins) is about zero, so "below 0.25 x E_TT" and "below 0.5 x E_TT" compare near-zero values.
- **Amendment 1's prediction fails in its second clause.** The chain-shared surrogate reads mid_mean 0.90 (256) and 0.94 (1024), far above 0.3, but it is not Holm-significant in E (E is -0.07 and -0.03), because its first-block value is also 0.97.

## Passed
PI1, PI2, PI3 at 256 x 32; PI3 at 1024; the independent-latents chain surrogate is at the null in both shapes (mid_mean 0.007 vs null 0.0067, 0 significant).

| Median over 28 pairs | null (mid) | mid_mean | first block | E | Holm-significant |
|---|---|---|---|---|---|
| **256 x 32** trained x trained | 0.057 | 0.506 | 0.278 | **+0.228** | 100% |
| init x init | 0.007 | 0.007 | 0.057 | -0.051 | 0% |
| trained x init | 0.007 | 0.007 | 0.027 | -0.020 | 0% |
| S_indep | 0.007 | 0.007 | 0.007 | 0.000 | 0% |
| **1024 x 16** trained x trained | 0.043 | 0.437 | 0.425 | +0.015 | 0% |
| init x init | 0.007 | 0.008 | 0.055 | -0.048 | 0% |
| trained x init | 0.006 | 0.006 | 0.012 | -0.006 | 0% |
| cross-task (c10 x c40, 8 pairs) | 0.007 | 0.006 | 0.008 | -0.002 | 0% |
| S_indep | 0.007 | 0.007 | 0.007 | 0.000 | 0% |
| N = 150, trained x trained | 0.131 | 0.552 | 0.598 | -0.041 | 0% |

## Reading
1. **The raw agreement separates every condition cleanly, at both shapes.** Mid-depth mutual-kNN overlap is 0.44-0.55 for trained twins against a null of 0.04-0.13, and at the null for init twins, trained-vs-init pairs, cross-task pairs and independent-latents surrogates. The permutation null is calibrated, including at n = 150 << d = 1024.
2. **E can erase real shared structure.** At 1024 x 16 the trained twins already agree at block 0 (0.425), so subtracting the first-block value leaves nothing. That agreement is not just shared input geometry: cross-task trained nets (c40 vs c10) read 0.008 at block 0, init twins 0.055, trained x init 0.012, all on the same input. The first layer of same-task twins has already learned shared structure (the input-layer finding), so "first block = what shallow shared content gives" does not hold here. In the zoo, E is a conservative statistic that counts only agreement that grows with depth; where it does (256 x 32) it works, where the shared structure is already in layer 0 it reads zero.
3. **The random-weights criterion works but needs a non-trivial E_ref.** Init twins and trained x init pairs read at or below zero in E and at the null in raw agreement. At 256 x 32 that is a clean pass; at 1024 it is not informative because E_ref is about zero. A raw-agreement version of the control (mid_mean of init pairs vs trained pairs: 0.007-0.008 vs 0.44) would carry the information.
4. **Why PI4 failed.** The surrogate drew an independent latent per layer, so only same-layer pairs share latents, while the instrument averages every layer pair in the mid band. With one latent per net reused across layers (amendment 1, exploratory), shared-latent surrogates read 0.90 and 0.94 raw, independent ones at the null: the instrument reads shared latent structure through rotated bases, as a kNN measure should. E is negative for them because layer 0 shares the latents too.
5. **Comparison with F5 (Procrustes).** Both find trained twins above their null and init twins/cross-task at the null. Procrustes needed a spectrum-matched floor of 0.61-0.685 to find the 0.22-0.29 excess; this instrument's permutation null is near 0.04-0.06 with no such floor. They ask different questions (rotated eigenspace overlap vs local neighbourhood overlap), so the numbers are not comparable.

## What this suggests for the PRH protocol (information, not instructions)
- The planned **embedding-layer baseline** is a better analog of "what shared input gives" than the block-0 value, because block 0 of a trained network can already carry shared learned structure; reporting raw mid-depth agreement beside E would show which is happening.
- The **random-weights control** should be reported on raw agreement as well as E.
- Ground-truth surrogates for this instrument need latents shared across layers.
- The instrument held its calibration in the n << d regime here, one thing the Procrustes version could not.

## Caveats
8 nets per shape, one task family (10-class GMM, within-class input is isotropic Gaussian), one surrogate draw, N = 1500. I saw the main-run results before writing amendment 1; the amendment's prediction is a post hoc control and is labelled so. 256 x 32 headline layers are the mid band of 32 layers, 1024 x 16 of 16. No degenerate-layer masking was applied (ties are jitter-broken as in the instrument).

*Update 2026-12-20: the speculation here about block 0 (first layer already carries shared learned structure) is tested in \`notes/2026-12-20_pi2-block0-agreement-result.md\`: twins share W0's top-9 directions, which are the class-mean span, and the mid-depth plateau equals what that shared subspace allows.*
