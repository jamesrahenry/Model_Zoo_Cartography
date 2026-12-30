# F5P1: the floor's mechanism, what the overlap can and cannot read, and the k = 9 cutoff

*Written: 2026-12-30 04:15 UTC. Preregistration `arc_chain/prereg/F5P1_PREREG_FLOOR_MECHANISM_AND_METRICS.md` (5272856, with script `census/f5p_lab.py`); data `census/f5p_lab.json`. Post hoc: `census/f5p_posthoc.py`, `census/f5p_posthoc_1024.py` and their JSON. Laptop CPU. 8 trained and init twins at 256 x 32 (discovery data), layers 8-31, one GMM task.*

## Failed predictions (first)
- **G3: FAIL.** With m of the top 9 latents shared exactly, the overlap's floor-to-ceiling position is monotone in m but not within 0.1 of m/9: at m = 4 it reads 0.24 (not 0.44), at m = 5 0.32 (not 0.56). It under-reads partial sharing by dimension.
- **A4: FAIL, narrowly, for CKA.** 0.48 of the trained excess survives within-class permutation (predicted >= 0.5). The others pass: overlap 0.75, transport correlation 0.64, held-out CCA 0.66, mutual kNN 0.08 (predicted <= 0.25).

## Passed
- **M1.** The floor computed from the two spectra alone (polar factor of noise) is within 0.025 of both the full scramble and the surrogate (limit 0.03; thin margin).
- **M2.** Surrogate floor 0.602, 0.579, 0.594, 0.597 at n_fit = 1k, 4k, 16k, 65k: it does not fall with samples.
- **M3.** Flat spectra give 0.033 (k/d 0.035); power-law spectra give 0.035, 0.063, 0.159, 0.434, 0.720 for a = 0, 0.5, 1, 2, 4.
- **G1, G2.** With latent correlation 0.3 the overlap is already at 0.975 of the way from floor to ceiling (n_fit = 2048); with correlation 0.1 it is there at n_fit = 65536.
- **A1, A2.** The overlap's three no-correspondence nulls agree (0.603). Transport correlation, debiased CKA, held-out CCA and mutual kNN all sit at chance under permutation and surrogate.
- **A3.** Every metric puts trained twins far above init twins.
- **K1.** Principal cos^2 at k = 9: eight are >= 0.997, the ninth is 0.056.

| Layers 8-31 | trained true | full permutation | surrogate | within-class | init true |
|---|---|---|---|---|---|
| F5 overlap (k = 9) | 0.901 | 0.603 | 0.603 | 0.827 | 0.346 |
| transport correlation | 0.916 | 0.001 | 0.000 | 0.585 | 0.028 |
| debiased CKA | 0.816 | -0.000 | 0.000 | 0.391 | 0.004 |
| held-out CCA | 0.899 | 0.001 | -0.000 | 0.592 | 0.016 |
| mutual kNN (chance 0.0067) | 0.497 | 0.0068 | 0.0068 | 0.046 | 0.0068 |

## The 0.90 is a cutoff artifact (K1 preregistered; the k = 10 reading and width 1024 are post hoc)
| k | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|
| 256 x 32, trained | 0.805 | 0.901 | **0.998** | | 0.855 |
| 256 x 32, surrogate | 0.554 | 0.603 | 0.641 | | 0.600 |
| 1024 x 16, layer 12 (4 nets) | 0.791 | 0.895 | **1.000** | 0.916 | 0.853 |

The spectrum drops sharply after the tenth component. The twins' shared block at depth is 10-dimensional, and k = C - 1 = 9 cuts through it, so the ninth direction of one net is often not among the first nine of the other: 0.901 is about (8 + 0.056) / 9. This is also why both widths read 0.90. All ten directions carry about 0.65 between-class variance share and none correlates with input norm (my first guess for the tenth), so what the extra dimension encodes is not identified.

**F5's "0.90 at depth" should not be quoted.** Nor should "75% of the way from floor to ceiling" (G1, G3).

## How the metrics read a known amount of sharing (post hoc, synthetic, layer-16 spectra)
| latent correlation | 0 | 0.1 | 0.3 | 0.6 | 1.0 |
|---|---|---|---|---|---|
| F5 overlap | 0.568 | 0.837 | 0.986 | 0.996 | 0.998 |
| transport correlation | 0.003 | 0.074 | 0.276 | 0.552 | 0.928 |
| held-out CCA | 0.001 | 0.087 | 0.299 | 0.596 | 1.000 |
| debiased CKA | 0.000 | 0.010 | 0.090 | 0.351 | 0.988 |

Held-out CCA tracks the correlation almost exactly and transport correlation nearly so. Over the number of shared dimensions, CCA is close to linear (m/9) and transport correlation is monotone and mildly concave.

## Reading
1. **Why the floor exists.** The fitted rotation on pure noise is not a random rotation. The polar factor discards magnitude, so it keeps pairing high-variance axes with high-variance axes at any sample size. The test step of the overlap never uses sample pairing, so nothing there can undo it.
2. **Calibration fixes the floor, not the instrument.** A permutation null removes the floor (A1), but the calibrated score still reads near ceiling for weak sharing.
3. **The twin result itself holds up** on metrics with zero floor: transport correlation 0.92 on held-out samples against 0.03 for init twins.
4. **"Class level vs sample level" depends on the metric:** 75% of the excess survives within-class permutation by the overlap, 8% by mutual kNN. It is not one number.

## Gate 1 (my judgement; James decides)
Pass: the floor is predictable from spectra, and there are two problems (saturation, cutoff) that permutation calibration does not address. The thesis should move from "the twins share 0.90, above a floor" to "this instrument has a floor, saturates and is cutoff-sensitive; held-out metrics avoid the first two; here is what twins share when measured that way".

## Caveats
One task, one shape for the preregistered part, discovery nets. The floor formula is an average over Gaussian draws, not a closed form. The synthetic pairs are Gaussian with shared latents, one kind of sharing. The 1024 check uses 4 nets and was run after seeing the 256 result. The k-sweep has not been run for cross-task pairs.
