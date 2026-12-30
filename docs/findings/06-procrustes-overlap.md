# 06. Same-task twins and the Procrustes overlap

*Written: 2026-12-17 16:44 UTC. Tier: exploratory scramble control (2026-12-16, no thresholds set) + preregistered spectrum-matched null (SN1, `arc_chain/prereg/SN1_PREREG_F5_SPECTRUM_NULL_256.md`, all five predictions passed). Source: `FINDINGS.md` F5 and its addenda; `notes/2026-12-16_f5-correspondence-scramble-result.md`, `notes/2026-12-17_f5-spectrum-matched-null-result.md`. 8 same-task twins, 256 x 32, GMM C = 10, 28 pairs.*

> **Correction, 2026-12-30.** The 0.90 below comes from cutting at k = 9: at k = 10 the overlap is 0.998 (256) and 1.000 (1024). The overlap also reads near ceiling for weak sharing, so "75% of the way from floor to ceiling" does not measure an amount. See `notes/2026-12-30_f5p1-floor-mechanism-and-metric-audit.md`.

**Claim.** Same-task twins share depth activations only up to a rotation fitted per pair (and those rotations compose across three nets, SN3: chaining R_am R_mb recovers 0.90, the same as fitting the pair directly, where spectrum surrogates lose 0.16-0.18). Fitted orthogonal Procrustes recovers 0.90 of the top-9 eigenspace overlap at depth (0.99 early), but most of that is a floor set by low-rank activation spectra plus class-level geometry, not sample-by-sample agreement.

**Evidence (median over layers 8-31, chance 0.035).**
| Condition | Overlap |
|---|---|
| twins, true correspondence | 0.90 |
| within-class scramble of the fit half | 0.83-0.85 |
| full scramble | 0.54-0.62 |
| spectrum-matched random surrogate (independent bases) | 0.61 |
| surrogate with shared latent samples (ceiling check) | 0.9995 |
| init twins (true / surrogate) | 0.35 / 0.31 |
| rotation from one twin pair used on a third net | 0.045 |
| cross-task pairs (true / surrogate) | 0.74 / 0.72 |

So: the floor is the spectrum (0.61 vs 0.606 for the scramble); trained twins sit 0.29 above it, about 75% of the way to the ceiling; init twins sit at the floor; rotations do not transfer between pairs; cross-task pairs show no shared structure above the floor.

**Earlier digest claims this qualifies.** F5's "0.90 vs 0.38 for init controls" overstated the contrast (the init value is floor). Raw (unrotated) overlap at depth is at chance (0.04): sharing exists only where nets share coordinates (input layer).

**How measured.** `census/procrustes_overlap.py`, `procrustes_scramble.py`, `procrustes_spectrum_null.py` (fit/test split, k = 9); data `census/procrustes_*.json`.

**Caveats.** One task, 8 nets, 3 draws per surrogate, no confidence intervals beyond the pair spread; the Gaussian surrogate is an idealised null (the same choice as P4's). The 1024-wide version is not run yet.

## References

- Schönemann, P. H. (1966). A generalized solution of the orthogonal Procrustes problem. *Psychometrika* 31(1), 1–10. [doi:10.1007/BF02289451](https://doi.org/10.1007/BF02289451)
- Kornblith, S., Norouzi, M., Lee, H. & Hinton, G. (2019). Similarity of neural network representations revisited (CKA). *PMLR* 97, 3519–3529. [proceedings.mlr.press/v97/kornblith19a](https://proceedings.mlr.press/v97/kornblith19a.html)
- Huh, M., Cheung, B., Wang, T. & Isola, P. (2024). Position: The Platonic Representation Hypothesis. *ICML 2024.* [arXiv:2405.07987](https://arxiv.org/abs/2405.07987)
