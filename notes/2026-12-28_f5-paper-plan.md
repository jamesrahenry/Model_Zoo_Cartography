# F5 paper plan

*Written: 2026-12-28 16:35 UTC. A work plan, not a preregistration; thresholds are frozen per work package before its data exist. James asked on 2026-12-28 to make F5 paper-ready and to extend it to more task families; this un-parks MZC for this line only.*

**Status 2027-01-02:** historical. James: this is a research stream, not a paper. Current state is in `notes/F5_LOGBOOK.md`.

## Update 2026-12-30: W1, W2 and W0's reading are done
Results: `notes/2026-12-30_f5p1-floor-mechanism-and-metric-audit.md`; related work: `notes/2026-12-30_f5-related-work.md`. Changes to what follows, pending James:
- **Thesis:** the fitted-rotation subspace overlap has a spectrum floor, saturates under weak sharing and is cutoff-sensitive; held-out metrics (CCA, transport correlation) avoid the first two; the family study reports what twins share measured that way. The F5 overlap becomes the subject, not the measure.
- **The 0.90 is a k = 9 cutoff artifact** (0.998-1.000 at k = 10, both widths).
- **W4 primary measures:** held-out CCA and transport correlation, with the overlap and mutual kNN beside them.
- **GPU:** the 256 analysis runs on the laptop (8 nets, 7 layers, all metrics took 7 min). H200 stage one is training only, about 4 h.

## The claim we would be making (as first written)
Working thesis: **the overlap between two networks' top subspaces after a fitted rotation has a large floor set by the activation spectra; only the excess over that floor is evidence, and we measure what that excess consists of across task families.**

Supporting claims, each still to be established beyond one GMM task:
1. The floor equals the spectrum-matched surrogate and the full scramble (held: 8 nets per shape, two shapes).
2. Trained twins exceed it by 0.22-0.29; init twins do not (held, same scope).
3. The excess splits into class-level and sample-level parts (256 x 32 only; exploratory, no thresholds).
4. Pairwise rotations compose across three nets; surrogates lose 0.16-0.18 (held, same scope).

Not claimed: a "shared code" as opposed to shared latent variables. The current metric cannot separate them.

## Prior work, and what it does to novelty
Quick search on 2026-12-28, search summaries only; no paper has been read.
- Gröger, Wen, Brbić, "Revisiting the Platonic Representation Hypothesis: An Aristotelian View" (ICML 2026, arXiv 2602.14486): permutation null-calibration for similarity metrics. Our full scramble is a permutation null, so "calibrate against a null" is **not** ours.
- Ding et al. 2021 (statistical testing of similarity); Cui et al. 2022 (deconfounded similarity, arXiv 2202.00095): earlier null and baseline work.
- arXiv 2502.18710 (convergent learning audit, Procrustes, untrained baseline); arXiv 2605.24577 (Procrustes transfer between seeds).
- No result found for a spectrum-matched surrogate on fitted-rotation subspace overlap, or for a three-net composition test. Absence in a quick search is weak evidence.

So the paper has to rest on: why this metric has a floor that large (mechanism), what survives above it (class vs sample), and composition consistency. Project P4 (PRH validation) already uses spectrum-matched and scramble controls; cite it, and tell PRH before we write that section.

## Gaps a reviewer would hit
| Gap | Fix (work package) |
|---|---|
| One task family, one task draw | W3, W4 |
| Gaussian task with isotropic within-class noise: little to share beyond class means | W3 structured families |
| No explanation for a 0.61-0.685 floor at chance 0.01-0.035 | W1 |
| "75% of floor-to-ceiling" assumes the metric is linear in shared fraction | W1 ground truth |
| k = 9 only; 0.90 is identical at both shapes and unexplained (possibly 8 of 9 directions, or an eigengap effect) | W2 |
| Why not a held-out metric with a zero floor? | W2 |
| 28 pairs from 8 nets are not independent | W4 statistics |
| Gaussian surrogate is idealised (ReLU activations are not Gaussian) | W2 |
| Shared code vs shared latents | stated limit; optional W6 |

## Work packages

### W0. Housekeeping (local)
Read the prior work above properly and widen the search; write a related-work note with what is and is not new. Update the Hopper task and the README disposition line. Send PRH an FYI.

### W1. Mechanism and ground truth (laptop CPU)
- Hypothesis for the floor: with no real correspondence, the fitted rotation still matches principal axes by variance rank, so overlap is high whenever spectra are steep. Test it: predict the floor from the two spectra alone; check it does not fall with more samples (unlike a small-sample bias).
- Synthetic activations with a set shared fraction f of the top subspace, real spectra: calibration curve of metric vs f, at both widths. Decides whether "excess / (ceiling - floor)" means anything, and replaces it if not.

### W2. Metric and null audit (existing nets; laptop for 256, H200 optional)
- Metrics: F5 overlap, held-out paired transport R², Procrustes shape distance, debiased CKA, SVCCA, mutual kNN.
- Nulls: Gaussian spectrum surrogate, a non-Gaussian surrogate (marginals preserved), within-class scramble, full scramble.
- Sweeps: k (1 to 30), sample count, layer; eigengap at k.
- Output: a table of floor and excess for every metric x null. If a held-out metric has no floor and the same conclusions, the paper recommends it and says so.

**Gate 1 (before any new training).** Continue if the floor is explained or at least predictable, and an excess remains that a plain permutation calibration does not already tell us everything about. Otherwise write a short note instead of a paper.

### W3. Task families
| Family | Why | State |
|---|---|---|
| GMM, isotropic (C = 10) | control, current result | exists |
| GMM with shared within-class latents (new) | ground truth for sample-level sharing | build |
| Random-teacher labels on Gaussian input (new) | non-mixture task structure | build |
| MNIST, whitened | real data | nets exist at 256 (20) |
| Fashion-MNIST, whitened | real data, harder | nets exist at 256 (32) |
| CIFAR-10, whitened (new) | real data, much harder; an MLP will be far from state of the art | build |

- 3 task instances per family (GMM task seed; teacher seed; projection seed or class subset for images). The instance, not the net pair, is the unit of replication.
- 12 init seeds per instance, **all new nets** for the confirmatory run. Existing GMM results count as discovery.
- 6 x 3 x 12 = 216 nets per shape.
- Catch: `train/mnist_task.py` projects 784 inputs to the net width before whitening. At 1024 that is rank-deficient, so image inputs cannot have identity covariance. Either MNIST and Fashion stay at 256, or the 1024 cell uses a documented padded variant. CIFAR (3072 inputs) is unaffected.

### W4. Preregister and run the confirmatory study
- Preregister: predictions per family for excess over floor (trained), no excess (init), composition loss, class vs sample split, cross-instance and cross-family pairs at the floor; convergence criterion for including a net (relative to each family's empirical ceiling); analysis code frozen.
- Statistics: per-instance summaries, net-level bootstrap or jackknife within instance, variation across instances and families reported separately.
- Shapes: 256 x 32 and 1024 x 16. Note they also differ in weight decay (0 vs 0.3 in the existing runs), so width is not isolated; either match it in the new nets or say so.

**Gate 2 (after the 256 x 32 run).** Look at it before spending the 1024 budget.

### W5. Paper
Outline: the metric and its floor; why (W1); audit (W2); families (W4); composition; limits. Figures: floor vs true by layer, calibration curve, metric x null table, per-family excess, composition. Release: nets and analysis on HF, scripts here, one command per figure. An independent pass re-derives every number from the JSON before submission. Venue suggestion: TMLR (rolling, takes careful methods and negative results).

### W6. Optional: shared code vs shared latents
Intervention transfer: move a causal edit from net A to net B through R and measure B's output change, against the same controls. Would upgrade the paper's claim; separate preregistration. Recommend deciding after Gate 2.

## GPU time
Basis: recorded wall times (256 x 32: about 64 s per net batched; 1024 x 16: about 840 s per net unbatched; SN2 analysis: 34 min for 28 pairs plus cross-task). The hardware behind the training times is recorded only as "cuda". Batched speed-up at 1024 is assumed, not measured.

| Item | Where | Estimate |
|---|---|---|
| W1, W2 at 256 | laptop | no H200 |
| W4 training, 256 x 32, 216 nets | H200 | ~4 h |
| W4 analysis, 256 x 32 | H200 | ~2-4 h |
| W4 training, 1024 x 16, 216 nets | H200 | ~10-17 h batched (50 h unbatched) |
| W4 analysis, 1024 x 16, 30 pairs per instance | H200 | ~10-15 h |
| **Total** | | **~30-40 h H200** (256 only: ~6-8 h) |

A short pilot (one 1024 batch and one pair analysed) replaces these estimates before the big submission. The pod is shared with PRH, whose jobs are being queued as of 2026-12-28, so elapsed time depends on the queue. Jobs go through `Rosetta_Compute/jobs/` after James says go.

Storage: 1024 x 16 nets with inits are about 134 MB each, about 29 GB for 216 nets; 256 x 32 about 4 GB. Upload-verify-prune to HF; check the private quota shared with PRH first.

## Order
W0, then W1 and W2 (local), Gate 1, W3 builds and pilot, preregistration, 256 run, Gate 2, 1024 run, W5.

## For James
1. Is the framing right: a methods paper about the floor, with the twin result as the finding, not a "networks share a code" paper?
2. H200: approve about 30-40 h in two stages (6-8 h first, the rest after Gate 2)?
3. Is 1024 x 16 needed? It is most of the cost. Recommendation: yes, but only after Gate 2.
