# F5 logbook

*Written: 2027-01-01 UTC. Running notes for James and Claude to go through together. No write-ups for now (James, 2027-01-01). Newest entries at the bottom.*

## Open for discussion (not decided)
1. **Subject of the paper.** Claude recommends "this overlap measure misleads in three ways (spectrum floor, reads presence rather than amount, cutoff at k), and here is what twins share measured properly". James wants to talk it through first.
2. Whether and when to run stage 2 (1024 x 16).
3. Venue, and whether this becomes a paper at all.
4. Where stage 1 weights end up (they start in the private run store; the MZC-Corpus dataset is public).

## Where the evidence is
- Plan: `notes/2026-12-28_f5-paper-plan.md`
- Latest results: `notes/2026-12-30_f5p1-floor-mechanism-and-metric-audit.md`, data `census/f5p_lab.json`, `census/f5p_posthoc*.json`
- Related work: `notes/2026-12-30_f5-related-work.md`
- Earlier F5 runs: `notes/2026-12-16_*`, `2026-12-17_*`, `2026-12-18_f5*`

## Entries

### 2027-01-01
- James approved pod time (stage 1, about 4 h). PRH session confirms it can run alongside their queue.
- Built three new families in `train/extra_tasks.py`: hierarchical GMM (sub-cluster ids give ground truth for within-class structure), random teacher (reads an 8-dim subspace; class shares run 5%-14%), CIFAR-10 (projected and whitened like MNIST).
- Wrote preregistration F5P2 (`arc_chain/prereg/`) for the 216-net study, before any of those nets exist.
- Noted: `MZC-Corpus` on Hugging Face is public. Stage 1 outputs go to the private `Rosetta-Runs-2`.

### Laptop pilot and stage 1 start
- Pilot (task seed 0, 12 nets, 3000 steps): final mean validation accuracy `hier` 0.884, `teacher` 0.788 (still rising), `cifar` 0.298. Peak GPU memory 1 GiB; about 10 s per net.
- CIFAR nets memorise: training loss keeps falling (1.46 to 0.46) while validation stays at 0.30. They clear the preregistered inclusion floor (0.20). Worth discussing how much weight they should carry.
- Stage 1 moved from the pod to the laptop (about 4 h here). Started with `train/f5_stage1.py` (436ca53); outputs and log in `~/rosetta_data/mzc_f5/stage1/` (local only, about 3.2 GB, not uploaded anywhere yet).
- Not yet written: the F5P2 analysis script. It must be committed before it first runs on these nets.

### Analysis script committed (700859d)
- `census/f5p2_analysis.py`, tested only on throwaway 101-step nets from the driver dry run; no study net has been analysed.
- Choices fixed now, beyond the preregistration: image tasks draw shared inputs from the test split (CIFAR nets memorise the training split); composition uses 24 random triples per instance; cross-instance pairs match net i with net i of the next instance, on the first one's input; if that neighbour is dropped, Q3 skips the instance and reports it.
- Cost: about 20 min per instance on the laptop CPU; 18 instances run in parallel after training.

### 2027-01-02 00:50 UTC: stage 1 results (preregistration F5P2)
Data: `census/f5p2/` (per instance and `verdicts.json`, `posthoc_norm.json`). Nets: `~/rosetta_data/mzc_f5/stage1/` (local only). All 18 instances analysed; 3 of 216 nets excluded by the inclusion rule.

**Failed predictions (first)**
- **Q1 FAIL.** Trained excess passes everywhere (transport and CCA >= 0.29). But *untrained* transport excess on image tasks is far over the 0.1 limit: CIFAR 0.43-0.46, Fashion 0.47-0.49, MNIST 0.31-0.34 (synthetic tasks about 0.03). Untrained CCA passes (<= 0.09).
- **Q4 FAIL.** Predicted the image families keep less than GMM after within-class permutation. Means: CIFAR 0.35, teacher 0.59, GMM 0.64, hier 0.67, Fashion 0.78, MNIST 0.84. Only CIFAR is lower.
- **Q5 FAIL.** In `hier`, permuting within sub-cluster keeps no more than within class (0.621-0.629 vs 0.616-0.625). The likely reason is my task design: the label is the class only, so the nets have no reason to keep sub-clusters. It says little about the metric.

**Passed**
- Q2: floor formula within 0.016-0.027 of the surrogate in all 18 (limit 0.03; thin on some).
- Q3: cross-instance excess 0.009-0.068, far under half the within-instance excess.
- Q6: GMM overlap at k = 10 is 0.998.
- Q7: composed equals direct (within 0.013); surrogate composed 0.000.

**Twins, held-out transport correlation (trained / untrained)**
| family | val acc | trained | untrained | overlap k=9 | its floor | overlap k=10 |
|---|---|---|---|---|---|---|
| gmm | 0.90 | 0.92 | 0.03 | 0.90 | 0.60 | 0.998 |
| hier | 0.91 | 0.93 | 0.03 | 0.90 | 0.61 | 0.999 |
| teacher | 0.88-0.90 | 0.90 | 0.03 | 0.93-0.95 | 0.57-0.59 | 0.997 |
| mnist | 0.95 | 0.77 | 0.31-0.34 | 0.92 | 0.89 | 1.000 |
| fashion | 0.84 | 0.78 | 0.47-0.49 | 0.92 | 0.83-0.84 | 1.000 |
| cifar | 0.32 | 0.30 | 0.43-0.46 | 0.84 | 0.58 | 0.87 |

**Post hoc: why untrained image nets correlate** (`census/f5p2_posthoc_norm.py`)
Bias-free ReLU nets scale output with input length. Length varies by 20-28% (coefficient of variation) for images and 4% for the synthetic tasks. Dividing activations by input length: untrained transport correlation falls to 0.014-0.020 in all families; trained is unchanged on synthetic tasks and rises slightly on images (CIFAR 0.29 to 0.35).

**What I take from it (for discussion)**
- A zero floor under permutation is not a zero floor for "nothing was learned". Any input property that every network passes through shows up as similarity. Untrained twins are a necessary second baseline, for the held-out metrics too.
- On CIFAR, untrained pairs look *more* similar than trained pairs by transport correlation (and by CKA, 0.43 vs 0.17).
- The F5 overlap's floor ranges from 0.57 to 0.89 across families. MNIST's 0.92 is almost all floor. Raw values cannot be compared across datasets.
- The sharp k = 10 block appears in five families; CIFAR peaks at 10 without the jump.
- The Q4 survival numbers for images include the input-length component and have not been recomputed at unit length.
- CIFAR nets memorise (val about 0.32), so read that row with care.

**Questions to go through together**
1. Subject of the paper (unchanged from above; these results add input length as a fourth way to be misled).
2. Should unit-length inputs (or activations) be the standard from here? It would need a new preregistration.
3. Redo `hier` so sub-clusters matter to the task, or drop it?
4. Keep CIFAR, or replace the MLP-on-CIFAR setting?
5. Is stage 2 (1024 x 16) still worth it, and for which question?

### Discussion with James (recorded 2027-01-02)
James's answers to the five questions above:
1. **This is not a paper. It is a research stream.** The paper plan (`notes/2026-12-28_f5-paper-plan.md`) is kept as history; its gates and outline no longer steer the work.
2. James suggests **varying the input lengths**, given what length turned out to do.
3. Redo `hier`? To discuss.
4. Keep CIFAR: yes.
5. Stage 2 (1024 x 16): worth doing, but review before running.

Claude's suggestions, not yet agreed:
- **Length (2):** length spread makes untrained nets look alike (not unalike). Vary it as a controlled dial on the existing nets. Bias-free ReLU nets are exactly homogeneous, so rescaling an input rescales every activation and nothing has to be retrained; the classifier's argmax is also unchanged by length, so training with varied lengths would not teach these nets to ignore it.
- **`hier` (3):** assign the 40 sub-clusters to the 10 classes with no class-mean structure, so the net must resolve sub-clusters to classify. Then ask at what depth sub-cluster identity is discarded and whether twins discard it together.

### 2027-01-02: length test and scattered-cluster mixture started
- James: run the length test and build the scattered-cluster mixture.
- Preregistered F5L1 (length as a dial) and F5P3 (`scatter`) in `arc_chain/prereg/`.
- Pilot (`scatter`, task seed 0, 4000 steps): mean validation accuracy 0.92, so separation stays 4.0.
- Length test reuses the F5P2 nets; `scatter` nets go to `~/rosetta_data/mzc_f5/stage1b/`.
- The grouped-to-scattered dial I mentioned is not built.
