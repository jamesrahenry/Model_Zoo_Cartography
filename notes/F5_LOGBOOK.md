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
