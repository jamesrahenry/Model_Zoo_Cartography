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
