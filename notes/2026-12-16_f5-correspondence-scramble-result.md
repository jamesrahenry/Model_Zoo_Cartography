# F5 correspondence-scramble result (transplant of P4 §3.7)

*Written: 2026-12-16 UTC. Script `census/procrustes_scramble.py`, data `census/procrustes_scramble.json`. Design: `notes/2026-09-25_prh-correspondence-scramble-transplant.md`. 8 same-task twins (`probe_d32_c10_head`), 28 pairs, 4096 shared GMM inputs, fit/test halves, k = 9, 3 scrambles per pair, mean over pairs. Not preregistered beyond the 2026-09-25 design note (no thresholds were set); no confidence intervals.*

Mean Procrustes-recovered top-9 overlap (chance 0.035):

| | L0 | L2 | L4 | L8 | L16 | L31 |
|---|---|---|---|---|---|---|
| trained, true correspondence | 0.988 | 0.998 | 0.996 | 0.900 | 0.901 | 0.901 |
| trained, **within-class scramble** (fit half) | 0.954 | 0.996 | 0.996 | 0.852 | 0.827 | 0.835 |
| trained, full scramble | 0.195 | 0.573 | 0.608 | 0.599 | 0.620 | 0.543 |
| init, true | 0.075 | 0.131 | 0.198 | 0.274 | 0.335 | 0.387 |
| init, within-class / full scramble | 0.049 | 0.100 | 0.143 | 0.205 | 0.295 | 0.367 |
| raw (no rotation), trained | 0.035 | 0.035 | 0.035 | 0.041 | 0.042 | 0.046 |

Class means were preserved to 1e-13 (verified). F5's headline reproduces (0.90 at depth vs 0.39 for init).

## Reading
1. **Not P4's pattern, but most of F5 survives.** P4 found scrambling *raised* the metric; here the within-class scramble lowers it only from 0.90 to 0.83-0.85 at depth. About 92% of F5's depth number remains after destroying which sample goes with which, with class means intact.
   The sample-level correspondence contributes about 0.06-0.07; the rest is class-level geometry (shared because the twins have the same task) plus a floor.
2. **There is a floor.** A full scramble (class structure destroyed too) still reads 0.54-0.62 in trained nets, 17x chance: Procrustes on the dominant directions of low-rank activations aligns them with no correspondence at all. Trained: floor 0.54-0.62, class-level geometry adds about 0.22-0.29, sample-level correspondence the last 0.06-0.07.
3. **The init control was mostly floor.** init true 0.387 vs init scrambled 0.367 at L31: the "0.38 for init controls" in F5 measures the floor of a spectrum-matched random net, not an absence of structure. Trained twins sit 0.5 above it, but of that gap most is class geometry, which any two nets of the same task share.
4. **What F5 can still claim:** same-task twins share a rotation-equivalent depth code at the level of task/class geometry (consistent with "sharing is coordinate-bound" and the L0 rank law). It should not be quoted as evidence of sample-level agreement, nor as "0.90 vs 0.38" without the 0.54-0.62 full-scramble floor beside it.

## Caveats and next
One task (10-class GMM), 8 nets, 3 scrambles; the machine was oversubscribed (run took 9 h 20 min). A spectrum-matched random-basis null (P4's own control) would separate the floor further than the scrambles do. Cross-task pairs (c10 vs MNIST) were not scrambled. Candidate follow-ups: spectrum-matched null; scramble on the grid-4 nets (1024 wide); fold into FINDINGS F5 (done below as a dated addendum).
Cross-project: flagged to PRH 2026-12-16 as an instrument-validity cross-check for P4 (shared instrument question, not shared conclusion).
