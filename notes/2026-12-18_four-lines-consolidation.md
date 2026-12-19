# What survived: the four lines after the H200 sessions

*Written: 2026-12-19 04:36 UTC. Internal consolidation, not a write-up; no paper decision is implied. Plan of record: `notes/2026-12-17_h200-test-plan.md`. Every line was preregistered before its data existed (thresholds frozen, failed predictions reported first).*

## One-line verdicts
| Line | Question | Survived | Did not |
|---|---|---|---|
| 1. Alpha (HTSR/SETOL) | Does alpha track training, and does the SETOL ERG condition hold? | alpha tracks update size (-0.95), relay score (-0.93) and decay (-0.77) on grid 4 (AL1, 6 of 7); ERG gap tracks alpha (0.88-0.99) (AL2) | the ERG condition never closes and the sign depends on the scale convention (4 of 6 AL2 predictions fail) |
| 2. Alpha as a detector (AD1) | Is alpha a weights-only trained-vs-init test that transfers? | decay estimate (Spearman 0.85); strong within a width from 256 up (AUROC 0.97-1.0) | pooled AUROC 0.865, threshold false positives 0.90, width 64/128 and depth >= 32 groups fail |
| 3. Live quarter (LQ1, LQ2) | Which neurons are on, and is it general? | live set does not depend on the input law (task vs noise overlap 0.977 at grid 4; 130 of 130 GMM families); live-set membership is not carried layer to layer (98% of families); inits are already about half off and the fraction rises with depth | "training adds off-ness" holds only for shallow or wide-and-16-deep nets (27% overall); alpha vs update size holds in 4 of 9 shape groups |
| 4. F5 Procrustes overlap | Is the 0.90 overlap a shared code? | mostly floor plus a real excess: trained twins 0.22-0.29 above a spectrum-matched null at both 256 x 32 and 1024 x 16; init twins at the floor; rotations compose across three nets with no loss (0.90 composed vs 0.90 direct) | the earlier claim that init controls sit at 0.38 and twins at 0.90 was floor-dominated; cross-task shows a small excess at 1024 (0.065, over the 0.05 limit); "pair-private" was the wrong reading |

## What I would now say, and how strongly
- **Held across shapes (SN1/SN2/SN3, LQ2-3/4):** F5's floor is the activation spectrum (surrogate and full scramble agree to 0.004 and 0.0004); the excess over it is real shared structure carried by one consistent family of rotations; live-set identity is not a property of the input law and is not conserved across layers. Evidence: 8 nets per shape, one task family for F5; 135 families for LQ2.
- **Holds at 1024 x 16 only (grid 4 and the Phase-2 shape):** the dead fraction rises with training (0.44 to 0.62 median); alpha is a strong, detector-grade statistic (AUROC 1.0 at width 1024). These were the shapes ARC's frozen chain was built for, and the main cross-line finding is how much of the grid-4 picture is specific to them.
- **Width is the common confounder.** Init alpha scales with width (4.2 at 64, 20.7 at 1024) while trained alpha is about 4-5 everywhere, so alpha's trained-vs-init gap and its link to update size both vanish at narrow widths (AD1, LQ2-5). Training also lowers rather than raises the last-layer dead fraction in deep narrow nets (LQ2-2). Several statistics validated on one shape do not transfer without a width-aware reference.
- **Not established:** that alpha, the ERG gap or the live fraction is a causal handle on anything; that F5's shared structure is a shared code rather than shared latent variables (S_shared composes perfectly too); any result outside bias-free ReLU MLPs on GMM or whitened-image tasks.

## Process notes (so the record is honest)
- Predictions I got wrong in advance: LQ1 init dead fraction (I predicted <= 0.05, it was about 0.47); SN2-6 (floor falls with width; it rose); the AD1 threshold transferring. Each is recorded as failed, not revised.
- Errors caught on the way: the LQ2 join by net name (names repeat across families) gave identical correlations across groups; fixed to (family, net) and rerun before any write-up. A smoke test of SN2 and SN3 showed me numbers before the real runs; both are disclosed in the preregs. The AD1 alpha fit needed a width-proportional tail-size cap (dated analysis-time deviation, reproduces AL1 to 6e-13).
- The "pair-private" wording, and its fix, are in the SN1, SN2 and SN3 notes.

## Open follow-ups (none started)
1. **Width-normalised alpha** (reference by width, or alpha relative to the init-free He prediction): new prereg; would test whether AD1 becomes transferable.
2. **Why training lowers the dead fraction in deep narrow nets** (LQ2-2): look at which layers and whether the live set shrinks or just becomes less extreme.
3. **F5 beyond one task family:** other class counts and the MNIST/Fashion families; the cross-task excess at 1024 (0.065) with a same-input-geometry control.
4. **Shared code vs shared latents:** the metric cannot separate them (S_shared composes). A test needs something the latents do not determine, such as read-out weights or intervention transfer.
5. **ERG condition:** AL2 suggests it is not testable on these nets without a scale convention fixed in advance; probably a legitimate negative to leave.

## For James
Whether any of this becomes a paper is yours to decide; nothing here has been written up (README and `docs/findings/` describe the state as exploratory). If you want a candidate, the strongest single story is Line 4: the F5 floor is the spectrum, there is a real 0.2-0.3 excess, and it composes; the second is the width dependence of alpha and the live fraction. Both need more than 8 nets and one task family before they would stand as claims.
