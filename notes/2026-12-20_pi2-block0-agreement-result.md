# Why block 0 already agrees: input baselines and the class-mean subspace (PI2)

*Written: 2026-12-20 14:53 UTC. Preregistration `arc_chain/prereg/PI2_PREREG_INPUT_BASELINE.md` (b0ac516) with amendment 1 added after the main run; scripts `census/pi2_input_baseline.py`, `census/pi2_amend.py`; data `census/pi2_input_baseline.json`, `census/pi2_amend.json`. Local CPU; 8 twins per shape (`probe_d32_c10_head` 256 x 32, `p2_w1024_d16_c10` 1024 x 16); N = 1500, k = 10, class means removed. Follows PI1, where E (mid minus block 0) was about 0 at 1024 x 16 because trained twins already agree at block 0.*

## Failed predictions (first)
- **PI2-3 FAIL:** trained layer-0 overlap with the class-mean-span baseline (CM9) minus the random-subspace control (R9) was 0.054 (256) and 0.013 (1024); needed 0.1.
- **PI2-4 FAIL:** twins' layer-0 agreement (0.42 at 1024) is more than 1.5 x the CM9 overlap (0.020).
- **Both failures are confounded by my baseline.** CM9 used *sample* class means (150 per class); their noise (norm 1.3 at 256, 2.6 at 1024) against a true mean norm of 2.06 makes the sample span overlap the true class-mean span by only 0.75 (256) and 0.42 (1024). Amendment 1 (written after seeing the failure, predictions registered before the rerun) uses the task's true post-whitening means (CM9T).
- **Amendment A2 FAIL:** a net's own top-9 W0 input directions (W9) explain only 0.196 (256) and 0.295 (1024) of its layer-0 neighbours (needed 0.5): layer-0 neighbours are not just the projection onto the learned 9-dim subspace; the remaining random bulk of W0 still contributes.

## Passed
- **PI2-1:** trained layer-0 overlap with raw-input neighbours (IN) is 0.055 (256) and 0.019 (1024), far below the twins' layer-0 agreement (0.28, 0.42). Block-0 agreement is not input geometry.
- **PI2-2:** init layer-0 overlap with IN is 0.155 (limit 0.2); random layers preserve input neighbours only weakly, trained layers even less (trained 0.019 vs init 0.155 at 1024).
- **A1:** with the true class-mean span (CM9T), trained layer-0 overlap is 0.184 (256) and 0.254 (1024) against 0.009 and 0.007 for the random control.
- **A3:** the twins' W9 neighbours agree with each other at 0.592 (256) and 0.480 (1024), at least half the twins' layer-0 agreement.
- **A4:** each net's W0 top-9 subspace overlaps the true class-mean span at 0.989 (256) and 0.980 (1024) (the input-layer rank finding, `docs/findings/01`), and twins' top-9 subspaces overlap each other at 0.978 and 0.961.

## Reading
1. **Twins share their input layer's learned subspace, and it is the class-mean span.** W0's top 9 directions are the class-mean simplex (0.98-0.99), the same one in both twins (0.96-0.98). This is why block 0 already agrees and why cross-task nets (a different, 39-dim span) and init twins (no span) do not.
2. **The mid-depth plateau is almost exactly what a shared 9-dim subspace allows.** Two nets that both read the same 9-dim class-mean subspace, differing a little in which basis and leakage, agree on within-class neighbours at 0.59 (256) and 0.48 (1024). The twins' agreement plateaus at 0.60 (256, layers 3-4) and 0.48 (1024, layer 3), nearly identical. So the agreement ceiling in these nets is set by what the shared subspace carries, and depth adds nothing beyond it.
3. **Why E is positive at 256 and about 0 at 1024.** At 1024, layer 0 already reaches 0.42 of a 0.48 ceiling (88%); the input has many more irrelevant dimensions, and trained W0 puts 68% of its energy in the top 10 directions. At 256, layer 0 reaches only 0.28 of 0.59 (47%): the random bulk still contributes at layer 0 (W0 top-10 energy 58%, within-class participation ratio 74 at layer 0 vs 19 at layer 1), and layers 1-3 clean it up. E measures that clean-up.
4. **What this means for the instrument.** E subtracts the first block as "what shallow shared content gives". In these nets block 0 already holds the shared task structure (the class-mean subspace), so subtraction can erase real agreement. The input-space baselines separate "input geometry" (IN, small) from "shared learned subspace" (large); an embedding-layer baseline in a text model would correspond to IN, not to block 0.

## Caveats
8 nets per shape, one task family (GMM, whose only shared learned structure is the 9-dim class-mean span, which makes the picture unusually clean); one task draw; PI2's CM9 flaw and the post hoc amendment are disclosed above. Text models have many more shared features per instance, so none of this transfers as a claim. No comparison made with later-layer agreement beyond the plateau value.
