# 02. The expressivity wall

*Written: 2026-12-17 16:44 UTC. Tier: digest (August-September 2026), including one registered prediction that was falsified. Source: `FINDINGS.md` F6.*

**Claim.** At a fixed budget, the fraction of nets that converge falls sharply with class count C; the crossing grows only about logarithmically with width, and the mid-network activation code saturates at a small effective dimension whatever C is.

**Evidence.**
- 256 wide, 20k steps: convergence 1.00 through C = 25, 0.95 (C = 32), 0.30 (C = 40), 0.00 (C = 50). Logistic fit C50 = 36.2 [35.2, 37.3], width 2.1 [1.5, 2.6]; seed variance grows tenfold at the crossing; below the wall the Bayes gap grows linearly in C.
- Crossing by width, per-width tuned lr: C50 = 27.8 (w64), 32.3 (w128), 36.2 (w256), 38.8 (w512): about 3.7 classes per width doubling, far from proportional to capacity.
- 1024 x 16: C50 lies in [45, 52], and the lr = 1e-4 rerun (2026-09-17) showed it is a width property, not a fixed-lr artifact.
- Mid-net activation code approaches about 14 effective dimensions (about 21 significant) and is flat within 7% for C = 25-50, converged or not.

**What failed.** The registered prediction that C50 is a constant multiple of the mid-net code ceiling: 2.54 at w128 and 2.53 at w256, but **3.5 at w64**, so it is falsified. The ceiling-to-wall relationship is open.

**Caveats.** Fixed 20k-step budget (tripling it at C = 50 moves accuracy 0.56 -> 0.69, so part of the wall is a compute frontier); Gaussian-mixture tasks; Adam at lr 3e-4 unless noted.

**Data and notes.** `census/transition_curve.json`, `census/c_sweep_summary.json`, `notes/2026-08-13_wall-model-and-separation-axis.md`, `notes/2026-09-08_c50_w1024_wall_plan.md`.

## References

- He, K., Zhang, X., Ren, S. & Sun, J. (2015). Delving deep into rectifiers (He initialisation). [arXiv:1502.01852](https://arxiv.org/abs/1502.01852)
