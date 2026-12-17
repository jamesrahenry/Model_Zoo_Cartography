# 05. HTSR / SETOL alpha on trained MLP layers

*Written: 2026-12-17 16:44 UTC. Tier: preregistered (`arc_chain/prereg/AL1_PREREG_HTSR_SETOL_ALPHA.md`, `AL2_PREREG_SCALE_NORMALISED_ERG.md`). Results: `arc_chain/AL1_RESULTS.md`, `AL2_RESULTS.md`. Reference paper: Martin and Hinrichs, arXiv 2507.17912 (archived in the Rosetta Program's external-papers folder). 72 grid-4 nets + inits; AL2 also 40 held-out Phase-2 nets.*

**Claim.** The power-law exponent alpha of a layer's weight-spectrum tail (HTSR), computed from one net's weights with no init and no data, tracks how much training rewrote the net and the cross-layer relay. SETOL's ERG condition (sum of ln of tail eigenvalues = 0 where alpha = 2) could not be confirmed here.

**Evidence.**
- Median-layer alpha vs update size rho: Spearman -0.95; vs the toolkit relay score: -0.93; vs decay: -0.77. After controlling for decay: rho -0.89, relay -0.84 (post-hoc).
- Inits: alpha > 6 in 100% of layers (median 21); trained: 76% of layers in the heavy class (2, 6), none at or below 2, median 3.84.
- Decay still explains the chain's coherent error better (0.93) than alpha (0.67); alpha-hat adds almost nothing beyond decay (partial 0.29, passed by a hair).
- ERG gap vs alpha: Spearman 0.88-0.99 under three scale conventions, held-out 0.76-0.99.

**What failed.** At the stored weight scale every layer has lambda_max < 1, so the ERG test (AL1's AL6) was degenerate. Under three preregistered rescalings (AL2) the gap's sign disagrees between conventions in 31% of layers, never closes (24%, 0% and 0% of the 34 trained layers with alpha < 2.5 have |gap| < 0.25), and does not shrink toward zero as alpha falls. The gap and alpha are near-copies of each other, which is weak evidence for SETOL's mechanism.

**How measured.** `arc_chain/al1_htsr_setol.py`, `al2_eigs.py`, `al2_analysis.py`, `spectral_fit.py`; eigenvalues saved in `arc_chain/results/al2_eigs_*.npz`.

**Caveats.** One architecture and task family; the N3 scale convention is ours, not the paper's; the ERG definition follows the paper's description but was not checked against the authors' code. Follow-up (alpha as a calibrated detector across the corpus): `arc_chain/prereg/AD1_PREREG_ALPHA_DETECTOR.md` (not yet run).

## References

- Martin, C. H. & Hinrichs, C. (2025). *SETOL: A Semi-Empirical Theory of (Deep) Learning.* [arXiv:2507.17912](https://arxiv.org/abs/2507.17912)
- Martin, C. H. & Mahoney, M. W. (2021). Implicit self-regularization in deep neural networks (HTSR). *JMLR* 22(165), 1–73. [jmlr.org/papers/v22/20-410](https://jmlr.org/papers/v22/20-410.html)
- Martin, C. H., Peng, T. S. & Mahoney, M. W. (2021). Predicting trends in the quality of state-of-the-art neural networks without access to training or testing data. *Nature Communications* 12, 4122. [doi:10.1038/s41467-021-24025-8](https://doi.org/10.1038/s41467-021-24025-8)
- Clauset, A., Shalizi, C. R. & Newman, M. E. J. (2009). Power-law distributions in empirical data. *SIAM Review* 51(4). [arXiv:0706.1062](https://arxiv.org/abs/0706.1062)
- Marchenko, V. A. & Pastur, L. A. (1967). Distribution of eigenvalues for some sets of random matrices. *Mat. Sb.* 72(114)(4), 507–536.
