# 03. A cross-layer relay inside a shrinking random bulk

*Written: 2026-12-17 16:44 UTC. Tier: preregistered (grids 1-4, preregistrations I1-I4, A1/A1b; numbers as reported in `mzc_toolkit/README.md` and `arc_chain/WRITEUP_POST_2026-10-28.md`, not re-derived in the 2026-12 work). 1024 x 16 GMM nets.*

**Claim.** (a) Under AdamW the random part of each layer decays by a closed-form factor; (b) training adds a low-rank update that hands a roughly 16-dimensional subspace from each layer to the next (a "relay"); (c) the relay is visible from the final weights alone, but turning it into a recipe for rebuilding the function from weights alone mostly fails.

**Evidence.**
- Decay factor: alpha = exp(-lr * wd * (steps - 250)) matched 162 nets within 0.019, and the median singular value of a layer divided by a He matrix's recovers it to 0.004 at layers >= 2 (the 108 nets with decay, preregistered Q1). Layers 0-1 are rewritten by training and do not fit.
- Relay: in trained nets the overlap between a layer's top-16 output directions and the next layer's input directions is 0.31 (no decay) to 0.58 (decayed), against chance 0.016, and about chance three layers apart. The toolkit's chain score is >= 10x chance in 92% of 51 trained nets; their inits stay <= 0.016.
- Relative update size rho predicts dependence on the random draw (Spearman 0.90, held-out MAE 0.122); the aligned slice has rank about 2.6 x the class count.

**What does not work.** Rebuilding a net from the weights alone: per-layer subspaces keep accuracy in 5% of draw-dependent nets; one shared subspace in 0 of 54 (I2); chained prefix/suffix products (I4, `mzc_toolkit.chained_subspaces`) keep 95% accuracy in 49/64 (29/43 undecayed) but reach ARC-style fidelity in only 14% and do not recover the update's own subspace. In low-decay nets essentially all directions matter to the chain's own error metric.

**How measured.** `mzc_toolkit` (`triage`, `chained_subspaces`, `decompose`), `grid/`, `arc_chain/i[1-4]_*.py`; preregistrations in `arc_chain/prereg/` and `grid/PREREG*.md`.

**Caveats.** One architecture and one task family (mostly GMM, C = 10); Fashion-MNIST needed a larger slice; the alpha = exp(...) recipe is for AdamW with 500 warmup steps. The 2026-12 re-analyses (04, 05) use the same nets but do not repeat these measurements.

## References

- Loshchilov, I. & Hutter, F. (2019). Decoupled weight decay regularization (AdamW). [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
- He, K., Zhang, X., Ren, S. & Sun, J. (2015). Delving deep into rectifiers (He initialisation). [arXiv:1502.01852](https://arxiv.org/abs/1502.01852)
- Marchenko, V. A. & Pastur, L. A. (1967). Distribution of eigenvalues for some sets of random matrices. *Mat. Sb.* 72(114)(4), 507–536.
