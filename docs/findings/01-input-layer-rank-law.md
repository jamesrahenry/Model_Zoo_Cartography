# 01. The input layer carries task rank

*Written: 2026-12-17 16:44 UTC. Tier: digest (September 2026, audited 2026-08-13; the Phase-2 wd=0 re-check 2026-09-10). Source: `FINDINGS.md` F1, F7.*

**Claim.** The input weight matrix of a trained net has exactly C - 1 significant dimensions for a C-class task (the rank of the class-mean simplex), counted above the analytic Marchenko-Pastur floor of a He-initialised matrix (sigma^2 = 2/fan_in).

**Evidence.**
- Phase-1 (256 x 32): all 240 individual converged nets over C in {2,3,5,8,10,15,20,25,32} and the separation sweep (1.5-6.0, including a task with Bayes accuracy 0.505) read exactly C - 1, zero exceptions. Real data fits too once outcomes were relabelled against empirical ceilings (whitened MNIST 9.4, Fashion 8.25 vs C - 1 = 9).
- 1024 x 16, wd = 0: under the fixed floor, 59/59 converged nets with C >= 8 read exactly C - 1 (7, 9, 14, 19, 24, 31, 39, 49).

**Where it breaks (and why).**
- C < 8 at width 1024 over-counts (C = 2 reads 32.2, true 1): the trained bulk sits above the analytic He variance for easy tasks. The scale-normalised estimator recovers C = 5, 8 but not C = 2, 3. An instrument issue, not a failure of the law.
- Weight decay >= 0.3 shrinks the bulk below the fixed floor and the counter reads 0 while the structure remains (F7): rank metrics, not Marchenko-Pastur counts, are the structure measure in that regime.

**How measured.** `census/run_census.py` (weight census; no forward pass). Data: `census/*_weight_census.json`. Instrument validated on synthetics at scales 0.02-2.0 (up to 11% error); it does not reach the annihilated regime.

**Not shown.** Other architectures or tasks beyond GMM, MNIST and Fashion; the accretion at C = 50 rests on 3 seeds at 60k steps.

## References

- Papyan, V., Han, X. Y. & Donoho, D. L. (2020). Prevalence of neural collapse during the terminal phase of deep learning training. *PNAS* 117(40), 24652–24663. [doi:10.1073/pnas.2015509117](https://doi.org/10.1073/pnas.2015509117)
- Marchenko, V. A. & Pastur, L. A. (1967). Distribution of eigenvalues for some sets of random matrices. *Mat. Sb.* 72(114)(4), 507–536.
- He, K., Zhang, X., Ren, S. & Sun, J. (2015). Delving deep into rectifiers (He initialisation). [arXiv:1502.01852](https://arxiv.org/abs/1502.01852)
