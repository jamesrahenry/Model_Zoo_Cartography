# F5 related work: what is and is not new

*Written: 2026-12-30 04:15 UTC. From a quick search and partial reads by a subagent plus text greps of two PDFs; not a literature review. Verify every line against the paper before citing.*

| Work | What it has | What it lacks (as far as read) |
|---|---|---|
| Gröger, Wen, Brbić 2026 (arXiv 2602.14486) | permutation calibration for similarity metrics; refits SVD-based scores on each permutation; a width-over-samples baseline | variance-rank mechanism; a floor that does not fall with n; composition |
| Klabunde et al. survey (arXiv 2305.06329) | Procrustes scores of random representations rise with dimension | top-k subspace floor; mechanism. Its appendix reports behaviour in n and d that needs checking against ours |
| Ding, Denain, Steinhardt 2021 | sensitivity/specificity tests; baselines; PC-deletion sensitivity | fitted-rotation subspace floor |
| Cui et al. 2022 (arXiv 2202.00095) | input-space confounding of CKA/RSA | Procrustes floor |
| Kapoor et al. 2025 (arXiv 2502.18710) | alignment audit with untrained-network baseline | independent-activation floor; composition |
| McCann 2026 (arXiv 2605.24577) | Procrustes transfer between seeds | a floor test; composition |

**Not ours:** using a permutation or surrogate null.
**Possibly ours:** the polar-factor mechanism and the floor computed from two spectra; saturation of the fitted-rotation overlap with weak sharing; three-net composition. "Not found" after a quick search.
