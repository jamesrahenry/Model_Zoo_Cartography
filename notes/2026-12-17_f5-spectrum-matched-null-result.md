# F5 against a spectrum-matched null (SN1, 256 wide)

*Written: 2026-12-17 16:20 UTC. Preregistration `arc_chain/prereg/SN1_PREREG_F5_SPECTRUM_NULL_256.md` (7fea89d); script `census/procrustes_spectrum_null.py` (committed before the run); data `census/procrustes_spectrum_null.json`. CPU, 8 twins of `probe_d32_c10_head` (28 pairs), 4096 shared inputs, k = 9, 3 surrogate draws per pair-layer. Headline = median over layers 8..31. Exploration phase.*

## Failed predictions (first)
None: SN1-SN5 all pass.

| Median over layers 8-31 | value |
|---|---|
| trained twins, true correspondence | 0.901 |
| trained, spectrum-matched surrogate, independent bases (S_indep) | 0.610 |
| trained, full scramble (from 2026-12-16 run) | 0.606 |
| trained, surrogate with shared latent samples (S_shared) | 0.9995 |
| trained, rotation transported to a third net (pair-specific R) | 0.045 (chance 0.035) |
| init twins, true / S_indep | 0.348 / 0.312 |
| cross-task (c10 net vs MNIST net), true / S_indep | 0.739 / 0.724 |

## Reading
1. **The floor is the spectrum.** A surrogate with each net's real activation spectrum and nothing else (independent random bases, no correspondence) reads 0.610, within 0.004 of the full-scramble floor (0.606). The "0.54-0.62 floor" from the scramble run is therefore a property of low-rank activation spectra, not of the scramble procedure.
2. **Trained twins sit 0.29 above that floor** (0.901 vs 0.610), init twins 0.035 above (0.348 vs 0.312, within the pair spread). So the trained-twin excess is real, and the init control's 0.35-0.39 was almost entirely floor.
3. **Position between floor and ceiling.** S_shared (identical latent samples, independent random bases) reads 0.9995, a positive control: the metric recovers an arbitrary rotation when the code really is shared. Twins land at (0.901 - 0.610) / (0.9995 - 0.610) = 75% of the way from floor to ceiling. Together with the 2026-12-16 scramble result (class-level geometry carries most of the excess; sample-level correspondence adds ~0.07), the twin code is shared mainly at the class/task level, not sample by sample.
4. **No single rotation serves all twins.** A rotation fit on twins (i, j) and applied to a third net k gives 0.045, at chance. This does not show the rotations are unrelated: if the nets share one code in different bases, R_ik should equal R_ij R_jk. That composition test is SN3 (\`arc_chain/prereg/SN3_PREREG_F5_ROTATION_COMPOSITION.md\`); until it is run, "rotated privately" overstated what the transport test showed.
5. **Cross-task pairs sit on the floor.** c10-vs-MNIST reads 0.739 against its own surrogate 0.724; no cross-task shared structure is visible by this metric (the earlier F5 cross-task numbers were floor-dominated too).

## Caveats
One task (10-class GMM), 8 nets; pair standard deviation of the headline: trained true 0.016, S_indep 0.007 (over 28 pairs; no confidence intervals beyond that). The surrogate is Gaussian given the spectrum; real activations are not, so it is an idealised null (P4's choice too). Transport used one third net per pair. The 1024-wide grid-4 version (SN2) is for H200 session B and is not yet written.


*Updated: 2026-12-18 17:00 UTC. Wording in reading 4 corrected (was "Rotations are pair-private ... each net's depth code is rotated privately"); the transport number is unchanged.*
