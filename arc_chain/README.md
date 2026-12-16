# arc_chain/ — the frozen ARC chain on trained weights

*Written: 2026-10-28 18:42 UTC.*

Chain-side analysis for the ARC Phase 2 write-up `WRITEUP_POST_2026-10-28.md` (forum post text). The nets, trainer
and grid preregistrations live in `../grid/` and `../train/`; this directory holds the scripts that run the frozen
#331937 estimator against Monte Carlo truth on those nets, the extraction tests, and their result files.

- `prereg/` — A1, A1b (synthetic aligned update) and I1–I3 (weights-only extraction) preregistrations, each committed
  before its run; commits and SHA-256 prefixes are in the write-up's §8.
- `results/` — one JSON per analysis (grid 1 P1–P5 incl. the amended-inclusion file, grid 2 Q1–Q5, grid 3 H1–H5,
  grid 4 K1–K4, pilot anatomy / decomposition / ablation / slice search / wd sweep, A1/A1b, I1–I3 summaries).
- `mzc_grid*_prereg_analysis.py`, `mzc_grid_q5_chain.py` — the preregistered analyses; `mzc_*` others — pilot scripts;
  `a1_synthetic_*.py`, `i[123]_*.py` — A1/A1b and I1–I3.

Inputs: per-net JSONs and seed-0 weights from `grid/run_grid.py` (default `~/rosetta_data/mzc_grid*`), and the frozen
estimator (the archive graded as #331937, flopscope 0.12.3), passed by path where a script needs it. Scripts that import
the estimator take its location as an argument or `sys.path` entry; nothing here modifies it.

## Ported from the ARC canary repo (2026-12-16 17:58 UTC)

The ARC Challenge repos were mothballed and the work continues here. Ported byte-for-byte from
`arc-whitebox-canary/phase2/` (private; commits in parentheses), so preregistration SHA-256s still match:

- `prereg/M1_PREREG_MARIUS_ON_TRAINED.md` (465d825; sha256 `8ac6a4ae...`), `prereg/M2_PREREG_MARIUS_HEADS_OFF.md` (558c871),
  `prereg/I4_PREREG_CHAINED_EXTRACTION.md` (b9e6214) — all committed before their runs.
- `marius_m1_analysis.py` + `results/marius_m1_results.json` (34410de): Marius Binner's public estimator (#337501, MIT) vs our
  frozen chain on 36 trained grid-4 nets. Controls pass (1e-8); coherent failure; 7-44x our chain's error in every cell
  (M2 criterion fails narrowly at 7.4x in one cell); error large at every decay level (M4 fails, Spearman 0.37).
- `marius_variant_runner.py` (558c871): runner that switches his learned heads off using his own ablation logic. **M2 was
  preregistered and the runner written, but no M2 result was ever produced.** Needs his submission folder passed as an argument.
- `i4_chained_extraction.py` + `results/i4_chained_extraction_summary.json` (dda58e8): chained prefix/suffix-product subspaces.
  Accuracy success 49/64 vs 3/64 for I1; undecayed 29/43 vs 0/43; 16 directions per layer; but 14% of ARC fidelity and the
  update's own subspace is not recovered (E1 fails). Same method as `../mzc_toolkit/chained_subspaces`.

Also ported byte-for-byte (2026-12-16, canary commits 6d94ff7 and 50a2e36), with results in `results/`:
- `pr_probe.py` / `results/pr_probe.json`: participation ratio of the pre-activation covariance per layer, grid-4 nets vs their inits. PR falls from 290 (init, layer 2) to 9-16 in every trained net (about C-1 directions) but does not track the chain's coherent shortfall the way decay does.
- `scale_mode_probe.py` / `results/scale_mode_probe.json`: activation-norm fluctuation V_L is 13-20x larger in trained nets (0.39-0.59) than in their inits (0.030), but does not track the shortfall (Spearman -0.32 vs 0.93 for -ln alpha).
Both need a GPU, `~/rosetta_data/mzc_grid4*`, and `train/train_mlp_batched.py`; they were not re-run on port.
