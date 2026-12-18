# Model Zoo Cartography (MZC)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22017454.svg)](https://doi.org/10.5281/zenodo.22017454)

> **Active research in progress, not a finished or paper-ready artifact.** *Updated: 2026-12-17 16:31 UTC.*
> `main` changes continuously; preregistrations, scripts and result notes (including failed predictions) are committed as they are written, and nothing has been peer-reviewed or submitted.
> Older statements get superseded by newer dated notes. Scope is narrow: bias-free ReLU MLPs (mostly 256 x 32 and 1024 x 16), mostly Gaussian-mixture tasks, Adam/AdamW.
> The Zenodo DOI is a **v0.12 snapshot of the August 2026 draft** and does not contain `arc_chain/` or `mzc_toolkit/`; cite the repository and a commit hash for later material.

> **Made with AI.** Most of the code, analyses, preregistrations and notes in this repository were written and run by Claude (Anthropic) through Claude Code, under James Henry's direction; commits carry a \`Co-Authored-By: Claude\` trailer. James chooses the questions and directions and decides what is kept.
> AI-written code and analyses can contain mistakes, so treat results as research in progress and check anything you depend on. Where a number matters, the script that produced it and its preregistration are linked from the relevant note.

**Question.** Where does training leave a signature in a deep MLP, relative to the statistical skeleton the same architecture has before any training?

**Origin.** ARC's White-Box Estimation Challenge asked for output statistics of *random*-weight (He-Gaussian, bias-free ReLU) MLPs; random-weight moment propagation is an analytic null model of an untrained net. MZC trains populations of nets at ARC's architectures (everything fixed except training) and compares them with that null, using manifold-census tooling (eigenspectra, Marchenko-Pastur floor, feature tracking) on weights and activations. The ARC challenge is over and MZC does not reopen it.

## What is here

| Path | Contents |
|---|---|
| `train/`, `corpus/`, `grid/` | Trainers; the trained-net corpus (weights + full provenance per net); the preregistered ARC-shape grids |
| `census/`, `null_baseline/` | Weight/activation census, Procrustes overlap controls; analytic random-init baseline (code vendored from AMC and ARC, see `PROVENANCE.md`) |
| `arc_chain/` | Frozen-ARC-chain analyses on trained nets, preregistrations (`prereg/`) and result notes (`*_RESULTS.md`) |
| `mzc_toolkit/` | numpy-only instruments for weights-only structure detection in bias-free ReLU MLPs |
| `notes/`, `FINDINGS.md` | Dated working notes; the findings digest (September, partly superseded: read its "Later results" first) |
| `paper/` | August-September draft, never submitted, not current |

## The zoo (Hugging Face: `james-ra-henry/MZC-Corpus`, public; 2,455 corpus nets + 516 grid nets)

Every net is a bias-free ReLU MLP (`x @ W`, He-Gaussian init, no norm or skip layers), trained as a classifier with Adam/AdamW; weights and full per-net provenance (task, hyperparameters, seed, outcome, accuracy) are on HF, never in git. Many nets also store their init (the AD1/LQ2 extraction jobs will report exactly how many).
The `outcome` label (`converged` / `partial` / `stalled`) is per net in its provenance; "conv." below is the share labelled `converged`. All tasks are Gaussian mixtures (GMM, whitened, separation 3.0 unless noted) except the real-data rows.

**Corpus (`corpus/<family>/`)**

| Group | Families | Nets | Shape(s) | What varies | Purpose | Conv. |
|---|---|---|---|---|---|---|
| Class-count sweep | 16 | 322 | 256 x 32 | C = 2..50 | where the input layer's rank law and the expressivity wall sit | 72% |
| Separation dial | 4 | 80 | 256 x 32 | separation 1.5-6.0, C = 10 | task difficulty vs structure amplitude | 96% |
| Weight-decay sweep | 6 | 139 | 256 x 32 | wd 0.01-1.0, C = 10 | decay shrinks the random bulk (F7) | 100% |
| Width / wall / budget series | 34 | 800 | 64-512 x 32 | width, C 5-72, lr 3e-5..3e-4, 20k-200k steps | does the wall move with width, lr and budget | 55% |
| Depth series | 7 | 176 | 256 x 8-64 | depth, lr, steps | depth effects, training at extreme depth | 59% |
| Real data | 2 | 52 | 256 x 32 | whitened MNIST, Fashion-MNIST | check beyond Gaussian mixtures | 0% (all partial) |
| Frozen-layer compensation | 34 | 544 | 256 x 32 | which layer is frozen at init | does training compensate for a frozen layer | 94% |
| ARC Phase-2 shape | 35 | 342 | 1024 x 16 | C = 2..55, wd 0-0.3, lr, wall families | ARC's actual architecture: class sweeps and the C-wall | 79% |

**Preregistered grids (`grid/` on HF; 1024 x 16 unless noted; per-net analysis records for all, weights for a subset)**

| Grid | Nets (weights on HF) | Design | Purpose |
|---|---|---|---|
| 1 | 210 (35) | 7 weight-decay levels (0-1.0) x C in {2, 5, 10, 25, 50}, 6 seeds, 20k steps | remnant / decay law (preregistration P1-P5) |
| 2 | 162 (27) | 9 rows: 512x16 (GMM, MNIST, Fashion), 1024x8, 1024x24, lr 1e-4..1e-3, 5k-60k steps | does the law generalise (Q1-Q5) |
| 3 | 72 (9) | 3 training lengths x decay levels, 8 seeds | decouple decay from training time (H1-H5) |
| 4 | 72 (72) | same 9 cells, fresh seeds, every net's weights saved | chain error vs decay or update size (K1-K4); basis of the live-quarter and alpha analyses |

(Only seed 0 of each grid cell had weights saved in grids 1-3, hence the gap between nets and weights. The 2,455 corpus nets include the 1,569 counted in the September digest plus later families; the older digest numbers are historical.)
Heavy data lives on HF; this repo holds code, notes and small result JSONs. `train/corpus_io.py` re-downloads pruned nets; restore the per-net analysis files with:
\`hf download james-ra-henry/MZC-Corpus --repo-type dataset --include "analysis/*" --local-dir . && rsync -a analysis/ ./ && rm -rf analysis/\`

## What we think we know (one page per claim, with evidence tier and caveats: [docs/findings/](docs/findings/README.md))

- **[Input layer carries task rank](docs/findings/01-input-layer-rank-law.md)** (Phase-1, September digest F1): input-layer significant dimensions = C - 1 for C-class tasks, at every separation tested; weight decay >= 0.3 hides it from the fixed-floor counter.
- **[Expressivity wall](docs/findings/02-expressivity-wall.md)** (F6): convergence falls from 1.00 (C <= 25) to 0.00 (C = 50) at width 256; mid-net code saturates near 14 effective dimensions.
- **[Training leaves a cross-layer relay](docs/findings/03-relay-and-bulk-shrinkage.md)** and shrinks the random bulk by AdamW's closed-form factor (ARC chain work, `arc_chain/`).
- **["Live quarter"](docs/findings/04-live-quarter.md)** (`arc_chain/LQ1_*_RESULTS.md`): deep random nets are already ~47% "off" at the last layer; training takes it to ~71-80%; the live set is a property of the weights and is not carried neuron-to-neuron between layers.
- **[HTSR/SETOL alpha](docs/findings/05-htsr-setol-alpha.md)** (`arc_chain/AL1_RESULTS.md`, `AL2_RESULTS.md`): the weight-spectrum tail exponent tracks update size and the relay score; SETOL's ERG condition depends on the scale convention and was not reproduced.
- **[Procrustes overlap between same-task twins is mostly floor plus class-level geometry](docs/findings/06-procrustes-overlap.md)** (`notes/2026-12-16_*`, `notes/2026-12-17_f5-*`): a spectrum-matched null reads 0.61 against 0.90 for twins; no single rotation serves all twins (whether rotations compose across three nets is being tested, SN3).

Plan of record: `notes/2026-12-17_h200-test-plan.md`.

## Testing

`pip install -r requirements.txt -r tests/requirements.txt && pytest` (CPU only, synthetic data; see `tests/README.md`).

## License

MIT (`LICENSE`). Vendored code (`PROVENANCE.md`) is compatibly licensed (authored by jamesrahenry; `arc-whitebox-replication` is additionally MIT).
