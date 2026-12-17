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

## Data (Hugging Face: `james-ra-henry/MZC-Corpus`, public)

- **Phase-1 shape (width 256, depth 32):** 1,569 trained nets in 69 families (widths 64-512, depths 8-64, GMM C = 2..72, whitened MNIST / Fashion-MNIST, several budgets and learning rates).
- **ARC Phase-2 shape (width 1024, depth 16):** 336 nets in 32 `p2_w1024_d16_*` corpus families (GMM class sweeps, two weight-decay arms, C-wall families; 8-16 seeds per config), plus nets from four preregistered grids under `grid/` (steps x weight decay, seeds; per-net analysis records for all, weights for a subset: all 72 nets of grid 4, seed-0 or fewer elsewhere). GMM tasks only at this shape.
- Heavy data lives on HF; this repo holds code, notes and small result JSONs. `train/corpus_io.py` re-downloads pruned nets; `analysis/` restores the per-net analysis files:
  `hf download james-ra-henry/MZC-Corpus --repo-type dataset --include "analysis/*" --local-dir . && rsync -a analysis/ ./ && rm -rf analysis/`

## What we think we know (each with a note and caveats)

- **Input layer carries task rank** (Phase-1, September digest F1): input-layer significant dimensions = C - 1 for C-class tasks, at every separation tested; weight decay >= 0.3 hides it from the fixed-floor counter.
- **Expressivity wall** (F6): convergence falls from 1.00 (C <= 25) to 0.00 (C = 50) at width 256; mid-net code saturates near 14 effective dimensions.
- **Training leaves a cross-layer relay** and shrinks the random bulk by AdamW's closed-form factor (ARC chain work, `arc_chain/`).
- **"Live quarter"** (`arc_chain/LQ1_*_RESULTS.md`): deep random nets are already ~47% "off" at the last layer; training takes it to ~71-80%; the live set is a property of the weights and is not carried neuron-to-neuron between layers.
- **HTSR/SETOL alpha** (`arc_chain/AL1_RESULTS.md`, `AL2_RESULTS.md`): the weight-spectrum tail exponent tracks update size and the relay score; SETOL's ERG condition depends on the scale convention and was not reproduced.
- **Procrustes overlap between same-task twins is mostly floor plus class-level geometry** (`notes/2026-12-16_*`, `notes/2026-12-17_f5-*`): a spectrum-matched null reads 0.61 against 0.90 for twins; rotations are pair-private.

Plan of record: `notes/2026-12-17_h200-test-plan.md`.

## Testing

`pip install -r requirements.txt -r tests/requirements.txt && pytest` (CPU only, synthetic data; see `tests/README.md`).

## License

MIT (`LICENSE`). Vendored code (`PROVENANCE.md`) is compatibly licensed (authored by jamesrahenry; `arc-whitebox-replication` is additionally MIT).
