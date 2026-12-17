# Model Zoo Cartography (MZC)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22017454.svg)](https://doi.org/10.5281/zenodo.22017454)

*Started 2026-08-10.*

> ## ⚠ Active research in progress. This is not a finished or paper-ready artifact.
>
> *Updated: 2026-12-17 16:20 UTC.* MZC is an exploratory research line, worked on day to day. What that means for you as a reader:
>
> - **It changes.** `main` moves continuously. Preregistrations, scripts and result notes are committed as they are written, including failed predictions. Nothing here has been peer-reviewed or submitted anywhere.
> - **Earlier statements get superseded.** The September digest (`FINDINGS.md` F1-F7) and the paper draft (`paper/DRAFT.md`) predate the work in `arc_chain/` and `notes/`. Where newer results contradict older wording, the newer dated note wins; known cases are listed in `FINDINGS.md` ("Later results").
> - **Narrow scope.** One architecture family (bias-free ReLU MLPs, mostly width 256 depth 32 and width 1024 depth 16), mostly Gaussian-mixture tasks, trained with Adam/AdamW. Nothing is claimed for other architectures, optimisers or transformers.
> - **Where the current work is:** `arc_chain/` (the ARC Phase 2 chain work, preregistrations `arc_chain/prereg/`, results `arc_chain/*_RESULTS.md`) and `notes/2026-12-17_h200-test-plan.md` (the plan of record). A paper may come from the whole body of work later; no paper, submission or release is scheduled.
> - **Citing.** The Zenodo DOI is a **v0.12 snapshot of the August 2026 draft** (it does not contain `arc_chain/` or `mzc_toolkit/`). To refer to later material, cite the repository and a commit hash.
> - ARC Phase 2 is finished and no challenge submission came from this repo; MZC does not reopen it.

Where does training leave a signature in a deep MLP, relative to the statistical
skeleton the same architecture has before any training at all?

## Origin

Two sibling Rosetta programs motivate this one but are otherwise independent of it:

- **ARC White-Box Estimation Challenge** (the ARC board; our chain-side work is in `arc_chain/`) — a moment-propagation
  estimator for **random**-weight (He-Gaussian, bias-free ReLU) depth-32/width-256 MLPs.
  The challenge nets are never trained on anything; the estimator only has to predict
  their output statistics. The write-up's own §8 ("toward non-random networks") flags
  the natural extension: random-weight moment propagation gives an *analytic null
  model* — what a net at this architecture looks like with zero learned structure — and
  asks what changes once the weights are no longer random. It names "a population of
  trained networks with shared statistics" as the main obstruction to answering that,
  and calls it out as future work.
- **Activation Manifold Cartography** (a sibling project; its census tooling is vendored into `census/`) — label-free
  structure-hunting in *activations* of existing trained models (eigenspectrum census,
  Marchenko-Pastur noise floor, feature tracking). AMC's tooling has never been pointed
  at weights directly, or at a population where the *only* difference between members is
  training — everything else (architecture, init distribution) held fixed.

MZC is the missing middle: build the population ARC's write-up says is needed, using
AMC's census tooling (on both weights and activations) to ask where training deviates
from the random-init baseline ARC already knows how to compute analytically.

The proposed follow-up uses ARC's archived analytic machinery to study trained networks. It does
not reopen ARC Phase 2 or imply a new challenge entry. The longer-term question is whether
pre-inference structure predicts where concepts form; MZC is being explored actively (see the banner above).

## Original plan (August 2026; partly superseded)

1. **`train/`** — train many depth-32/width-256, He-Gaussian-init, bias-free-ReLU MLPs
   (ARC's exact Phase-1 architecture) as classifiers. No skip connections, no
   normalization layers — matching ARC's spec means accepting the vanishing/exploding
   risk that comes with it. If plain classifiers don't converge at this depth, the
   fallback is scaling task/width up until they do, not changing the architecture (the
   corpus needs to stay analytically comparable to ARC's null model, or the comparison
   is meaningless).
2. **`corpus/`** — trained weights plus full training provenance per net: task, dataset,
   hyperparameters, seed, convergence outcome (converged / stalled / diverged), final
   accuracy. Keeping "what it was trained on" alongside the weights is the point — a
   corpus of weights with no record of what produced them can't support the
   deviation-from-null analysis this program exists for.
3. **`null_baseline/`** — ARC's analytic random-init moment-propagation baseline,
   adapted as the reference skeleton to diff the trained corpus against.
4. **`census/`** — AMC's manifold-census tooling (eigenspectrum, participation ratio,
   Marchenko-Pastur threshold, feature tracking), run on weight matrices directly
   (no forward pass) and on activations (post-inference), for every corpus member.
5. Compare: does weight-space structure predict activation-space structure? Does
   deviation from the null baseline correlate with anything task-relevant? Does it
   resemble the CAZ relational-merge/diverge patterns AMC found in real LLMs?

**Later iteration (not in scope yet):** pull small pretrained models directly off
Hugging Face and run the same census against them, once the self-trained,
architecture-matched corpus has established what a clean signal looks like. HF models
won't match ARC's null architecture, so they're a second, looser test of generality —
not a substitute for the matched corpus above.

## Vendored code

MZC is internally reliant: the census tooling (AMC's `manifold_detector.py` /
`feature_tracker.py`) and the analytic null machinery (ARC's `analytic_vacuum.py`,
stabilized moment chain) are vendored into `census/` and `null_baseline/` and
updated **here**. See `PROVENANCE.md` for sources, commits, and the list of
pending adaptations.

## Status

**Active exploration (see the banner at the top).** The corpus and September draft snapshot below are historical: they describe what was true in
September and do not summarise the later `arc_chain/` results (live-quarter structure, HTSR/SETOL alpha, the Procrustes scramble control). Read `FINDINGS.md` "Later results" first for what has changed.

Corpus: **1,569 trained nets, 69 families** (Phase-1 architecture: width
256, depth 32) — widths 64–512, depths 8–64, GMM C ∈ {2..72} with separation
and weight-decay sweeps, whitened MNIST and Fashion-MNIST, budgets
20k–200k steps, lr arms, two readout modes, 16–32 seeds per config. **Plus
88 trained nets, 11 configs at ARC's actual Phase-2 architecture** (width
1024, depth 16; GMM C-sweep only, wd=0.3, 8 seeds/config) — a preliminary
generality check, not yet at Phase-1's breadth (see `paper/DRAFT.md` §5.4).
Weights + provenance: HF dataset
`james-ra-henry/MZC-Corpus` (public as of 2026-08-18; Phase-2 nets under the
`p2_w1024_d16_*` run-id prefix); local
corpus is a prune-and-refetch cache (`train/corpus_io.py`). Paper draft:
`paper/DRAFT.md` (v0.14 — one-thesis scope structure, seven figures from
committed data via `paper/make_figures.py`, all references verified, three
external review passes absorbed). Public spin-offs: the analytic-vs-sampling crossover
map and the trained-network state-keyed refit
(`trained_refit/`), both in the ARC replication repo. Key results — consolidated
digest with instruments and data pointers in **[FINDINGS.md](FINDINGS.md)**
(running record: Hopper task t4b9971d):

- **L0 rank law, 20-seed exact**: input-layer significant dims = C−1 through
  C=32, at every separation (1.5–6.0), on GMM and MNIST alike. **Scale
  caveat**: meaningful weight decay (≥0.3) shrinks weights below the
  fixed-σ² MP floor and the counter reads 0 while the structure demonstrably
  remains — the census needs a scale-normalized variant for decayed nets.
- **Expressivity wall, measured**: convergence fraction 1.00 through C=25 →
  0.95 (C=32) → 0.30 (C=40) → 0.00 (C=50); seed variance grows 10× at the
  crossing. Mid-net activation code saturates at ~14 effective dims (~21 sig
  dims) for every C ≥ 25 regardless of convergence.
- **Rank-collapse arrest**: trained nets crash to task rank at L0 and hold
  flat to L31; random nets decay smoothly to the fixed point.
- **Weights carry the "where"**: noise-input activations on trained weights
  show the full structure signature; task input sharpens, not creates.
- **Directional consistency**: same-task nets learn the same L0 subspace
  (init controls at isotropic chance); detects partial learning rank misses.
- **Sharing is coordinate-bound** (answering P4's cross-pollination question):
  same-task twins overlap at exact k/d chance in raw activation eigenspace at
  every depth — subspace sharing exists only where nets share coordinates
  (input space / L0). See `notes/2026-08-13_mzc-eigenspace-overlap-reply.md`.
- **Refit chain**: 128 state-keyed parameters repair mean-field's mid-net
  failure on trained weights ~7–12× on validation (which also gates polish —
  see FINDINGS F4); edge indicator dims fix L0/L1; partial-learner transfer
  remains the honest open failure.

## Data

All heavy data lives on the HF dataset `james-ra-henry/MZC-Corpus` (public
as of 2026-08-18) — this git repo holds code, docs, and the small
summary JSONs only:

- `corpus/<family>/` — trained weights + full per-net provenance
  (`train/corpus_io.py` re-downloads pruned nets on demand).
- `analysis/census/`, `analysis/null_baseline/` — the per-net analysis JSONs
  (weight/activation censuses, state trajectories; moved out of git
  2026-08-18, history purged). Restore into the working tree with:

  ```bash
  hf download james-ra-henry/MZC-Corpus --repo-type dataset \
      --include "analysis/*" --local-dir .
  rsync -a analysis/ ./ && rm -rf analysis/
  ```

## Testing

`tests/` covers the pure-numpy/torch instrumentation (census, null baseline,
task construction, architecture) with synthetic data and no GPU required —
see `tests/README.md`. `pip install -r tests/requirements.txt && pytest`.

## License

MIT — see `LICENSE`. Vendored code (`PROVENANCE.md`) is compatibly licensed
(all source repos are authored by jamesrahenry; `arc-whitebox-replication` is
additionally MIT).
