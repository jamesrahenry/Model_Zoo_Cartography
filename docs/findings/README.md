# What we think we know: one page per claim

*Written: 2026-12-17 16:44 UTC.* MZC is active exploratory research; these pages say what each README claim rests on, how it was measured, and what could make it wrong. They are summaries of existing dated notes, which stay the source of truth.

**Evidence tiers.** *Digest:* from the September `FINDINGS.md`, externally audited at the time and not re-derived since. *Preregistered:* predictions committed before the run (`arc_chain/prereg/`, `grid/PREREG*.md`), failures reported. *Exploratory:* run once, no preregistered thresholds.
Scope for every page: bias-free ReLU MLPs, mostly Gaussian-mixture tasks, Adam/AdamW, one or two architectures per claim. Nothing here is claimed for transformers or other recipes.

| Page | Claim in one line | Tier |
|---|---|---|
| [01 Input layer carries task rank](01-input-layer-rank-law.md) | input-layer significant dimensions = C - 1 | digest (audited) |
| [02 Expressivity wall](02-expressivity-wall.md) | convergence collapses at a class count that grows only ~log with width | digest, one prediction falsified |
| [03 Relay and bulk shrinkage](03-relay-and-bulk-shrinkage.md) | training leaves a cross-layer relay and shrinks the random bulk by a closed form | preregistered (grids 1-4, I1-I4) |
| [04 Live quarter](04-live-quarter.md) | most of a deep net's layer is already off at init; training deepens it; the live set is input-independent | preregistered (LQ1) |
| [05 HTSR / SETOL alpha](05-htsr-setol-alpha.md) | the spectral-tail exponent tracks update size and relay; SETOL's ERG is scale-dependent | preregistered (AL1, AL2) |
| [06 Procrustes overlap](06-procrustes-overlap.md) | twin overlap is mostly floor plus class-level geometry | exploratory + preregistered (SN1) |

## External references

Per-page reference lists: HTSR/SETOL ([05](05-htsr-setol-alpha.md)), Procrustes/CKA/PRH ([06](06-procrustes-overlap.md)), neural collapse and Marchenko–Pastur ([01](01-input-layer-rank-law.md)). References are cited as context for the methods used; they do not endorse or replicate our results. The SETOL archive copy is in the Rosetta_Program references folder.
