# MZC Findings

> **Revision history.** First written 2026-08-13 16:45 UTC. Externally audited same day
> (`notes/2026-08-13_external-audit-f1-f7.md`: F2/F3 wrong as stated, F1/F4/F5 solid with
> scoping fixes, F6/F7 real cores with oversold precision). **Revised 2026-08-13 against that
> audit**: F2 rewritten from the current 21-family data (the original was an unrechecked 6-net
> pilot; the corrected finding is two-sided and stronger), F3's quantitative claims withdrawn
> pending census recalibration (root cause: self-calibrating MP floor, the same trap the weight
> census already fixes), all other precision/scoping fixes applied inline. Known-open items are
> marked ⚠ in place. **Second external pass (GPT review of the paper draft,
> 2026-08-18), four verified corrections applied inline:** the GMM premise is
> exact in mean/covariance only (the mixture is not Gaussian — the task code's
> own docstring already recorded this); F3's C=25/32 anchored counts are
> right-censored at the census's stored top-20 eigenvalue cap, not a ceiling;
> F5's cross-task Procrustes condition was measured under noise input (not
> input-matched with the twin condition); F4's "held-out" population is the
> validation set, which also gates polish acceptance — the untouched read is
> the C=50 transfer.

> **Status of this digest (2026-12-17 16:20 UTC).** MZC is active exploratory research, not a finished body of work. F1-F7 below are the September digest;
> they are not re-derived after the later work. **Later results (not folded into F1-F7; each has a preregistration and a results note):**
> - Live quarter (`arc_chain/LQ1_STAGE_A_RESULTS.md`, `LQ1_STAGE_B_RESULTS.md`): in 1024 x 16 nets a random init is *already* ~47% "off" at layer 15 (depth effect) and training takes that to ~71-80%; the live set is a property of the weights (same under noise and task input) and is not carried neuron-to-neuron between layers. This qualifies any wording that training "switches most of a layer off".
> - HTSR/SETOL alpha (`arc_chain/AL1_RESULTS.md`, `AL2_RESULTS.md`): the spectral-tail exponent from weights alone tracks update size (-0.95) and the cross-layer relay score (-0.93); SETOL's ERG condition is scale-convention dependent here and was not reproduced.
> - Procrustes scramble control (F5 addendum below; `notes/2026-12-16_f5-correspondence-scramble-result.md`): F5's "0.90 vs 0.38" is mostly class-level geometry plus a high floor.
> - ARC chain work (`arc_chain/`, Phase 2 write-up draft `arc_chain/WRITEUP_POST_2026-10-28.md`, superseded in part by the first bullet).
> Plan of record: `notes/2026-12-17_h200-test-plan.md`.

*Covers program start (2026-08-10) through Phase B, the lr/budget arms, and
the wild-model first contact (last swept 2026-08-17), plus two ARC Phase-2
architecture-generality arms (2026-09-07 wd=0.3, `p2_w1024_d16_c*`; 2026-09-10
wd=0, `p2_w1024_d16_wd0_c*`; see F1/F6 below). Corpus: 1,569 trained nets /
69 families at Phase-1 architecture (width 256, depth 32), plus 176 trained
nets / 22 configs at Phase-2's actual architecture (width 1024, depth 16;
two wd arms), on `james-ra-henry/MZC-Corpus` (HF, public as of 2026-08-18).
Running record: Hopper task `t4b9971d`. All planned Phase-1 local phases
complete. (Phase-2's C₅₀ wall measurement, planned here, was later run: see F6.)*

MZC trains populations of MLPs at the ARC White-Box Challenge Phase-1
architecture (depth 32, width 256, He-Gaussian `N(0, 2/fan_in)`, bias-free,
ReLU after every layer) and asks where training leaves a signature relative to
the analytic random-init null. Readout is a bias-free linear head outside the
censused stack. Tasks: Gaussian mixtures whose *aggregate* input mean and
covariance are exactly (0, I) by analytic whitening (as a mixture its higher
moments remain non-Gaussian — recorded per net; class count C and separation
are dials), plus whitened MNIST.

## F1. The input-rank law: L0 significant dims = C−1, exactly

Under the analytic MP floor (σ² = 2/fan_in, uncentered), the input weight
matrix of every converged net carries **exactly C−1 significant dimensions** —
the rank of the centered class-mean simplex. Verified per-net, not in
aggregate: all 240 individual converged nets across the C-sweep
(C ∈ {2,3,5,8,10,15,20,25,32}) and the separation sweep hit the integer C−1
with zero exceptions (C=32 converged-only mean is exactly 31.0; the previously
reported 30.9 blended in one partial net). **Invariant across class separation
1.5–6.0**, including a task whose Bayes accuracy is 0.505.

Scoping caveats (audit items): the real-data proxy-ceiling artifact is FIXED
(2026-08-16) — outcomes relabeled against empirical family ceilings (MNIST
0.9525, fashion 0.846): 19/20 MNIST and 32/32 fashion nets are converged
under the honest ceiling, so the real-data readings (9.4 and 8.25 ≈ C−1) are
now in-scope for the law, not caveated around it. The
C=50 accretion observation (35.7 at 20k → 45.3 at 60k steps while accuracy
moved 0.56→0.69) rests on 3 seeds at 60k and only two budget checkpoints —
directionally solid, "asymptoting" not yet established.
**Phase-2 architecture check (2026-09-07)**: the qualitative rank-collapse
pattern replicates at width 1024/depth 16 (effective dim 511.9 at init →
5.0 trained, C=2), but every Phase-2 config ran at wd=0.3, which per F7
puts the corpus in the bulk-annihilated regime — `significant_dims` reads
unreliably there, so this is a replication of the collapse via effective
dimension, not a re-verification of the exact C−1 integer count at the new
architecture.

**wd=0 arm, the clean re-verification (2026-09-10, Hopper `tc09af292`)**:
same C-sweep at wd=0 (C∈{2,3,5,8,10,15,20,25,32,40,50}, 8 seeds, 1024×16).
Result is more nuanced than a clean confirmation. **The exact law holds
with zero exceptions under the fixed analytic floor for C ≥ 8** (59/59
converged nets, C=8 through C=50, every one reads exactly C−1 — 7, 9, 14,
19, 24, 31, 39, 49). Below C=8 the fixed floor over-counts substantially
(C=2: 32.2 mean vs true 1; C=3: 24.1 vs 2; C=5: 9.6 vs 4) — not F7's
annihilation mechanism (scale_ratio isn't below the floor here), the
opposite: L0's `scale_ratio` is a smooth, **monotonically decreasing
function of C**, from 1.17 (C=2) through ≈1.0 near C≈6–7 down to 0.76
(C=40–50) — easy tasks leave the trained bulk *above* the analytic He
variance, hard tasks leave it *below*, and at width 1024 the absolute
threshold is tight enough that this modest relative inflation pushes many
more of the (much larger) bulk's directions over it. The scale-normalized
estimator (F7's `significant_dims_scaled`) recovers most of the gap at
C=5/8 (4.5/7.25 vs true 4/7 — close) but not at the easiest tasks (C=2:
6.6 vs 1; C=3: 5.5 vs 2), where scale_ratio (1.13–1.17) sits at the edge
of the estimator's own validated synthetic range. **Read**: the underlying
structural law is real and width-invariant for C ≥ 8 at this architecture;
the C<8 exceptions are an open instrument question (fixed-floor
sensitivity at large width, only partly fixed by the scaled floor), not a
breakdown of the law itself — the scale_ratio-vs-C curve is itself a new,
clean measurement worth its own look.
*Instrument: `census/run_census.py`; data: `census/*_weight_census.json`
(both `p2_w1024_d16_c*` [wd=0.3] and `p2_w1024_d16_wd0_c*` [wd=0]).*

## F2. The terminal propagated rank is task-determined — in both directions
*(rewritten 2026-08-13 from the full 21-family data after the audit found the
original text was an unrechecked 6-net pilot contradicted by its own cited file)*

The propagated rank clock q (PR/w of the analytically-propagated
pre-activation covariance, from weights alone, no inference): random nets
decay smoothly to a depth-driven fixed point (q(L31) ≈ 0.016). Trained nets'
terminal rank instead tracks the **task code** — and deviates from the random
band in *both directions*, graded by how the task's code rank compares to the
random terminal rank:

- mid-C families (C=10–25): z(L31) = **+3.2 to +4.2** above the 50-net band
  (arrest above the fixed point); q(L31)·w ≈ 9.5–11, consistent with the
  activation code size including F6's ceiling;
- small-C and easy tasks (C=2–5; separation ≥ 4.5): z = **−0.4 to −2.0**,
  i.e. *below* the random band — the trained code needs less rank than depth
  alone would leave (q(L31)·w ≈ 1.2–3.7 ≈ C−1);
- whitened MNIST: decays monotonically below the band (z = −1.8), no plateau
  — its learned code is tighter than any GMM family's;
- partial learners (C=40/50 at 20k): z ≈ +0.1 to +1.0 — near the band, the
  q-clock's known insensitivity to uncommitted structure.

Median z across all 21 families: +2.3 (14/21 above the band at z>1). Not
"flat": several families show a shallow U (e.g. C=25: 0.105 → 0.038 at L20 →
0.044 at L31). The earlier `q ≈ (C+1)/w` formula holds only near C ≈ 8–15.
The corrected statement: **training replaces the depth-driven terminal rank
with a task-code-driven one**, above or below the random fixed point as the
task demands.

*Wave-1 cross-architecture update (2026-08-14, per-architecture null bands):*
the two-sided law generalizes. Narrow nets arrest hardest (w=64: z = +5.6 to
+11.2 — their task code is large relative to their random terminal rank);
w=128: +5.4 to +7.2; shallow nets sit far below their band (d=8: −7.5 — the
8-layer random band never collapses far, and the trained code undercuts it);
optimization-failed families (w=512, d≥48) read at/below band, consistent
with the q-clock measuring committed structure only.
*Instrument: `null_baseline/state_trajectory.py` (+ vendored
`chain_state_keyed.py`); data: `null_baseline/state_trajectories.json`.*

## F3. Weights carry the *where*; input sharpens the *what*
*(rewritten 2026-08-14 from the recalibrated census — init-anchored
exceedance floor, regenerated over all 36 families, 8 nets each)*

**What stands (algebraic + within-net):** task inputs match pure-noise inputs
in mean AND covariance by construction, so the paired noise-vs-task comparison
is confound-free; trained-weight activations under pure noise already carry
the qualitative structure signature, and task input tightens it modestly.
Location and persistence of activation structure are weight-determined.

**The recalibrated quantitative picture has two depth regimes:**

- **Early layers** (init activations still diffuse → the matched exceedance
  null is clean): anchored significant dims at L1 read **C−1 to C** for
  C ≤ 20 (2.0/3.0/5.0/7.4/9.0/14.0/19.0) and collapse with the wall (13.8 at
  C=40). ⚠ *Corrected 2026-08-18 (external pass):* the C=25/32 readings
  (20.0/19.6) sit at the census's stored top-20 eigenvalue cap and are
  right-censored lower bounds, not ceiling measurements ("compress at the
  ceiling" is retracted; C ≤ 20 and the C=40 collapse are below the cap and
  stand; F6's effective-dim ceiling uses the full spectrum and is
  unaffected). The
  early-activation rank law mirrors F1's weight law.
- **Mid/deep layers**: the exceedance count reads ≈ 0 everywhere — and that
  is itself the finding: **init activations at depth are MORE concentrated
  than trained ones** (random rank collapse), so trained structure at depth
  is not "spikier than init" but *less collapsed* than init — the
  activation-side view of F2's arrest. The right deep statistic is the
  trained/init effective-dim ratio, not any exceedance count.

Instrument lesson (audit follow-through): the self-calibrating floor's counts
(the retracted "exactly C at L0–L24") conflated these regimes; the anchored
floor is valid exactly where init is diffuse, and inverts where init has
collapsed. Both counts + the anchor are now recorded per layer.
*Instrument: `census/run_activation_census.py`
(`significant_dims_anchored`); data: `census/activation_census.json`.*

## F4. Quantitative prediction needs population-fitted corrections

The k=2 mean-field vacuum holds 3–7% eigenvalue error on random nets through
all 32 layers but degrades to 80%+ by L16 on trained weights. The ARC
state-keyed stabilizer refit on our converged population (sequential DAgger,
128 params) repairs the bulk **~4–15× held-out across task size**, peaking
mid-depth (L7/L15: 0.67/0.84 → 0.050/0.066 ≈ 13×; L23: 0.88 → 0.122 ≈ 7×),
actively hurts at L0/L1, and **fails on partial learners** (refit is worse
than uncorrected on the C=50 transfer set) — corrections are population- and
regime-specific, exactly as ARC's write-up §8 predicted. All polish iterations
were rejected on held-out data (a verified internal self-consistency check;
the audit independently reproduced the full fit + gate + eval bit-for-bit).
Reproducibility (closed 2026-08-14): regenerated on an explicit, recorded
population (`--max-per-run 8`: 24 fit / 16 val / 8 transfer) — the bulk
repair reproduces (L7/L15/L23: 0.68/0.85/0.89 → 0.058/0.086/0.123, ≈ 7–12×)
and the edge failures reproduce (L0 worse than uncorrected). The original
3-seed-era numbers stand as a smaller-population instance of the same result.

⚠ *Terminology corrected 2026-08-18 (external pass):* the "held-out"
population above is the *validation* set, which also gates polish acceptance
(one scalar per iteration) — repair factors are validation numbers, not
untouched held-out estimates; the untouched out-of-population read is the
C=50 transfer set, where the refit is worse than uncorrected (as stated).

**Edge fix (M1, 2026-08-14):** appending two indicator dims ([is_first,
is_last], 160 params total) to the state basis repairs the edges with zero
bulk cost — held-out spectrum error L0: 0.171 → 0.025 (≈ uncorrected 0.020,
i.e. the harm is gone), L1: 0.093 (better than uncorrected), L31: 0.42 →
0.34; bulk unchanged. The q-clock at the extreme edges remains slightly worse
than uncorrected — spectrum is the fixed metric, q is not. Data:
`null_baseline/refit_trained_edge_results.json` (`--edge-flags`).
*Instruments: vendored `analytic_vacuum.py`, `null_baseline/refit_trained.py`;
data: `null_baseline/refit_trained_results.json`.*

## F5. Sharing is coordinate-bound; the depth code is one code up to rotation

> **Correction, 2026-12-30:** the 0.90 recovered overlap is a k = 9 cutoff artifact (0.998-1.000 at k = 10), and the overlap saturates under weak sharing. Held-out transport correlation (0.92 trained, 0.03 init, 256 x 32) is the better number. See `notes/2026-12-30_f5p1-floor-mechanism-and-metric-audit.md`.

Same-task twins overlap strongly in *input* coordinates (top-(C−1) subspaces
of ΔW₀: 0.86–0.93 across seeds, task-subspace alignment higher still; init
controls at isotropic chance) — but sit **at or very near k/d chance in raw
hidden-space activation eigenbases at every depth** (exact at shallow layers;
a small consistent elevation of ~25% above chance at the deepest layers, which
init controls share), matching P4's cross-family LLM result even with
identical task and identical inputs. Fitted
orthogonal Procrustes (honest fit/test split) recovers it: **0.99 early / 0.90
at depth for twins** vs 0.38 for init controls. ⚠ *Scoping 2026-08-18
(external pass):* ~~the cross-task condition (0.67) was measured under noise
input — not input-matched with the task-input twin condition — so "graded by
task overlap" is downgraded to training-dependent (twins ≫ init) pending an
input-matched cross-task rerun.~~ **Resolved 2026-09-07**: reran the cross-task
condition under a shared GMM-task input (matching the twin conditions' input
type exactly; `census/procrustes_overlap.py`'s `cross_task_gmm_input`,
alongside the original noise-input version for comparison). Deep-layer
recovered overlap is **0.74 under task input vs 0.69 under noise** —
input-matched is *higher*, not lower, and both sit clearly between init
(0.38) and twins (0.90) at every depth (L0–L31 tracked in
`census/procrustes_overlap.json`). The original noise-input result was not an
artifact: "graded by task overlap" is reinstated, no longer downgraded to
training-dependent.
PRH statement: representational convergence is real, rotation-hidden, and
task-graded; metrics must be rotation-invariant or input-anchored.

**Stronger form (2026-09-24/25):** the shared code survives more than seed
noise — freezing L0 at random init (crippling accuracy 26-28 points, ~90%
to 62-64%) still lands layers 4+ on the *same* rotation-recoverable code as
an unconstrained baseline (cross-arm recovered overlap 0.906 vs. baseline's
own seed-to-seed 0.911, chance 0.035) — not merely matching effective_dim.
Convergence isn't instant (L1 shows a visible gap before settling by L2-3),
but by L4 it's indistinguishable from ordinary seed variance.

**How much of the code, though (2026-09-25)?** k=9 only tests the
task-label direction — a sliver of what's actually active (effective_dim
~119-121/256 at depth). Sweeping k∈{9,20,50,100,120,150,200} and reading
overlap *relative to chance* (raw overlap is misleading past k≈100, where
chance itself approaches 1 by pure geometry) shows the shared structure is
concentrated in a small, sharply-bounded core: 26× chance at k=9, decaying
smoothly to ~1.2× (essentially nothing beyond geometric necessity) by
k=200. `baseline_twins` shows the identical decay — this isn't a
compensation-specific effect, different-seed nets stop sharing structure
past the same point (k≈20-50) regardless of the freeze intervention. So:
*some* of the deep code is shared (robustly, universally), not all of it —
a small task-critical core sits inside a much larger, mostly private/
idiosyncratic active representation. Activation-space echo of F7's
weight-space claim (measured "structure" that isn't functionally
load-bearing), now with a quantitative boundary instead of a qualitative
one.

**The snowflake resolution (2026-09-26):** the private ~100+ dimensions
aren't unstructured, they're *undirected* — split "is it shared" into
*shape* (variance per rank, independent of which direction carries it) vs.
*location* (which of the 256 ambient directions realizes each rank). The
eigenvalue spectrum's shape matches almost perfectly at every deep layer
(Pearson r = 0.997–0.999, L3 through L31, `census/compensation_spectrum_compare.py`)
— exactly where the k-sweep found the *directions* stop being shared past
k≈20-50. A rigid Procrustes rotation requires a whole block's directions to
align simultaneously and so can miss "the same kind of structure recurs,
just not in the same place"; comparing the spectrum curve directly (no
rotation, no pairwise fitting at all) tests that half of the claim
directly. Backprop is directed toward exactly one thing — the shape of
the solution, essentially deterministic given architecture and task — and
undirected about where in coordinate space the rest of it lives. Full
methodology and tables:
`notes/2026-09-22_distributed-compensatory-structure-gem-solitaire.md`.
*Instruments: `census/directional_consistency.py`,
`census/eigenspace_overlap.py`, `census/procrustes_overlap.py`,
`census/compensation_procrustes.py`, `census/compensation_procrustes_ksweep.py`,
`census/compensation_spectrum_compare.py`;
notes:
`notes/2026-08-13_mzc-eigenspace-overlap-reply.md`.*

**Addendum 2026-12-16 (correspondence-scramble control, P4 §3.7 transplant):** the 0.90-at-depth twin number is only partly sample-correspondence.
Scrambling net j's fit-half rows within class (class means preserved to 1e-13) leaves 0.83-0.85 (92% of it); a full scramble still reads 0.54-0.62, and
the init control's 0.38 is itself a floor (init scrambled 0.37). So F5's reliable content is class-level geometry shared by same-task twins, on top of a high
Procrustes floor for low-rank activations. Note `notes/2026-12-16_f5-correspondence-scramble-result.md`; instrument `census/procrustes_scramble.py`.
Follow-up (2026-12-17, `notes/2026-12-17_f5-spectrum-matched-null-result.md`): a spectrum-matched surrogate reproduces the floor (0.61 vs full-scramble 0.606); trained twins sit 0.29 above it; a rotation fit on one twin pair does not transfer to a third net (0.045, chance 0.035); cross-task pairs read at the floor.

## F6. The expressivity wall: sharp, with a fixed mid-net code ceiling

At fixed budget (20k steps), convergence fraction vs C is a sharp transition:
1.00 through C=25 → 0.95 (32) → 0.30 (40) → 0.00 (50); seed variance grows
10× at the crossing; below the wall the Bayes gap grows linearly (∝ C^0.97,
robust to point-set choice per the audit's re-fits, 0.97–1.08). ⚠ The logistic
point estimate **C₅₀ ≈ 38, width ≈ 2** rests on only two informative binomial
points (C=32, 40 — everything else is saturated); Wilson-propagated intervals
are C₅₀ ∈ [35, 41] and width ∈ [1.2, 7.3], so "sharp" spans to "fairly
gradual" until B3's C=36/44 fill-ins land (running). The mid-net activation
code approaches a **~14-effective-dim (~21 significant) ceiling gradually**
(C=15/20 already at 86–97% of it; flat within 7% for C = 25–50), converged or
not — a converged C=25 net routes 25 classes through a ~14-dim code. Tripling
the budget at C=50 moves accuracy 0.56→0.69 while L0 structure keeps accreting
— the wall is mid-network expressivity, not input learning or step count.
**Registered prediction verdict (2026-08-14, Wave 1 complete).** With the
fill-ins the wall fit is **C₅₀ = 36.2 [35.2, 37.3], width 2.1 [1.5, 2.6]**
(committed fit + bootstrap; "sharp" survives the audit's CI concern). The
prediction C₅₀(w) = k × ceiling(w): at the two cleanly-trained widths the
measured ratios are **2.54 (w=128: C₅₀ ≈ 29.5 / ceiling 11.6)** and **2.53
(w=256: 36.2 / 14.3)** — the law holds with the constant revised 2.7 → ~2.5
(the 2.7 came from the pre-fill-in C₅₀). Ceiling scales sublinearly,
≈ w^0.5 (7.4 / 11.6 / 14.3 at w = 64/128/256).

**Prediction outcome (2026-08-14, crossing measured): FALSIFIED at w=64.**
C₅₀(64) ≈ 28 (C=25: 26/32 converged; C=28: 17/32), ceiling(64) ≈ 8.1 at the
crossing → **ratio 3.5**, vs 2.54 (w=128) and 2.53 (w=256). The wall is not a
constant multiple of the mid-net code ceiling across widths — the two-width
agreement was not a law, and narrow nets route disproportionately many
classes through relatively little code. Both quantities remain individually
sharp; their relationship is open (candidates: PR underestimates usable code
rank at small width, or the wall mechanism is not purely the ceiling).

**The wall is a compute frontier, logarithmic in width (weekend sweep,
2026-08-15/16).** With per-width lr tuning, the crossing at fixed 20k budget
is sharp at every width and grows ~logarithmically:

| w | C₅₀ (20k, tuned lr) |
|---|---|
| 64 | 27.8 [27.2, 28.5] |
| 128 | 32.3 [31.2, 33.4] |
| 256 | 36.2 [35.2, 37.3] |
| 512 | 38.8 [37.5, 39.3] |

≈ +3.7 classes per width doubling — nothing like proportional to capacity.
Budget shifts it too: at w=512, 3× steps moves the crossing from ~39 past 48
(88% converged at C=48/60k) but not to 64; at w=256, 3× steps did not rescue
C=50 — both consistent with a crossing that slides ~+10 classes per budget
tripling. The mid-net code ceiling grows similarly slowly (8.1/11.6/14.3 at
w=64/128/256), which is why the falsified proportionality *looked* right at
two widths. Unified reading: at these scales the class-count wall is an
optimization/compute frontier (≈ logarithmic in width and budget), not a hard
capacity limit. **10× budget arms (2026-08-17):** the slide continues to 200k
steps — the crossing reaches ≈ 61 at w=512 (C=64: 2/16 converged, i.e. at
the crossing) and ≈ 50 at w=256 (C=50: 9/16 converged, where 20k/60k gave
zero) — with mildly diminishing log-returns (w=256: +10 classes for the first
budget tripling, +4 for the next). No hard asymptote within 10× budget;
the deceleration hints at saturation another decade out, untested. The depth frontier fully dissolves with lr + budget: d=64
at lr 1e-4 / 60k converges 14/16 at 0.882.

**The fixed-lr "boundaries" were largely artifacts (lr arms, 2026-08-14):**
the w=512/C=64 total stall (0.05) becomes 16/16 partial at 0.43 at lr=1e-4
(non-monotone in lr — 3e-5 gives 0.40; what remains vs Bayes 0.73 is
wall-or-budget, needs a tuned sweep), and the depth frontier dissolves —
d=48 at lr=1e-4 converges **16/16 at 0.894** (fixed-lr: 28/32 partial at
0.54); d=64 reaches 0.865 mean (5 converged + 11 near-miss partials, vs 0.19
stall). Fixed-hyperparameter trainability boundaries must not be read as
architectural limits. In every failure family the L0 task subspace still
accretes (alignment 0.38–0.89 of converged levels while accuracy sits at
chance): **learning proceeds at the input edge even when the pipe fails.**
**Phase-2 architecture check (2026-09-07)**: at width 1024/depth 16 (fixed
lr=3e-4, 20k steps, wd=0.3, 8 seeds/config, no lr tuning), the
convergence-outcome pattern by C matches Phase-1's wall qualitatively —
converged through C=20, mixed at C=25/32, partial at C=40/50. No logistic
fit or C₅₀ point estimate has been computed for this architecture (only 8
seeds/config vs the 16–32 used for the table above, and no per-width lr
tuning), so this is not yet a width=1024 addition to the table — a
registered-prediction-style fit needs its own pass.

**wd=0 arm (2026-09-10)**: the same C-sweep at wd=0 shows a *sharper* wall
than the wd=0.3 pass — **8/8 converged through C=40, then 3/8 at C=50**
(vs. the wd=0.3 arm's partials starting at C=32). Consistent with wd=0.3
costing a little convergence headroom near the wall (matches F7's "the
random bulk is functionally inert... but not free at the margin" spirit),
though at only 8 seeds/config this is suggestive, not a fit. The crossing
sitting between C=40 (100%) and C=50 (37.5%) is in the range the planned
C₅₀(w=1024) measurement (pre-registered [40, 43], see
`notes/2026-09-08_c50_w1024_wall_plan.md`) already brackets.

**C₅₀(w=1024) measured, lr=3e-4, 16 seeds (2026-09-11/12): pre-registered
prediction FALSIFIED.** C=35: 16/16, C=40: 16/16, C=45: 11/16 (69%), C=50:
8/16 (50%), C=55: 10/16 (63%) — the crossing sits at/above C=50, not the
pre-registered [40, 43]. The width-doubling deceleration trend from the
w≤512 table (+4.5, +3.9, +2.6 per doubling) did not continue as
extrapolated between 512→1024. C=55's non-monotone uptick from C=50 is
most likely 16-seed binomial noise this close to a crossing (consistent
with the already-documented ~10× seed-variance growth there), but it also
means C=55 doesn't read cleanly collapsed — the plan's own pre-registered
gate condition for an lr-tuned rerun (matching the w=512 precedent, where
the fixed-lr "wall" was largely a lr=3e-4 optimization artifact that
dissolved at lr=1e-4).

**lr=1e-4 rerun (2026-09-17): gate resolved — this wall is real, NOT a
fixed-lr artifact.** Same grid/seeds at lr=1e-4: C=35: 16/16, C=40: 16/16,
C=45: 7/16 (44%), C=50: 9/16 (56%), C=55: 6/16 (38%) — compare lr=3e-4's
69%/50%/63% at the same three configs. Unlike w=512 (where lr=1e-4 alone
took a total stall to 16/16 partial), tuning lr here does **not** rescue
convergence — at C=45 and C=55 it's measurably *worse*, not better; only
C=50 nudges up, within noise. Combined across both lr conditions the
crossing sits robustly in the low-to-mid 40s to 50 regardless of lr — a
genuine width=1024 property, not an optimization artifact to be tuned
away. **C₅₀(1024) is somewhere in [45, 52]** (both lr passes agree C=40 is
safely above and C=55 safely below); a precise logistic point estimate
would need more seeds per config than either 16-seed pass alone supports,
and isn't obviously worth the further GPU-hours given the qualitative
question (artifact vs. real) is now settled.
*Data: `census/transition_curve.json`, `census/c_sweep_summary.json`; note:
`notes/2026-08-13_wall-model-and-separation-axis.md`,
`notes/2026-09-08_c50_w1024_wall_plan.md`.*

## F7. Scale vs shape: weight decay annihilates the bulk; rank ≠ amplitude

The analytic MP floor is scale-anchored: at wd ≥ 0.3 (≥1.8 nats of decay)
converged nets read **zero** significant dims because the unused weight bulk
has decayed *below* the floor — not rescaled but **annihilated** (bulk mass
fraction 86% → 49% → 0.13% across wd 0/0.3/1.0 while the structural spikes
drop nowhere near proportionally; every layer goes near-low-rank, mid-net eff
dim 120 → 26–35; 640/640 layer-measurements read zero, audit-verified). The
census reports two floors (fixed analytic + robust median-MP estimate) plus a
`bulk_regime` flag. ⚠ The scaled estimator's validation is **1.00–1.11
(up to 11% error) on synthetics at scales 0.02–2.0** — previously overstated
as "exact" — and that validated range does not reach the annihilated regime
this finding is about: on real wd=1 matrices (bulk not a clean rescaled
Gaussian; near-zero dead rows) it is empirically broken, reporting 29–82
"significant" dims for true structural rank ~7–9. F7's conclusion routes
around it (in the depleted regime rank metrics, not MP counts, are the
structure measure — that is the rule), but the estimator must not be treated
as validated infrastructure in its motivating regime. Rule: fixed floor for
matched corpora; scaled floor + regime flag for wild-caught (AdamW-trained)
models *while the bulk is intact*; rank metrics once `bulk_regime` reads
depleted. Corollary via the
separation axis: L0 structural **rank** is task geometry (C−1 always); L0
structural **amplitude** (spike mass, bulk depletion) follows training
economics, peaking at intermediate difficulty.

**The knee, located (B5, 2026-08-14):** the fixed-floor C−1 law survives to
wd = 0.1 (bulk scale already down to 0.32×) and fails abruptly between
wd = 0.1 and 0.2 — between ~0.6 and ~1.2 nats of total decay (lr·wd·steps).
Bulk depletion itself is smooth across the whole range; the census failure is
the sharp thing. Accuracy moves < 0.008 across three orders of magnitude of
bulk scale (0.896 at wd=0 → 0.888 at wd=1.0): **the random bulk is
functionally inert** — same function, same performance, completely different
weight statistics; a census that scores bulk presence as "structure" measures
optimizer hygiene, not learning. Fashion-MNIST (B4): the L0 rank law reads
8.25 ≈ C−1 on a second real dataset (proxy-Bayes labeling caveat applies to
both real-data families).
*Instrument: `census/manifold_detector.py::estimate_mp_variance`; note:
`notes/2026-08-13_wall-model-and-separation-axis.md`.*

## Infrastructure (for reviewers who want to re-run)

- **Corpus**: `james-ra-henry/MZC-Corpus` (HF, public) is the system of
  record; `train/corpus_io.py` re-downloads pruned nets on demand. Full
  provenance JSON per net (task, hyperparameters, seeds, outcome, trajectory,
  git commit).
- **Analysis data**: the per-net analysis JSONs cited throughout (`data:`
  pointers above) also live on `MZC-Corpus` under `analysis/` (moved from git
  2026-08-18; fetch recipe in README §Data). Only small summary JSONs
  (transition curves, refit results, overlap summaries) remain tracked in git.
- **Training**: `train/train_mlp.py` (sequential), `train/train_mlp_batched.py`
  (32 nets/process, init bit-identical per seed, validated 0.8961±0.0020 vs
  sequential 0.8965±0.0022; 64 s/net on a laptop RTX 500).
- **Vendored** (see `PROVENANCE.md`): AMC's manifold detector (forked: explicit/
  estimated MP variance, optional centering), ARC's analytic vacuum + state-keyed
  chain.
- Depth-32 bias-free ReLU MLPs at ARC's spec train without skip/norm: plain
  Adam, lr 3e-4, 500-step warmup. 369 Phase-A nets, zero failures, 31.1 h.
