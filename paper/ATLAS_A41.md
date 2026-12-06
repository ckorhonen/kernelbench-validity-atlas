# ATLAS_A41 — The verdict-stability column: a pass/fail verdict is a draw, and its flip probability is
# predictable from committed rows before any kernel runs

Committed artifacts: `lab/s169_verdict_stability.py` (prereg = docstring, commit e209359 before any number
computed) → `results/s169_verdict_stability.json`, `results/s169_table.md`; `lab/s169b_flip_probability.py`
(declared post-hoc, no new measurement, two defects recorded) → `results/s169b_flip_probability.json`.
Source: `results/s110_band.jsonl` (368 rows, 23 tasks × 16 declared draws, chunked fp64 anchor, shipped
procedure, gate 1e-4). No GPU leg this tick; no frozen s169 clause reopened.

## The object

The meta-reflection gi9koC_hcMM2rS-X named the discriminating experiment: hold the implementation and the
gate fixed, vary only the declared draw population, and count verdict flips. That experiment is already in
the committed rows, so the column costs no measurement. Across 23 tasks and 16 declared draws of the same
implementation against a chunked fp64 anchor at g=1e-4, **5 of 23 tasks flip**: L2/48 fails 11 of 16 draws
(rho_ew 0.669–2.971), L2/93 fails 7 of 16 (0.608–1.542), L2/100 fails 3 of 16 (0.929–1.103), L2/77 fails 15
of 16 (0.958–1.648), L2/98 fails 1 of 16 (0.652–1.022). The other 18 are unanimous — 11 fail on all 16 draws
(L1/11, L1/81, L2/10, /15, /25, /26, /35, /53, /68, /81, /95) and 7 pass on all 16 (L1/1, L1/3, L1/8, L1/10, L1/13,
L1/17, L2/55). A verdict read off one draw on those five tasks is a coin weighted by the draw, and the
benchmark's own published counts inherit that.

## The screen, and what it gets wrong

A single pre-declared coordinate — the draw-median rho_ew inside the band [0.85, 1.30] the shipped cards
already use for `unmeasured_rate` — classified the population at 4/5 unstable recall, 0 false positives on
the 18 stable tasks, and exact direction on all 18. The one miss is L2/98 at median 0.834, just under the
band floor, which failed 1 of 16 draws. The screen is a classifier, not a probability, and that miss is
exactly where a hard threshold fails by construction.

## The probability column

Treating log rho_ew as normal per task gives a predicted per-draw failure probability p̂ = Φ(μ/σ) from the
draw median and the draw spread — both computable before any verdict is read. Pooled over all 368 draws:
Brier 0.0324 against a base-rate baseline of 0.2438 (Brier skill 0.867), AUC 0.993, and calibration bins that
track the diagonal (mean p̂ 0.074 vs observed 0.0625; 0.390 vs 0.3125; 0.968 vs 0.971). As a flip classifier
using the predicted minority rate it recovers **5/5 unstable with 0 false positives**, including L2/98 at
p̂ = 0.074 — the case the band screen missed.

**Superseded in part (s176, 2026-12-06).** The 0.0324 above belongs to the mean-of-logs/population-sd estimator the
artifact coded; the prose's advertised estimator is the log of the arithmetic draw median with a sample sd, whose
in-sample Brier is 0.032324 with the same AUC (0.993352) and the same flip classification — the 5/5 / 0 FP result is
estimator-invariant. The shipped text quotes 0.0323 from `results/s176_estimator_unification.json`; this note keeps
the original number visible rather than rewriting the record.

What this changes in the deliverable: the refereeability tuple gains a stability field. For each task the
atlas ships the regime, the draw protocol named, the observed flip rate with its Wilson interval, and the
predicted per-draw failure probability with its expected flips in a 16-draw protocol. The operational
statement to a benchmark user changes from "this reference fails its gate" to "this reference fails at rate
0.69 under protocol s110 at g=1e-4, and 16 draws is the protocol at which that rate was measured." The
population statement — 82/191 at 1e-4 — becomes a statement about draws, not about kernels.

## Limits

23 tasks, one draw axis (task_instance_seed), one gate, sm_120, rev 423217d, harness-default reference under
the shipped procedure. σ is estimated from 16 points per task, so p̂ near 0 or 1 is a censored estimate, not a
precise one. The lognormal form is an assumption. The model is a calibration device for verdict stability, not
a claim about kernel quality — it says how often a verdict would move, not which implementation is better.

## Defects recorded

- s169's pooled fail rate by draw class (RATE 1.0, EXTREMUM 1.0, NONE 0.0) is **tautological**: a draw fails
  iff some element exceeds its budget, i.e. iff n_over ≥ 1. The informative object is the per-task mix of draw
  classes (L2/48 6 RATE / 5 EXTREMUM / 5 NONE; L2/93 0/7/9), which s169's table reports.
- s169b D1: the first run coded Φ(−μ/σ) against this script's own frozen formula Φ(μ/σ) — a sign error that
  inverted the model. Corrected; the frozen formula stands.
- s169b D2: the frozen C3 wording "UNSTABLE-class recall from p̂ ≥ 1/16" is wrong for a task that fails every
  draw (p̂ ≈ 1.0, minority 0). The flip class must use min(p̂, 1−p̂). Corrected before reporting.

## Consequence for the program

This is the sixth instance in the program of a categorical/statistical fact beating a continuous law, and the
first where the surviving structure is a *probability*, not a surface. The spine's continuous-collapse form
does not return here; what returns is a two-parameter description per task whose parameters are measurable
pre-run. The regime coordinate from s167/s168 keeps its role, and the shape factor stays a per-family
constant (ATLAS_A40); this section adds the quantity those sections could not state — how likely a verdict is
to move.
