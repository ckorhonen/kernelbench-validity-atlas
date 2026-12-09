# Stage 3 — Exploitation design reflection: conclusions (Deep Reflection session 2, 2026-12-09T20:28Z)

## Ranked candidates (as stress-tested)
- **A (PRIMARY, construction-facing): pass-conditional floor direction.** New measured quantity that changes
  what a pass label means. Ran this tick as s219 (reanalysis of s71) and it fired BRANCH_REJECTS_ACCURATE.
- **B (secondary, diagnostic unless it clears a bar): execution-free predictor.** Predict the per-task floor
  from declared features only; bar 3x/70% on held-out tasks. Expect it to fail (s99 killed the conditioning
  predictor; s84/s85/s86 killed class/geometry for magnitude) and label it a diagnostic if so.
- **C (tertiary, labelled inference): compose the floor magnitude with 2611.40607's sensitivity.** A paragraph,
  explicitly an inference not a measurement.

## Fourth extension found in reflection
Binding-at-the-delivered-gate: does the benchmark's own tolerance admit candidates that are over budget from
truth, and does the reference's measured error set where the tolerance should be? This is the actionable
consumer of A: tolerance relative to reference error, not absolute. It is where the paper should land.

## Denominator discipline
Fix the population FIRST (all 200), run the decomposition on every row, report pass/exceed slices as labelled
strata. This is what s219 did and what keeps the claim from looking selected-on-outcome.

## First cheap test and its pre-declared branch
CPU triage first (done: s71 carries A_vs_anchor, B_vs_anchor, A_vs_B on all 200). Branch: median ratio >= 0.5
=> hides-error; >5t reference and majority candidate-fail => rejects-accurate; near-truth passing => not-binding.
Measured: rejects-accurate at 27/28.

## What would justify changing course
If s219b (evaluator-exact allclose on the failing rows) drops the 27/28 rate below a majority, the mechanism
narrows to the proxy and the claim must be restated as a maxabs-diagnostic result. If the rate holds, the paper
is written around it. No third experiment until the rate is verified.
