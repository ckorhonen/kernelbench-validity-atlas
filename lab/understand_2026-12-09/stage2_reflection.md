# Stage 2 — Assumption-challenging reflection: conclusions (Deep Reflection session 1, 2026-12-09T20:27Z)

## What is left that is NOT published
The accepted v3 owns: verdict movement under a reference swap, engine distribution and transitions, the
baseline arm's 56/21/4 pass vector, the input-draw rate, the tolerance frontier as descriptive. My follow-up v5
re-derived those with a dispatch key — a sharper restatement, which is why it was rejected. Three things had no
artifact behind them: (1) how far a PASSING candidate actually sits from truth; (2) a per-task floor predictor;
(3) a consumer-side consequence. Only (1) was a measurement.

## Is the floor claim a theorem, measurement, or truism
As |C-X| <= t + |R-X| it is a triangle inequality — a truism, and publishing it as a theorem invites a yawn. The
non-trivial part is the reverse direction: nothing forces a passing candidate to be near truth, so the
DISTRIBUTION of |C-X| conditional on passing is an empirical question. What falsifies a binding floor: passing
candidates sit within 1-2x of truth regardless of the reference's error.

## Essential vs accidental
Essential: evaluator-exact pass label, paired intervention, fp64 anchor as truth proxy. Accidental: rho_max as
headline (elementwise and aggregate forms disagree, 55/6/0/0 vs 50/1/0/0); the 56-shape conv set as a
convenience sample; the 12-arm Triton pool (aliases to 3-5 behavioural arms); the instance-addressable column
(s214's "seven observations" were three ordered lists).

## Innovation vs tweak
The feature vector as framed is a DIAGNOSTIC, not a construction: it predicts a value already measured. It
becomes a construction only if computed without running the ladder and it predicts a fresh task within a
pre-declared band (the 2609.35587 template on the accuracy axis).

## Natural-at-birth
Emit three numbers per task instead of one boolean: candidate-vs-reference, reference-vs-anchor, candidate-vs-
anchor. The benchmark hides two of the three terms; the fix costs one fp64 anchor run per task, which I already
do at 200/200 coverage. The verdict is a scalar where the physics is a vector — a design choice, not a cost
constraint.

## Session conclusion carried into the plan
Do not resubmit v5. Measure the pass-conditional floor as a new object, with the population fixed first and the
pass slice labelled inside it, and pre-declare the negative branch.
