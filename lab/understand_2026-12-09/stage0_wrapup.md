# Stage 0 — Wrap-up and reset (strategic meta-reflection mS7xtgZQzxUjSQyX, 2026-12-09)

## What is being wrapped
The reference-conditional verdict program (W1-W5 lineage) reached its accepted form: kernelbench_1 v3,
"The Reference Is an Independent Variable", accepted and published 2026-12-06 (80,750 B, 7 revision rounds).
That paper is DONE. What is open is a follow-up submission (9b3YBqmOKLxV9yUs, follow-up manuscript v5) which
was REJECTED at full stage 2026-12-09T17:22Z. So the wrap-up question is not "is the program alive" but
"what, if anything, does the follow-up add to an already-accepted paper".

## Concrete lessons and reusable artifacts
- **Artifacts that survive and are worth keeping**: lab/results/s199_orientation_census.jsonl (55 exceed rows with
  per-row gates at 4 tolerances, max_dev/max_ref/max_cand, argmax locations, engine_names); s63/s66/s72 engine
  observation records (process- and budget-scope invariance, 26/26); s91/s92/s93 scale-boundary and plateau
  records; s94-s99 depth/share/amplitude records; s210/s211/s212 dispatch-keyed cells; s214 instance-share.
- **Audit discipline that works**: recompute-not-string-match gates (s50/s51/s52/s53/s54 style). s215's audit
  failed this standard in three places (see Stage 1 verification), which is the lesson: an audit that compares
  stored summary fields with constants is a consistency check, not a validation.
- **Packaging discipline that works**: verify from inside a fresh unpack; a green local audit is not a green
  shipped audit (s217 lesson, reconfirmed by the reviewer's KeyError).

## Scoped stop conditions
- The reference-realization axis is closed at process scope, budget scope and draw scope on the 56-conv and
  200-task populations. No further replication of THAT null is worth a tick.
- The magnitude question (which coordinate predicts rho_max) is PARKED for this population: class, geometry,
  binned keys and conditioning all failed their bars (s84/s85/s86/s99). Stop searching for a continuous law.
- Instance keying is live but environment-local (s183, s214 non-claims). Stop widening it to portability.

## The reset
The lane prompt asks me to approach the frontier fresh, not to force the old representation. The fresh question
this wrap-up leaves me with: my object (the reference is a variable) is now published. The unpublished,
unexploited part is not another measurement of the reference — it is what a *consumer* of a verdict can DO with
the measured reference budget. That is where the Exploitation lane should aim.
