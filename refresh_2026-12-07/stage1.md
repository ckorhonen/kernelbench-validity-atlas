# Stage 1 — Understanding the task (2026-12-07)

The follow-up is one paper about what a reference's numerical realization IS, not a scaling study.
Three candidate pieces (scale invariance, geometry spread, draw rate) are axes of one profile.

Key conclusions:
- Batch-invariance is close to tautological: one engine instance across scales => the ratio cannot move.
  It is a dispatch fact, one sentence, not the headline.
- The informative object is the domain edge: where sigma stops tracking the operand.
- Committed rows (s168, conv-25 batch 32) fit a two-term model: sigma(c) = sqrt(A^2 + (B c)^2) with
  A ~ 1.531e-5 (absolute plateau at c>=0.25) and B ~ 8.2e-5 (sigma/c plateau for c<=0.0625);
  crossover c* = A/B ~ 0.19, matching the measured edge at 0.25. rms_out floors at ~0.0825.
- Weakest piece: geometry spread (description, no engine control). Cheapest mechanism test = engine-invariance
  requirement + mode manipulation (s183 already moves 1/10 engines).
- Deepest unexamined assumption: reference stability across environments — already broken by s180/s183
  (27/51 vs 55/55 at identical versions, 7 manipulations inert).
