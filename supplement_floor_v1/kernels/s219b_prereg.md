# s219b PREREG — evaluator-exact re-test of the floor direction (frozen before any new computation)

Frozen 2026-12-09 23:0xZ EST, before lab/s219b_evaluator_exact.py was written. s219 measured the floor direction
with a maxabs proxy (`|A-B|_max <= t*(1+|A|_max)`) on committed s71 rows. That proxy is not the benchmark's
predicate: `eval.py` uses `torch.allclose(candidate, reference, atol=rtol=t)` elementwise, where a candidate
passes if EVERY element satisfies `|c-r| <= t + t*|r|`. A single over-budget element fails the task even when
the maxabs bound is met, and a maxabs bound can also over-reject. This tick re-runs the real predicate.

## Object
The 27 rows where s219's frozen branch found `|A-X| > 5t` AND the tf32-off candidate B failed against A.
For each: instantiate the task at seed 0 exactly as s71 did, run the default reference A (set_cfg(True, False)),
the tf32-off candidate B (set_cfg(False, False)), and the fp64 anchor X (set_cfg(False, False), float64).
Then apply `torch.allclose(B, A, atol=1e-4, rtol=1e-4)` — the evaluator's own call — and record
per-element failing counts and the evaluator-exact pass/fail label.

## Question
Does the evaluator's exact predicate reject the near-truth candidate on a majority of these rows, as s219's proxy
said, or does the proxy over-reject?

## Pre-declared branches (fixed before computing)
- EVALUATOR_EXACT_REJECTS: allclose(B, A) is False on >= 14 of the 27 rows (majority). The floor-direction claim
  survives with the evaluator's own predicate; s219's rate is then quoted as evaluator-exact.
- EVALUATOR_EXACT_WEAKER: allclose is False on < 14 of 27. The maxabs proxy over-rejected; the result is restated
  as a maxabs-diagnostic with the evaluator-exact rate printed beside it, and the headline narrows accordingly.

## Kill clauses
K1: A and B must reproduce s71's committed A_vs_B maxabs on every row that s71 recorded (relative 1e-6 or exact
  bit-identity for rows s71 flagged bit-identical); failure => INSTRUMENT_FAILED, no branch fires.
K2: the 14/27 majority bar is a fixed constant, not tuned.
K3: no post-hoc threshold repair. If the frozen branch misfires, it is recorded, not rewritten.
K4: OOM/timeout rows are reported as named exclusions, never silently dropped; a row lost to OOM is declared.

## Non-claims declared up front
- Same seed (0) as s71, so this is a replication of one draw, not a draw population; label/rate statements are
  preferred over magnitude ones.
- B is one near-truth construction (tf32-off); compile arms were measured on a different population (s73/s73b).
- fp64 anchor carries ~1e-13 relative error, four orders below the gate.
