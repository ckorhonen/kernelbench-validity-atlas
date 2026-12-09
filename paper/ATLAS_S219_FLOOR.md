# s219 RESULT — the reference floor binds by REJECTING accurate candidates (BRANCH_REJECTS_ACCURATE)

Prereg lab/s219_prereg.md (commit 1b20757, frozen pre-run; AMENDMENT v1 recorded after a v0 run that fired
INSTRUMENT_FAILED on an ill-posed K1 target, no thresholds changed). Script lab/s219_floor_direction.py.
Artifacts: lab/results/s219_floor_direction.json (v1), s219_floor_direction_v0.json (retained v0).
Source: lab/results/s71_full_audit.jsonl (200 tasks, committed 2026-11-16 under its own prereg). No GPU.

## Frozen verdict
**BRANCH_REJECTS_ACCURATE.** K1 (replacement, triangle inequality on committed rows) PASSES.

## The measured statement
Full denominator 200 tasks. Labelled stratum: the 54 tasks s71 flags as exceeding the strict 1e-4 gate against
the fp64 anchor (28 conv_transpose, 25 conv, 1 gemm — fixed by s71's prereg, not this tick).
- The reference is a median 5.09x over budget from truth on that stratum, max 110.2x.
- On the 28 tasks where it is >5x over (conv 15, conv_transpose 12, gemm 1), a near-truth candidate
  (tf32-off reference, itself at median 0.018x of truth) FAILS the evaluator's predicate against the reference
  on 27/28 = 96.4%. The single exception is task 14 (gemm, 110.2x over) where the candidate is also 110.2x over,
  i.e. both are wrong together rather than the candidate being rejected for being right.
- On the delivered population (130 rows where the candidate passes against the reference), the passing
  candidate sits at median 0.0092x of the budget from truth, ratio to the ceiling 0.0080. So the hidden-error
  ceiling (BRANCH_HIDES_ERROR) is real but negligible: pass means "agrees with the reference", and the candidate
  is typically ~100x closer to truth than the reference is.

## What this changes
The published v3 says the verdict moves when the reference changes. This says WHICH WAY it moves and why it
matters: on 28 of 200 tasks the benchmark's own reference is so far from ground truth that a kernel which is
essentially exact fails. The benchmark is not merely reference-conditional; in a measurable subset it is
anti-correlated with accuracy — it rejects the better kernel. That is a consumer-facing defect with a
quantified population, and it is not in v3 (v3 reports exceedance counts, not candidate outcomes on those rows).

## Scope and non-claims (as declared in the prereg)
- One draw per task; magnitudes carry the draw caveat, labels/rates are the preferred statement.
- B (tf32-off) is one construction, not the candidate space. compile arms were measured in s73/s73b elsewhere.
- fp64 is an accuracy proxy with ~1e-13 relative error, four orders below the 1e-4 gate.
- The population is selected (conv/TF32 regime) and is labelled as such; the full 200 denominator is printed.

## Next
(1) The paper: one contribution — "the benchmark rejects near-truth kernels on a measured subset because its
reference is over budget", with the 27/28 rate, the 5.09x/110.2x magnitudes, the 130-row delivered slice, and
v3 cited as the companion whose gap this closes. (2) Verify the 27/28 rate is evaluator-exact by re-running the
allclose predicate directly on the failing rows rather than the maxabs proxy (one cheap GPU leg, s219b).
(3) Fold the reviewer's F3 flag defect (s210/s211 set TF32 True) into any prose that cites those rows.
