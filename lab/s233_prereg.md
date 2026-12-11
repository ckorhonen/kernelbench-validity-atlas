# s233 prereg — strict-gate false-reject / false-accept calibration map, leg 1 (frozen BEFORE the script exists)

**Tick:** 2026-12-11 ~14:55 EST. **Lane:** realization-conditioned atlas — the ambitious attempt named by reflection
-UuzIMhVko0_dWul ("a false-reject/false-accept CALIBRATION MAP of the strict gate", instrument-calibration framing).
Leg 1 is CPU-only, on committed records; no GPU, no new measurement. Prereg file committed before any code runs
(s232 precedent: separate prereg file, not a docstring).

## Question

At the benchmark's shipped fp32 gate (1e-4) and at the shipped relaxed gate (1e-2), on the 25-task stratum of s219b,
what is the rate at which the evaluator (a) rejects a candidate that is closer to ground truth than the reference it
compares against, and (b) accepts a candidate that is farther from ground truth than the reference?

## Population and records

Source: lab/results/s219b_evaluator_exact.jsonl (25 rows, one draw per task; arms A = default reference, B = tf32-off
candidate; fp64 anchor = ground truth proxy). Gate-parameterised counts available per row: `A_vs_anchor_gate` (A vs
anchor at 1e-4) and `B_vs_anchor_gate` (B vs anchor at 1e-4). The relaxed 1e-2 leg uses the same maxabs and frac fields,
re-predicated as frac_rel > 0 and maxabs > 1e-2*(1+|X|). Because the records carry only the extremum `maxabs` and the
1e-4-predicated `frac`, the 1e-2 fraction is NOT recoverable from them; the 1e-2 leg therefore rests on the extremum
predicate only, and that limitation is declared as a non-claim.

Distance-to-truth ordering per task: d_A = A_vs_anchor_gate.maxabs/rho-denominator proxy = rho_global at 1e-4
(recorded), d_B = B_vs_anchor_gate.rho_global. Reference distance d_R is the recorded evaluator fail_frac against A
(i.e. A vs itself is 0) — no: d_R is defined as 0 by construction of the evaluator; ground-truth ordering is taken
from rho_global vs the fp64 anchor, which is the recorded quantity.

## Definitions (fixed, no post-hoc edits)

- **FR (false reject)**: evaluator.passes == False AND d_B < d_A (candidate closer to anchor than the reference it was
  compared against), with d_B > 0. Rows where d_B == 0 are bit-exact and cannot be rejected, so they are excluded
  from the FR denominator and counted separately.
- **FA (false accept)**: evaluator_vs_anchor.passes == True AND d_B > d_A AND d_A > 0 (anchor comparison passes a
  candidate farther from truth than the reference). d_A > 0 excludes rows where A is bit-exact to the anchor.
- **True negative (TN)**: evaluator.passes == False AND d_B >= d_A (the candidate really is no better than the
  reference on the strict gate).
- Denominators are task counts on the 25-task stratum; rates carry Wilson 95% intervals; level twins (pid 54/61 and
  other same-level pairs) are noted but not deduplicated because each pid is a distinct task file.

## Frozen predictions (recorded before running)

- P1: FR rate at 1e-4 will be >= 0.40 of tasks (s219b measured 11/25 = 0.44 evaluator-exact rejects and s231 showed
  10 of 11 are rejects of the better arm). Expect 10/25 = 0.40.
- P2: FA rate at 1e-2 will be 0/25. Kill clause for shipping the 1e-2 leg separately: 0/25 at 1e-2 AND no task that
  is FR at 1e-4 changes status at 1e-2 => fold into the column note, do not ship a separate 1e-2 statement.
- P3: the FR set will be confined to tasks whose reference exceeds the gate (d_A >= 1). If any FR task has d_A < 1,
  the FR mechanism is not reference-exceedance and the map must state that plainly.

## Reconsider-if (the reflection's clause)

If the 1e-2 leg yields 0/25 false accepts and adds no task-level information beyond s219b's 11/25, the calibration
map is a one-row instrument-calibration statement, not a new contribution; it is folded into the interval-column
note and the lane returns to the standing list.

## Instrument discipline

K1: recompute the 1e-4 FR/FA counts from the jsonl and tie out to s219b's evaluator_exact_rejects_n (11) exactly.
K2: recompute the 1e-2 extremum predicate from maxabs and the recorded ref_max_abs and tie out on the 1e-4 leg to
the recorded A_vs_anchor_gate.frac == 0.0 pattern (24/25 rows). K3: no thresholds invented post-hoc; every number in
the prose is emitted by the script.

## Non-claims

One draw per task; one arch (GB10 sm_120); one torch build; rho/maxabs are arithmetic-error statements against an
fp64 anchor, not evaluator-exact statements except where the evaluator's own predicate was run (s219b did run it);
the 1e-2 fraction is an extremum-only reading.
