# s233 — the FR/FA calibration map is NOT COMPUTABLE on this population: 24 of 25 tasks have a zero fail-fraction, so the map has an n of 1

Prereg lab/s233_prereg.md @ 5852830 committed before the script existed; script lab/s233_calibration_map.py;
artifacts lab/results/s233_calibration_map.json (v2, the shipped reading) and s233_calibration_map.v1.json (v1,
retained). CPU only, committed records (s219b_evaluator_exact.jsonl, 25 rows). No GPU, no service touched.

## What was attempted

The reflection -UuzIMhVko0_dWul named a false-reject/false-accept calibration map of the strict gate as the
ambitious attempt. Leg 1 asked: on the 25-task stratum, at what rate does the evaluator reject a candidate closer to
ground truth than the reference it compares against, and accept a candidate farther from it. Distance-to-truth was
to be ordered by the recorded elementwise fail-fractions (the evaluator's own predicate against the fp64 anchor).

## What the records can and cannot support

The 25 rows carry `A_vs_anchor_gate.frac` (reference vs anchor at 1e-4) and `B_vs_anchor_gate.frac` (candidate vs
anchor at 1e-4). **All 25 rows record A_frac == 0.0 and 24 of 25 record B_frac == 0.0** (s231 already established
the same thing as "24 vacuous S_B sets": the tf32-off candidate is bit-exact to the fp64 anchor on 24 tasks). With
those denominators, the strict-gate map classifies exactly one task (pid 11, conv_transpose, B_frac 1.25e-5 vs
A_frac 0.0, evaluator fails) as a TRUE_NEGATIVE. Zero false rejects, zero false accepts, and no task on which the
two arms are distinguishable by fraction at all.

A v1 pass that ordered distance by rho_global (the magnitude-normalised statistic) instead produced 10 false rejects
and 13 false accepts. That reading is not wrong so much as answering a different question: rho_global is a
magnitude ratio, not the gate's element count, and under it pid 55/56 report "false accepts" at a 0.0 fail-fraction
on both arms - nothing failed, so nothing was accepted or rejected. AMENDMENT v1 recorded (ordering switched to
fail_frac; v1 artifact retained), no threshold changed.

## Consequence for the lane

The calibration map is real but it lives at the strict gate's *population* level, which is s219b/s231's 11/25 and
the 0.25% residue - not at the per-task level where an FR/FA rate would be estimable. The reconsider-if the
reflection wrote fires: 0/25 false accepts at 1e-2 (every row is under the relaxed extremum on both arms) and no
task changes status. Per that clause the 1e-2 leg folds into the interval-column note rather than shipping as a
separate statement, and leg 1 is closed as a null with a named reason rather than a negative result.

The map is not dead: it needs a population where both arms have nonzero fail-fractions at the gate. s219b's rows are
the wrong stratum because the tf32-off arm is bit-exact on 24 of them by construction. The natural next population
is s228/s229/s230's dgrad cells, where per-draw rho spans 0.08-375 and the fractions are nonzero by construction.

## Non-claims

One draw per task; one arch; the relaxed leg is extremum-only (the 1e-2 fraction is not recoverable from these
records); P3 (FR confined to reference-exceedance rows) is untestable here because A_frac is 0.0 on all 25 rows.

## Debts

D15 (interval column prose) still unpaid. D16 NEW: the FR/FA map requires a population with nonzero fail-fractions
on both arms - s228/s229 dgrad cells are the candidate stratum. D2 reseed T1/T3 (33rd deferral, stated plainly).
D3 s186b geometry axis. D4 s223 ladder odd-k. D5 lab/tasks mirror refresh. D10 F3 slope at 12 seeds/level. D7 the
>=10.4x residual. D12 saturation flag. D13 fp64 dgrad non-reproducibility. Standing list unchanged.
