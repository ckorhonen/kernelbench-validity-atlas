# ATLAS_S231 — the floor's coincidence claim is a fraction statement, and its element sets overlap at 0.997 not 1.0

Date: 2026-12-11. Lane: realization-conditioned atlas, floor debt D1 (the joint-mask pass, unrun since 12-10, 5th tick).
Prereg: `lab/s231_prereg.md` @ 6030e7c, committed before the script was written. Runner `lab/s231_joint_mask.py`,
analysis `lab/s231_analysis.py`; artifacts `lab/results/s231_rows/` (25 per-task files, s228 D8 convention),
`lab/results/s231_joint_mask.jsonl`, `s231_joint_mask_summary.json`, `s231_run.txt` (stderr empty).

## What was asked

FLOOR_MANUSCRIPT §3.2 asserts the candidate's evaluator-exact failing fraction equals the reference's over-budget
fraction "to within 1e-3 on 24 of 25 tasks" and then reads that as "the reference's over-budget element set *is* the
candidate's failing set". Fraction equality was measured; set identity was inferred. This leg measures the sets:
S_B = {|B-X| > t+t|X|}, S_R = {|A-X| > t+t|X|}, S_BA = {|B-A| > t+t|A|}, elementwise in fp64, index space =
flattened output, chunked.

## Instrument tie-out (exact)

Same arms, flags, seeds and predicates as s219b, so the run is a re-instrumentation and every derived fraction must
reproduce s219b:
- K1 |S_BA|/total vs s219b `evaluator.fail_frac`: **25/25 pass, max |Δ| 6.6e-7** (chunked-rounding floor).
- K1c |S_R|/total vs s219b `A_vs_anchor.frac`: **25/25 pass, max |Δ| 0.0**.
- K1b (the prereg's mis-aimed pairing, |S_B|/total vs `evaluator.fail_frac`) 14/25: on the 11 tasks where the
  candidate is bit-exact to truth, `evaluator.fail_frac` tracks A_vs_B (0.5185 etc.) while |S_B| is 0. Declared as a
  prereg coding slip, not threshold-repaired; the verdict rule reads J_BR and is unaffected.

## Result — frozen verdict COINCIDENCE_SETS_FAILS

The frozen rule was written for the strong claim, and it does not hold, but the reason is structural rather than a
failure of the mechanism.

|S_B| is **zero on 24 of 25 tasks**. The tf32-off candidate is not merely near-truth, it is bit-exact to the fp64
anchor under this predicate at 1e-4 on every task but pid 11. So the set relation the paper inferred cannot be a set
identity: an empty set is Jaccard-undefined, and where the only finite case exists (pid 11, a true negative where the
candidate is itself 0.26 over budget) J_BR is 0.236 with |S_B\S_R|/|S_B| = 0.41.

The sharper quantity is the one the paper's sentence actually needs, and it is reported without a kill:
**J_BA_R, the Jaccard of the evaluator's fail set with the reference's over-budget set, is 0.6997–0.9995 across the
11 tasks that fail (median 0.9973), and |S_BA ∩ S_R|/|S_BA| is 0.777–0.9998 (median 0.9987).** Ten of the eleven sit
at 0.993 or above. Elements where the evaluator fails with *neither* arm over budget: 1,513,954 of 615,135,849
(0.25%), concentrated in pid 11 (845,970).

## Reading

The floor paper's mechanism sentence survives, but as a statement about fractions and about near-coincidence, not
set identity. §3.2's "the reference's over-budget element set *is* the candidate's failing set" should be rewritten to:
the evaluator's failing set overlaps the reference's over-budget set at median 0.9987, with a measured 0.25% residue
of elements that fail with neither arm over budget, and set identity is unverifiable on 24/25 tasks because the
candidate is bit-exact to the anchor there. This is a strengthening in one direction (the overlap is measured, not
inferred) and a correction in another (identity was never measured and is vacuous where S_B is empty).

## Non-claims

One draw per task, one arch, one flag config; first output tensor only, exactly as s219b; no timing claim; no K2
anchor-repeat leg (s229 D13 already established cuDNN fp64 dgrad is not bit-reproducible, so a mask-level repeat
would not adjudicate anything this leg needs).
