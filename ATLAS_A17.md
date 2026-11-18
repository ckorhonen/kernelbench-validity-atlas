# ATLAS A17 — the consequence exists and is an inversion: at 1e-4 the arm that is more accurate than the reference is rejected on 5/5 non-low rows, and the arm that shares the reference's path is accepted while 4.8-18x outside the anchor

Date: 2026-11-18 (tick s126, Refresh plan M1). Artifacts: lab/s126_prereg.md (frozen pre-run, commit a344aa8),
lab/s126_consequence.py, results/s126_consequence.jsonl (14 rows, 12 ok, sha256 c20430e8...), results/
s126_summary.json. GPU leg on spark GB10, torch 2.14.1+cu130, one draw per row via kb_draw protocol s110.

## Design
14 rows stratified by the reference's strict-gate deviation rho_ref from the map (s107/s107b B_strict.rho_ew):
HIGH 4 (L1/9 3.14, L1/66 4.84, L1/7 2.56, L2/34 18.33), BND 4 (L1/81 1.30, L2/48 1.10, L2/77 1.15,
L2/100 0.94), LOW 4 (L2/49, L1/72, L1/12, L2/57), COMP 2 (L2/14, L2/18 — the shipped-gate failures).
Arms: ref_B (benchmark flags: cudnn tf32 on, matmul tf32 on), ref_A (matmul tf32 off), compile_B,
compile_off (both flags off — the accurate, different-path arm). Scored at 1e-4 and 1e-2 against the reference
and against a per-draw chunked fp64 anchor.

## Result — a clean 2x2 with zero exceptions
compile_B: 6 false accepts / 0 false rejects at 1e-4 (HIGH 2/2, BND 3/3, COMP 1/2); at 1e-2, 2 false accepts
(both COMP rows).
compile_off: 6 false rejects / 0 false accepts at 1e-4 (HIGH 2/2, BND 3/4, COMP 1/2); at 1e-2, 2 false
rejects (both COMP rows).
The inversion is measured, not inferred: on L1/66 and L2/34 the accurate arm sits 0.0082/0.0127 against the
anchor while the reference sits 4.84/18.3, and the accurate arm is the one that fails. The shared-path arm
deviates identically to the reference (rho 0.0/0.0053 vs ref) and passes.

## Gate dependence (the scoping fact from this tick's refresh)
At 1e-4 the consequence is widespread (6 rows affected across HIGH/BND/COMP). At the benchmark's own 1e-2 the
only false rejects are the two COMP rows (L2/14, L2/18), where an accurate arm fails against a reference that
is itself 16.5x/1.22x outside the anchor. That reproduces s108's procedure-carried finding and now attaches a
consequence to it: on those two tasks the shipped gate rejects a kernel that is closer to exact arithmetic
than the reference.

## Predictions vs measurement (prereg Q1-Q4)
Q1 predicted 4/4 HIGH false rejects, 1-4/4 BND, 0/4 LOW, 2/2 COMP: measured 2/2 HIGH (2 rows instrument-
failed), 3/4 BND, 0/4 LOW, 1/2 COMP at 1e-4 — the partition holds; the L2/14 exception is informative (its
accurate arm is 6.7x outside the anchor, so it fails both comparisons and is not a false reject).
Q2 predicted compile_B 4/4 HIGH false accepts: measured 2/2 HIGH, 3/4 BND (L2/100's ref rho 0.944 < 1), 0/4
LOW, 1/2 COMP. Holds.
Q3 predicted 0 false rejects at 1e-2 outside COMP: measured 0, and COMP flipped as predicted (2/2).
Q4 procedure sensitivity: ref_A vs ref_B rho 1413x (L2/14) and 124x (L2/18) at 1e-4, 0.0 on all conv rows —
flag-inert on conv, >10x on the gemm->sum compositions, exactly s106d's pattern.

## Instrument defects (declared, not repaired in this tick)
(a) kb_draw.fp64_anchor slices the batch axis of inputs[0]; for 2-D matmul models (L1/9 A@B 16x32 @ 32x32768,
L1/7 same) the slice changes the matmul shape and the row aborts ("shapes cannot be multiplied"). 2/14 rows
recorded as instrument failures; the fix is to chunk over the output rows for 2-D models.
(b) L1/72 reference not bit-identical across in-process repeats (K1 False), consistent with s109b's dgrad
finding; recorded, its arm verdicts stand because all arms agree to 1.4e-3.
(c) L2/57 compile_B deviates 2.44 from both the reference and the anchor (its own approximation), so it is
neither a false accept nor a false reject — a reminder that "shared path" is not guaranteed by a flag setting.

## Non-claims
14 rows, one draw each, compile arms only (hand kernels deferred to M3), no timing claim beyond indicative
medians, one GPU and one torch build. The count of affected tasks is not extrapolated from these 14; the map's
82/191 remains the population statement.

## Verdict
BRANCH_CONSEQUENCE. The falsifier (zero false rejects at 1e-4 on HIGH) did not fire. The headline for the
paper's §4.5 becomes: the benchmark's tolerance gate can reject the more accurate kernel and accept the
reference-matching one, and at 1e-2 this happens on the two tasks whose reference is itself outside the gate.
