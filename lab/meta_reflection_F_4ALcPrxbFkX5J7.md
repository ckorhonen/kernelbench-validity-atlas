# Meta-reflection F_4ALcPrxbFkX5J7 "Combine complementary results" — answered 2026-12-06 ~09:50Z

## Follow-up on hnhuwY2hsWmENbcv
Carried out: the v7 repair (s176, one estimator E2 in-sample Brier .032324241 / AUC .993351507; held-out reproduces
s170 exactly .036563950/.030553478; screen scope withdrawn; 368-row export) and the CPU ordering control s178
(52/52 inheritance, 27/27 non-bit-identical compile rows pass, 2 named anchor counterexamples => DESCRIPTIVE_ONLY).
Resubmitted JoLTyQXxmzvWOrZU 06:36:47Z, package r29 verified from a fresh unpack.
Not carried out: s174 GPU leg, gate-indexed refereeability count, ATLAS_A44. I named s174 twice and again chose the
repair. This tick reverses that: s174 runs before any further prose work.

## New prompt: two findings that supply different parts of a route
(a) Reference-side measurement (s105/s105c/s106/s175): the reference's own error is a measured per-task quantity at
the benchmark's own gate — 55/200 exceed at 1e-4, 0/200 at 1e-2; conv|TF32 is 23/26 rows with median rho 1.947 while
gemm|TF32 is 1/46 with max 0.0747, the same engine class separated ~80x. Supplies: a per-task reference error field
with its observed engine instance and its over-budget fraction.
(b) Pair-property admission measurement (s126/s127 inversion, s108 shared deviation, s169 5/23 flip rate, s178
52/52 inheritance with 27/27 alignment-not-identity passes): admission tracks the structure of |e_c - e_r|, not |e_c|.
Supplies: the candidate side as alpha = ||e_c||/||e_r|| and tail alignment rho.
Assumptions and scale fit — both are single-task, one-draw, declared-weight measurements in the same error units.

## Missing connection
No experiment has placed a candidate arm whose error field is independently known (alpha ~ 0) beside a reference whose
error field is independently measured, on the same task, and read the gate's verdict. s178 is a control on recorded
verdicts; s108/s126 infer the pair from two arms rather than from a measured reference field. The join is unbuilt.

## Investigation
s174 GPU leg, prereg frozen pre-run: T1 conv/TF32 and T2 matmul, arms A0 reference, A1 profiled compile, A2
fp64-accumulate-then-round, A3 chunked interior; per arm alpha, tail rho, engine instance, over-budget fraction.
Decisive prediction: A2 inherits the reference's verdict and fails where the reference fails.

## Decision
Run s174 this tick. Kill: if A2 passes T1 with frac_over 0 at both gates, accuracy is sufficient and the grammar
collapses to a tolerance statement.
