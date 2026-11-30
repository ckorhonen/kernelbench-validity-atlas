# s138 PREREG — FROZEN BEFORE EXECUTION (2026-11-30)

**Question (W4 debt, deferred across three one-in-three slots; reflection QX3PEDD revisit):** does a
rule keyed on the *measured* realization and the cached reference margin predict the benchmark's own
strict-gate verdict better than s58's arm-class baseline (0.964286) on gemm cells?

**Population.** All 81 cells of results/s128_analysis.json (27 tasks x 3 arms, measured candidate
margins and actual verdicts at 1e-4). Primary stratum = gemm: 8 tasks x 3 arms = 24 cells. Cards v2
(results/s135_reference_cards_v2.jsonl) supply per-task rho_B at 1e-4 (deviation.gate_1e-4.B.rho_ew)
and the measured A/B bit-identity flag (type_b.a_b_bit_identical). No row is re-drawn or re-measured;
this is a CPU-only rescoring of committed artifacts.

**Rules (all parameter-free; threshold is the gate itself, 1.0, nothing fitted).**
- M (frozen primary, realization-keyed margin): PASS iff same_measured_realization(a,t) OR
  rho_B(t) <= 1.0. same_measured_realization := (a == compile_B) OR (a in {ref_A, compile_off} AND
  card.type_b.a_b_bit_identical == true). Rationale: a candidate in the reference's own realization
  passes by construction (s130 Q3 measured compile_B inheritance 4/4); a candidate in a different
  realization deviates from refB by approximately refB's own margin (s128 Q2 Spearman 0.99982).
- B0 (s58 arm-class baseline): PASS iff arm in {compile_B, ref_A}.
- B1: PASS always.
- ORACLE (headroom bound, not a claim): PASS iff measured rho_cand <= 1.0.

**Primary metric.** Cell accuracy of M vs B0 vs B1 vs ORACLE on the 24 gemm cells, and the same four
on all 81 cells as declared secondary. External bar: s58's 0.964286.

**KILL.** M accuracy <= 0.964286 on the gemm cells, OR M <= B0 on those cells => the selector does not
ship as a selector (Route C, as recorded in the s131 decision): the map, the declaration standard and
the interval remain the contribution, and no further selector work is queued.

**Declared non-claims and limits.**
- Cells, not tasks; one draw per task (s110 seed 0); the 27-task sample was stratified exceed-heavy,
  so accuracy is not a population-representative rate. Wilson intervals reported, no CI-based verdict.
- same_measured_realization(a == compile_B) is a declaration with a measured counterexample class:
  s130 Q3 measured inheritance 4/4 on its four rows, but s128's compile_B passes on 7 conv rows where
  rho_B > 1. The rule is frozen with that limit; it is not repaired post hoc.
- The rule reads cards only (no candidate measurement), so it cannot see compilation-induced
  divergence within a shared realization. That residual is named, not fixed.

**Q2 (control).** Tie-out: card rho_B vs s128's rho_ref on the same task should agree (both draw 0,
s107 map / s110 protocol). Any cell whose rel disagreement exceeds 1e-3 is printed and named.

**Q3 (diagnostic).** Per-cell table: arm, rho_ref, rho_cand, actual, M, B0, ORACLE, plus the card
flags used, so every error class is visible.

**Instrument rules carried.** Every clause names numerator and denominator; verdicts print the
compared numbers; scope words are filters in code; artifacts are sha256'd and committed with the
prereg in the same commit before the run.
