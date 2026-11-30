# ATLAS A26 — the margin-keyed selector, scored on measured cells (s138)

**Question.** Does a rule keyed on the measured realization plus the cached reference margin predict the
benchmark's own strict-gate verdict better than s58's arm-class baseline (0.964286)? This was the last
deferred commitment from three reflections and the W4 debt that has been carried since s128's kill.

**Rule and population.** Frozen prereg lab/s138_margin_rule_prereg.md, committed at e5b9c96 before any
computation; runner lab/s138_margin_rule.py; artifact results/s138_margin_rule.json
(sha256 066721ca…). CPU-only rescoring of committed artifacts: the 81 measured cells of s128 (27 tasks
x 3 arms, candidate-vs-refB margins and actual verdicts at 1e-4) joined to cards v2's per-task
rho_B and A/B identity flag. Rule M: PASS iff same_measured_realization OR rho_B <= 1.0, where
same_measured_realization is compile_B or (A-procedure arm and card A/B bit-identity). No fitted
constants; the threshold is the gate.

**Result on the gemm stratum (24 cells).** M 23/24 = 0.9583 (Wilson 0.798-0.993); B0 15/24 = 0.625;
B1 13/24 = 0.542; ORACLE (measured candidate margin, headroom bound only) 24/24. M beats the arm-class
baseline by 33.3 pp and loses one cell — L2/14 compile_B, where the compiled arm shares the declared
realization yet deviates 2.75x from refB (measured rho_cand 2.747). So the margin quantity transfers to
gemm and the realization key mostly holds; the residual is compilation divergence inside a shared
declared realization.

**All 81 cells.** M 71/81 = 0.8765, B0 62/81 = 0.7654, B1 59/81. The ten M errors split 4 false
rejects / 6 false accepts. Both classes are the same residual, seen from opposite sides: 4 conv ref_A
rows where the card's identity flag is FALSE but direct measurement gives rho_cand = 0.0 (bit-identical,
pass) — the card's flag is a rho-ratio proxy, not a bit comparison — and 6 conv compile_off rows where
the card says same-realization yet the compiled arm fails at 1.1-5.0x.

**Frozen branch: SELECTOR_KILLED_ROUTE_C.** M 0.9583 <= 0.964286, so the kill fired by one cell on the
declared bar. The bar came from a different population (s58's 672 armchecks over 56 shapes), so this is
a formal bar crossing, not an equivalence; M's advantage over B0 on the same cells is 33 pp. The
consequence recorded in the s131 decision stands: the selector ships as a diagnostic layer, the map,
the declaration standard and the interval remain the contribution, and no further selector work is
queued.

**Validity domain.** Gemm cells at 1e-4 under the s110 draw 0; 8 tasks x 3 arms; stratified exceed-heavy
sample, so accuracy is not a population rate. Card rho_B tie-out to s128's measured rho_ref agrees within
1e-3 on 69/72 cells; L1/72 disagrees 6.2% (0.001098 vs 0.001171) — a cross-artifact reproducibility gap
on a sub-gate row, named not repaired. Compilation divergence is unmodellable from cards alone.

**P2 row.** {op_class: gemm (primary), rule: realization-keyed margin M, domain_predicate: gemm, 1e-4,
s110 draw 0, arms {compile_B, compile_off, ref_A}, derived_coords: none claimed (cell-level rescoring),
boundary_ref: s138, variance: Wilson intervals, n_reps: 1 draw per cell, date: 2026-11-30}.
