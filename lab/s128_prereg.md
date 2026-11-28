# s128 PREREG — FROZEN BEFORE EXECUTION (2026-11-28)

**Question (W4 revisit, reflection Czrsu71tbooEOxQo / this tick's meta-reflection):** does a
reference-conditional admissibility rule predict the benchmark's own verdict better than the
arm-class baseline (s58's 96.4286%), on a stratified sample of the 191 map rows?

Population: 28 rows drawn deterministically from the 191 ok rows of results/s107_summary.json +
s107b_summary.json (the procedure-B map), stratified as: conv|TF32 exceed 4, convT|TF32 exceed 4,
gemm|TF32 exceed 4 (fresh), conv clean 2, convT clean 2, gemm clean 3, elementwise|TF32 exceed 2,
non-conv/non-gemm clean (reduction/norm/pool/softmax/other) 5, boundary rho in (0.5,2] 3, plus
4 tie-out rows shared with s126/s127 (L2/14, L2/18, L1/66, L2/48). The exact list is printed by
the runner before the first row and reproduced in the artifact header; it is not re-drawn.

Per row: build under protocol s110 seed 0; refB = reference under the benchmark's flags
(matmul tf32 ON, cudnn tf32 ON); refA = reference under procedure A (matmul tf32 OFF, cudnn ON);
chunked fp64 anchor; arms = compile_B (compiled under ref flags), compile_off (compiled under
both flags OFF), ref_A (the reference itself re-run as a third arm). Scoring gate = 1e-4
element-wise allclose against refB (rho_ew <= 1.0), and against the anchor (pass_anchor).

**R\* (frozen, parameter-free, no fitted constants):** predict pass_ref(a,t) = TRUE iff
proc(a) == proc(ref) OR rho_ref_1e-4(t) <= 1.0, where rho_ref_1e-4 is measured this run as
refB vs the chunked fp64 anchor at 1e-4. proc(compile_B) == proc(ref) by declaration;
proc(compile_off) and proc(ref_A) differ by declaration. Nothing is tuned; the threshold is the
gate itself, so in-sample accuracy equals out-of-sample accuracy for this rule.

**B0 (arm-class baseline, the s58 generalization):** predict pass_ref = TRUE iff the arm's
declared arithmetic class is TF32-bearing (compile_B, ref_A) and FALSE for compile_off.

**B1 (always-admit):** TRUE on every cell.

**Primary:** cell accuracy of R\* vs B0 vs B1 over all 28 rows x 3 arms.
KILL: R\* accuracy <= 0.964286 (s58's arm-class baseline) => the dispatcher stays descriptive
and the consequence matrix is the paper; no selector claim ships.

**Q2 (diagnostic, no verdict):** Spearman between rho_ref_1e-4 and rho(compile_off vs refB) at
1e-4 over differing-procedure arms with rho_ref > 0 — does one measured number per task bound
the accurate arm's failure margin?

**Q3 (reconsider-if (a) from Czrsu71tbooEOxQo):** fraction of rows where compile_B and
compile_off agree on the verdict at the shipped 1e-2 gate. >= 90% => nothing to select and the
reference axis is diagnostic only.

**Q4 (reconsider-if (b)):** false_reject / false_accept counts at 1e-4 by family. If every
inversion sits in conv/convT/gemm and none in the other families, the consequence is
family-scoped.

**Controls:** K1 in-process repeat of refB bit-identical; K2 anchor self-check rel <= 1e-9 and
chunk-16 vs chunk-64 invariance on one conv row; K3 tie-out to s126/s127 on the four shared rows
(rho_ew and frac, rel <= 1e-6); K4 declared-class check: profiler label of refB recorded per row,
and any row whose label contradicts the declared TF32 class is named (not repaired).

**Declared non-claims:** one draw per row (the s110 draw); 28 of 191 rows; verdicts only, no
timing claim (times recorded as medians under whatever external load exists, labelled);
compile_B "shares the reference's procedure" is a declaration, not a guarantee (s126's L2/57
counterexample class).

**Instrument rules carried:** every clause names numerator and denominator; coded verdicts print
the compared numbers; a scope word in a clause is a filter in the code; v0 artifacts are kept on
amendment.
