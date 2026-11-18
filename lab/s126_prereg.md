# s126 prereg — candidate-consequence matrix (frozen BEFORE the run; commit precedes execution)

Tick 2026-11-18 (Refresh FCwgOZpXqqVtaRfH). LEAD from the plan: does the reference's own deviation flip
verdicts on real candidate arms, and in which direction?

## Design (declared before any row is recorded)
Rows (14), stratified by the reference's strict-gate deviation rho_ref (map artifact s107/s107b, B_strict.rho_ew):
- HIGH (rho_ref >= 2): L1/9 (elementwise, 3.14), L1/66 (conv, 4.84), L1/7 (gemm, 2.56), L2/34 (convT, 18.33)
- BND (0.85 <= rho_ref <= 1.35): L1/81 (1.30), L2/48 (1.10), L2/77 (1.15), L2/100 (0.94)
- LOW (rho_ref <= 0.02): L2/49, L1/72, L1/12, L2/57
- COMP (composition, shipped-gate failures from s107): L2/14 (gemm->sum), L2/18 (gemm->sum->pool)
All built with kb_draw.build(protocol="s110", seed=0) so reference, arms and anchor share one draw.
Arms: ref_B (cudnn tf32 on, matmul tf32 on — the benchmark's flags), ref_A (matmul tf32 off),
compile_B (torch.compile under B), compile_off (torch.compile under both flags off = accurate, different path).
Anchor: kb_draw.fp64_anchor (chunk 16, fp64, GPU), with a CPU fp64 subsample tie-out (K2).
Scoring per arm and per gate g in {1e-4, 1e-2}: pass_vs_ref = elementwise max(|arm-ref|/(g+g|ref|)) <= 1;
pass_vs_anchor = frac_vs_anchor at g == 0. Also record rho vs each comparator, and a 7-rep median time
(indicative only, no timing claim).

## Frozen clauses
Q1 CONSEQUENCE AT 1e-4: false reject := (fails vs ref) AND (passes vs anchor). Predicted: 4/4 HIGH,
0/4 LOW, 1-4/4 BND, 2/2 COMP. Label BRANCH_CONSEQUENCE if >=1 false reject exists; BRANCH_MEASUREMENT_ONLY
if zero on HIGH.
Q2 FALSE ACCEPT AT 1e-4: (passes vs ref) AND (fails vs anchor). Predicted: compile_B 4/4 HIGH, 0/4 LOW;
compile_off 0/4 HIGH.
Q3 AT THE SHIPPED 1e-2: predicted false rejects 0 on HIGH/BND/LOW; COMP rows may flip (s108 found the two
rows are procedure-carried).
Q4 PROCEDURE SENSITIVITY: ref_A vs ref_B elementwise rho recorded per row; predicted >10x on gemm rows where
the flag moves the engine (s106d), unchanged on conv rows.
K1: repeat reference twice in-process, bit-identical required per row. K2: anchor vs CPU fp64 subsample
<= 1e-9 relative. Rows failing K1/K2 are recorded as instrument failures, not dropped.

## Kill / ship decision
Zero false rejects at 1e-4 on HIGH => the claim is measurement-only: ship the map as descriptive, do not argue
grading consequences, and pivot the remaining 24h to the admissibility leg (M3).
False rejects present => headline becomes misgrading; fold into §4.5, ship the matrix as an ATLAS entry and a
post-11 comment.

## Declared reductions (not silent)
14 rows, not the plan's "~20": compile cost per row dominates wall clock and this tick is bounded at 45 min.
Strata are 4/4/4/2 with the same predicates. Hand-kernel arms are dropped to M3 (declared extension).
