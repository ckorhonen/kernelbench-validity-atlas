# s127 prereg — close the s126 instrument debt: chunked fp64 anchor for 2-D matmul models, HIGH at 4/4, gemm procedure sensitivity

Frozen before execution. Commit of this file + lab/kb_draw.py + lab/s127_consequence_gemm.py precedes the first row.

## Why
s126 (results/s126_consequence.jsonl) lost 2 of 14 rows instrument-side: `kb_draw.fp64_anchor` sliced every input on
dim 0, so a matmul's second operand (K, N) became (chunk, N) and the call aborted (L1/9, L1/7, both HIGH stratum).
HIGH is therefore 3/4 decidable, not 4/4, and the procedure-sensitivity question (ref_A vs ref_B) has no gemm coverage.
The fix is a slicing convention, not a new measurement: slice a tensor only when its dim0 equals the batch count being
chunked; verify block shape against the fp32 model on the same slice; self-check two interior rows against a direct
fp64 call; fall back to a whole-model fp64 call if the chunked path raises or mismatches. `fp64_anchor` keeps its
tensor-only signature (info in `kb_draw.LAST_ANCHOR_INFO`) so no recorded leg changes behaviour.

## Rows
Repair: L1/9 (Tall_skinny, A 32768x32 @ B 32x32768), L1/7 (small_K, A 32768x64 @ B 64x32768).
Tie-out controls (must reproduce s126 recorded values exactly): L1/66, L2/34.
Protocol s110, seed 0, as in s126. Arms: refB (cudnn tf32 on, matmul tf32 on), refA (cudnn on, matmul off),
compile_B (both on), compile_off (both off). Gates 1e-4 and 1e-2. Median-of-7 timing per arm, warm-up call first.

## Frozen clauses (each can fail in a way that changes what ships)
Q1 HIGH_CLOSURE: both repaired rows produce a valid anchor (path=chunked, block shape == fp32 probe shape, self-check
rel <= 1e-9) and are scored at both gates. Prediction: HIGH becomes 4/4 decidable.
Q2 INSTRUMENT: anchor(16) and anchor(64) agree to rel <= 1e-9 on both repaired rows, and the tie-out controls reproduce
s126's recorded refB-vs-anchor fracs and rho_ew to rel <= 1e-6. Kill: any disagreement > 1e-6 => the anchor is still
untrusted, both rows stay excluded, HIGH stays 3/4, and s126's inversion is declared conv-only pending repair.
Q3 CONSEQUENCE_REPLICATION: on the repaired gemm rows the s126 inversion direction must replicate — the accurate arm
(compile_off) fails at 1e-4 against the reference while inside budget against the anchor (false reject), and the
shared-path arm (compile_B) passes against the reference while outside budget against the anchor (false accept).
Kill (narrows what ships): if both gemm rows show the accurate arm passing at 1e-4, the inversion is a conv/convT
phenomenon and §4.5's consequence statement is narrowed to those families.
Q4 GEMM_PROCEDURE: rho(ref_A vs ref_B) at 1e-4 on the repaired rows. Prediction >= 10x (s126 saw 1413x/124x on the
COMP rows and 0.0 on conv). Kill: ratio <= 2x on both rows => gemm's procedure sensitivity is not reproducible and the
Q4 statement is descriptive of the two COMP rows only.
Q5 TIMING (no timing claim beyond medians): speed attached to every arm so the matrix carries cost, as M1 requires.

## Declared non-claims
One draw per row (seed 0), so a row is a draw, not a rate; two repaired rows are both pure matmul, so gemm coverage
here is a 2-row probe, not a stratum. Timing medians are single-run, no interleaved A/B, no clock lock.
