# ATLAS_A55 — held-out cell prediction: the grammar transfers to fresh tasks, and the cell key it uses is the open question

Date 2026-12-08. Artifacts: lab/s207_heldout_cell.py (prereg in docstring, commit 11ed31e frozen pre-run),
lab/results/s207_heldout_cell.jsonl (16 rows), lab/results/s207_heldout_cell_summary.json. GPU spark GB10,
25.8 s, 8 fresh draws per task, one declared flag configuration (cudnn tf32 on, matmul tf32 off), in-process
fp64 anchor, evaluator-exact candidate-scaled threshold. No service touched.

## Frozen prediction (registered before measurement, from the s206 cell table only)

- H1 conv cell: predicted reference admission rate 23/26 = 0.885, Wilson [0.710, 0.960]; pass if >=6/8 draws
  exceed and the measured rate lies inside the interval.
- H2 gemm cell: predicted 1/46 = 0.0217, Wilson [0.004, 0.113]; pass if <=2/8 draws exceed and inside.
- H3 inheritance: the fp64-then-cast arm (alpha~0) inherits the conv reference's failing set at overlap >=0.99.
- Kill: rate outside the predicted interval on the conv cell, or overlap <0.99 there.

## Measured

- H1 (level-1 task 62, conv_standard_2D asymmetric kernel, not used in s174/s179): 8/8 draws exceed at 1e-4,
  rate 1.0, Wilson [0.676, 1.0]; ref_frac_over 0.161-0.232, rho_max 4.46-5.72; engine identical on all 8
  draws (sm80_xmma_fprop_implicit_gemm ... tf32f32 ... tilesize128x16x32 ... aligna4_alignc4, cuDNN).
- H2 (level-1 task 13, Matmul_for_symmetric_matrices): 0/8 exceed, rho_max 0.045-0.049; engine
  cutlass_80_simt_sgemm_128x128_8x4_nn_align1 (FP32 SIMT, not tensorop) on all 8 draws.
- H3: a2_tail_overlap 0.99995-1.000 on 8/8 conv draws (alpha 1e-4), 8/8 inherit the failing verdict;
  gemm clean everywhere, A2 alpha 0.032 and no failures.
- Controls K1 (A0 repeat bit-identical) and K2 (fp64 anchor deterministic) hold on all 16 rows.

Verdicts as frozen: H1_INTERVAL true, H1_COUNT true, H1_CELL_PREDICTS true; H2_INTERVAL true, H2_COUNT true,
H2_CELL_PREDICTS true; H3_INHERITS true; KILL_GRAMMAR_NARROWS false.

## Reading, with the scope it must carry

A fresh conv task under one declared configuration landed inside the cell's predicted interval on 8/8 draws and
a fresh gemm task landed at 0/8, so the cell grammar transfers to tasks it was not fitted on, and the
reference-conditional verdict relation (s174/s179) replicates on a task neither of those used at overlap 0.99995.

Two scope conditions, both measured here rather than assumed. First, H2's task dispatched FP32 SIMT, not the
TF32 tensorop class s206's gemm cell was measured on: the prediction still held, but that is a prediction across
engine classes, and it should be read as "the gemm family's rate is low in both classes we have seen", not as
"the TF32 gemm cell predicted a SIMT task". Second, H1's 8 draws are 8 input/weight draws at ONE shape, so the
interval is a draw-population interval, not a shape-population one; s206's within-cell variance already covers
the shape axis and this leg does not add to it.

## The question the result opens

The prediction was made from a cell keyed by (op family, engine class). H2 held while the engine class differed
from the key's, which is evidence that the key is not doing the work alone. s206 already recorded 27 composite
rows whose stored class names the arithmetic stage while the top-time kernel is a fused elementwise stage; if
the real cell is realized dispatch identity (kernel name, tile, alignment), then the grammar is a statement about
dispatch and the arithmetic-class column is a proxy. That recomputation is CPU-only on committed profiler
strings and is the next leg.

Defects recorded, not repaired: D1 the prereg's H2 kill clause says "<=2/8" while the interval test would have
admitted up to 3/8 as inside [0, 0.324]; the measured 0/8 satisfies both, so the clause was never decisive, but
the two tests were not the same test. D2 engine_name() returns the first three kernels sorted alphabetically, so
"engine identical" above is checked on the set, not on the top-time kernel; the top-time kernel is recorded in
the jsonl only as a member of that set.
