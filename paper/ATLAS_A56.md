# ATLAS_A56 — dispatch-keyed recomputation: the cell grammar is a family x precision statement, not a realized-kernel one

Date 2026-12-08. Produced by s208 / s208b / s208c (all CPU, committed rows; preregs frozen in docstrings,
commits dcc1538 / s208b / s208c precede each run). Results: `lab/results/s208_dispatch_key.json`,
`s208b_key_concentration.json`, `s208c_within_cell.json`.

## What was asked

s207's held-out pass was drawn from the gemm|TF32 cell but the gemm task dispatched FP32 SIMT, so the pass
was across engine classes and 27-29 rows are composites whose recorded class names the arithmetic stage
while a fused elementwise/norm kernel takes the top wall time. The reflection committed to a test: is the
cell really realized dispatch identity (kernel name, tile, alignment) rather than arithmetic class?

## s208 — the between-model comparison (reproduces s206 exactly)

Tie-out first: recomputing s206's decomposition from the committed profiler rows gives eta^2
0.7360020361940327 on 186 rows over 20 cells, identical to the shipped s206 artifact to 1e-6 (L2 pass).

Dispatch key derivation (frozen): highest-us arithmetic-stage kernel if present, else top-time kernel;
key = family | algorithm token | tile token | precision token. 186 rows, 26 keys, 19 with n>=2.

- Dispatch key eta^2 0.598, BIC 669.3 (26 params).
- Recorded cell eta^2 0.736, BIC 559.7 (20 params).
- Joint (cell x key) eta^2 0.848, BIC 577.3 (43 params).
- Key purity 0.654 (17 of 26 keys nested in one cell, 9 cross cells).
- Verdict CELL_DOMINATES.

## s208b — why that verdict needed a second leg

A dispatch key that refines a cell cannot fit worse than the cell; the 9 cross-cell keys mean the key is
not a pure refinement, so the comparison is between two different partitions. My predeclared singleton
test was degenerate: only 7 singleton-key rows over 6 groups, so the eta^2 was not meaningful. Verdict
UNDETERMINED, recorded as a defect (D1). What the leg did establish: the dispatch key is not a coarsening
of the cell, and within cells the key entropy is high (gemm|TF32 0.83 normalised, conv|TF32 0.80,
conv_transpose|TF32 0.64 over 4 keys), i.e. realized dispatch identity varies WITHIN a cell.

## s208c — the decisive within-cell test

Row-weighted eta^2 of log10 rho on the dispatch key inside cells with n>=8 is 0.195.

- gemm|TF32 (45 rows, 5 keys with n>=2): eta^2 0.143; best verdict split 4 rows, 1 exceed, Fisher p 0.089.
- conv|TF32 (26 rows, 5 keys): eta^2 0.286; the strongest-effect cell splits 13/13 exceed vs 10/13, p 0.110.
- conv_transpose|TF32 (30 rows): eta^2 0.057; conv_transpose|FP32_SIMT (10 rows, one key with n>=2): 0.406,
  which is a shape effect inside a key, not a dispatch effect.
- reduction|OTHER is the only cell with key eta^2 >= 0.5 (0.536, 8 rows) and it is n=8 - not a load-bearing
  cell for the grammar.
- D4: every row labelled TF32_TENSOROP realized a TF32 kernel (0 mismatches), so the label is a realized
  configuration, not a declared one.

Frozen verdict WITHIN_SHAPE. The s207 pass therefore stands as a family-level low rate for gemm, and the
cell grammar is stated on (family, realized precision), with dispatch identity as a within-cell coordinate
that does not separate verdicts at this population size.

## The mechanism now open

conv|TF32 exceeds at 23/26 = 0.885 while gemm|TF32 exceeds at 1/46 = 0.022 at the same precision and the
same engine class, with dispatch identity invariant inside both cells. Three competing explanations, to be
separated next round by counting reduction stages / accumulation length from the stored profiler strings
and the task sources BEFORE measuring two fresh conv tuples at matched K:

- A reference arithmetic depth (rounding-tree length differs from the fp64 anchor);
- B layout path (52/55 census references dispatch nchw->nhwc first, an elementwise stage);
- C accumulation length (gemm's fused fp32 accumulation is identical in both arms, conv's tiling is not).

## Scope and non-claims

CPU-only; no timing claim moves. The cell grammar is a claim about the 186-row map population at the
recorded flag configuration, with Wilson intervals from s206 L4. The composite definition is mine (top-time
kernel not in the arithmetic family) and the count moved from s206's 27 to 29 because the s208 derivation
selects the arithmetic pick by us and the s206 v4 rule by a different pool ordering; the difference is two
rows and is stated rather than reconciled.
