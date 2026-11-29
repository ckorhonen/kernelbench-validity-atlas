# s130 prereg — M3 tolerance-aware admissibility: the cost of the accurate arm on gemm rows

Frozen before any s130 execution. Committed together with lab/s130_m3_timing.py, before the GPU leg.

## Question

The s129 cards give every task a deviation at both gates under both procedures, but no cost. M3 asks
what the accurate procedure costs in time on the rows where it is the difference between a pass and a
fail: the 27 gemm rows whose strict-gate frac is 0 under the accurate arm (matmul tf32 off) and > 0
under the shipped procedure (matmul tf32 on). This is the leg that turns "the reference fails its own
gate" into "and the accurate arm is the one that passes, at this measured cost".

## Frozen rows (4, from the 27; chosen for magnitude spread and fusion depth)

- L1/7  Matmul with small K dimension (total 1.07e9, B frac 0.0145, B rho 2.56)
- L1/14 Matmul for upper triangular matrices (1.68e7, B frac 0.00144, B rho 2.97)
- L2/39 Gemm_Scale_BatchNorm (6.71e7, B frac 0.109, B rho 11.32)
- L2/62 Matmul_GroupNorm_LeakyReLU_Sum (8.39e6, B frac 0.322, B rho 37.15)

No substitutions. A row that fails to build is recorded as an instrument failure and the row count is
reported as measured, not silently replaced.

## Frozen arms

- `ref_B` = reference Model, flags (matmul_tf32 True, cudnn_tf32 True) — the shipped procedure (s107/s110).
- `ref_A` = reference Model, flags (matmul_tf32 False, cudnn_tf32 False) — the accurate procedure.
- `compile_B` = torch.compile(Model, dynamic=False) under (True, True).
- `compile_off` = torch.compile(Model, dynamic=False) under (False, False).

`ref_A` is defined with both flags off (s126 used (False, True); on gemm rows the cudnn flag is inert
and this leg measures that as a control, K0 below).

## Frozen protocol

- Draw: kb_draw.build(level, pid, seed=0, protocol="s110") — the same draw protocol as s110/s129, so the
  tie-out to the cards is a same-draw comparison.
- Timing: CUDA events around each call, 3 untimed warmups per arm, then 9 interleaved blocks. In each
  block the four arms run in a fresh random permutation (numpy default_rng(130)) and every timed call is
  preceded by an L2 flush (zero_() of a 128 MB float32 buffer; device L2 = 25.2 MB). Reported per arm:
  median, min, IQR, CV, and first-4 vs last-5 block medians.
- Clocks: nvidia-smi clocks.sm/power/temp sampled before and after; clock locking attempted with
  `nvidia-smi -lgc` and its outcome recorded (GB10 may refuse). If unlocked, drift is reported, not corrected.
- Correctness: each arm's output scored against a streamed fp64 anchor (kb_draw.anchor_rho_stream,
  chunk 16) at gates 1e-4 and 1e-2. Admissible = rho_ew <= 1 at that gate.
- K0 control: ref_A(False,False) vs ref_A(False,True) bit-identity on each row (predicted identical on gemm).
- K1 control: ref_B repeat bit-identity (2 calls) per row.
- K3 tie-out: recomputed ref_B frac/rho at both gates vs the s129 card values; pass if relative <= 1e-6.

## Frozen clauses and predictions

Q1 COST_OF_ACCURACY: median(ref_A)/median(ref_B) per row. Predicted > 1.0 on all four rows, band
1.15-3.0. Falsifier: if the ratio is < 1.0 on >= 2 rows, branch ACCURACY_FREE (the accurate arm is not
paying time on gemm; the card's cost column would then be a no-op and is reported as such).

Q2 ADMISSIBILITY: predicted ref_A admissible 4/4 at 1e-4 (cards: frac 0, rho <= 1e-4) and ref_B
inadmissible 4/4 (cards: frac > 0). Any row where A is inadmissible is reported as a contradiction with
the card and investigated, not smoothed.

Q3 COMPILE: predicted compile_off slower than compile_B on >= 3/4 rows, and predicted the s126/s127
inversion replicates on gemm: compile_B inadmissible at 1e-4 and compile_off admissible on the rows where
the compile pair is separable. If compile_off is admissible on < 2 rows, the inversion is compile-side
absent and stated as such.

Q4 VARIANCE: predicted CV < 0.15 within arm on all rows and first-half/last-half median ratio in
[0.85, 1.15]. A row outside either band is flagged, not dropped.

Q5 COST COLUMN: the four cards gain `cost_of_accuracy` = (median ref_A / median ref_B, IQR ratio) and
`compile_cost` = (median compile_off / median compile_B). Computed only where Q1/Q3 ran; no extrapolation
to the other 187 cards (declared).

## Kill / doubt

- Q1 falsifier as above (ACCURACY_FREE).
- If Q2 tie-out fails on any row, the timing leg's correctness scoring is suspect: report the tie-out
  mismatch as the finding and do not ship the cost column until it is explained.
- If free GPU memory forces an arm to be dropped, the arm count is declared (measured n), not padded.
