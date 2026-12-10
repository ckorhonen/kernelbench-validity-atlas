# s223 PREREG — second shape family for the elementwise realization knee (frozen pre-run)

Committed BEFORE lab/s223_e1_family2_boundary.py is executed. Any deviation is recorded as a defect, not silently fixed.

## Question

s222 measured a latency-to-bandwidth knee for the elementwise triad (fp32 a*x+b*y, contiguous, 5 arrays touched)
that moves with the realization arm (R1 [65536,131072], R2 [65536,131072], R3 [32768,65536]). P4 forbids adopting
that knee as a boundary from one kernel, because "realization coordinate" and "this kernel's occupancy" are
confounded. This tick measures a SECOND family at the same ladder so the two can be separated.

## Family 2 (declared before measurement)

- Kernel: strided transpose-copy, `y[j, i] = x[i, j]` on a square fp32 matrix of side S, implemented as a single
  torch elementwise permute+contiguous copy (`.t().contiguous()`), so the engine class is the ATen copy kernel, not
  a matmul or conv engine. Element count n = S^2 is what indexes the ladder, so the ladder is comparable to s221/s222
  in BYTES TOUCHED, not in matrix size.
- This family differs from family 1 in three ways that matter for the confound: access is strided rather than
  contiguous (so achieved BW has a different ceiling and a different CTA/coalescing structure), the arithmetic
  intensity is zero (pure copy, 2 arrays touched, 8 bytes per element) rather than 5 arrays with two multiplies,
  and the working set is 2D (so L2 spill geometry differs from a linear array).
- Arms identical to s221/s222: R1 default fp32, R2 tf32-off (torch.backends.cuda.matmul.allow_tf32=False, which is
  inert for a copy and is therefore a NEGATIVE CONTROL for the arm mechanism — declared, and the reason family 2
  cannot by itself confirm the arm ordering), R3 fp64-anchor (copy through float64, 16 bytes read + 8 written).

## Ladder and instrument

- n = 2^k for k = 12..27, realized as S = 2^(k/2) for even k; odd k is realized as S = 2^((k-1)/2) with the last row
  truncated, so n stays exactly 2^k and no rung is skipped. Truncation is recorded per row.
- 7 reps, 3 warm, 48 MiB L2 flush before each timed rep, CUDA events, median reported, spread reported.
- Bytes moved: R1/R2 2*n*4; R3 n*8 read + n*8 written.
- Correctness: every rung checks that the copy equals x.t() exactly (bitwise) for R1/R2 and that the fp64 round-trip
  max-abs error is 0 for R3 before timing is accepted; a failed rung is dropped and counted.

## Rule (frozen, same coded rule as s222)

knee(N) = smallest rung with achieved BW >= 0.50 * peak_bw(arm) AND >= 0.90 * BW(previous rung); reported as the
interval [previous_rung, rung]. Spill = first rung after the knee below 0.75 * peak.

## Kill clause and branch (frozen)

- Kill A (realization not a coordinate for family 2): all three arms share ONE knee interval => scope family-2
  result to "realization-insensitive copy", and the s222 family-1 branch is labeled FAMILY_SPECIFIC.
- Kill B (knee is not a family-level surface): the family-2 knee intervals are disjoint from the family-1 intervals
  at every arm => the knee does not transfer across families and no atlas boundary is adopted this tick.
- Branch otherwise: BRANCH_KNEE_IS_FAMILY_LEVEL if family-2 intervals overlap family-1 intervals for at least two
  arms; BRANCH_KNEE_IS_KERNEL_SPECIFIC if they overlap for at most one arm.

## Non-claims

One draw per cell, one arch (GB10 sm_120), no clock lock, ladder resolution only (no bisection), R2 is inert for a
copy so the arm ordering test is carried by R1 vs R3 alone in this family. Cross-family comparison is in bytes
touched, not in kernel identity; the two families are not the same work.
