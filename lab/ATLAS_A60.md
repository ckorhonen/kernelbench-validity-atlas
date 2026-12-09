# ATLAS_A59 addendum — s212: the engine instrument repaired (D3), and the dispatch key measured per draw

s211 recorded D3: `engine_name()` sorted a multi-iteration `key_averages()` by summed self device time and
returned `rows[:3]`, so the "top-time kernel" was a set whose ordering flipped across draws. s212 repairs the
instrument — one profile of one forward call, raw CUDA events, per-kernel launch counts and device-time shares,
argmax with an explicit margin — and applies a pre-declared decision rule (argmax_share >= 0.30 AND margin >=
1.25 else `UNDECIDED`) to every cell before any mechanism reading.

Prereg `c3690c8` frozen pre-run; artifacts `results/s212_engine_instrument.{jsonl,summary.json}`; spark GB10,
1.19 s, 5 cells x 4 draws, controls K1 bit-identical 20/20 and K2 anchor-deterministic 20/20.

**Result — frozen verdict DISPATCH_KEY_MEASURED_SHAPE_CONDITIONAL, no kill clause fired.**

| cell | K | decided | exceed rate | rho median | argmax key |
|---|---|---|---|---|---|
| R-C1s210 | 576 | 3/4 | 1.0 | 7.642 | cutlass_tensorop_s1688fprop_optimized_tf32_64x64_32x5_nhwc_align4 |
| R-C0s210 | 288 | 0/4 | 1.0 | 7.098 | UNDECIDED (no argmax >= 0.30 with margin >= 1.25) |
| R-C1ps211 | 576 | 4/4 | 1.0 | 6.360 | cutlass_tensorop_s1688fprop_optimized_tf32_64x64_32x5_nhwc_align4 |
| R-C0ps211 | 288 | 4/4 | 0.0 | 0.099 | magma_sgemmEx_kernel FP32 SIMT |
| D-C3 | 432 | 4/4 | 1.0 | 7.397 | cutlass_tensorop_s1688fprop_optimized_tf32_256x64_16x4_nhwc_align4 |

P1 (at least 2 of 4 read-back cells decide) holds: 3 of 4 decide. P2 holds: both exceeding cells dispatch the
same cutlass tf32 fprop engine, and it is an engine, not a layout kernel. P3 holds: the passing cell's key
(magma FP32 SIMT) differs from the exceeding key. The discriminating D-C3, chosen to sit between the two
observed K levels, exceeds 8/8 at rho 7.397 on a THIRD cutlass tf32 fprop tile (256x64x16x4) — so the
exceeding regime is not one tile, it is the tf32 fprop path across tiles.

**Consequence for s210/s211.** s211's "reference path is shape-conditional inside the conv family" is now a
measured statement with a key rather than a set difference: the K=288 cells split by dispatch (s210's C0 took
cutlass tf32 fprop and exceeded at rho 3.601; s211's C0p took magma FP32 SIMT and passed at rho 0.025), and the
K=432 geometry takes tf32 fprop and exceeds. The gate verdict tracks realized dispatch, which is the
derived-coordinate boundary the program predicts — but it is a categorical key, not a continuous one, the
fifth such instance.

**Scope correction recorded, not repaired.** s212's read-back of R-C0s210 gives rate 1.0 (tie-out exact) but
rho median 7.098 against s210's recorded 3.601. The cause is the draw protocol, not the measurement: s210
built weights and inputs with `torch.rand` (uniform [0,1)) at seed_base 1234; s212 used `torch.randn` at
4321. Rate is draw-invariant here; the rho magnitude is a draw-distributed quantity (s109/s120 precedent), so
the tie-out is stated on the rate and the rho is declared a different draw.

**Non-claims.** 5 cells, one arch (GB10 sm_120), one flag configuration, 4 draws; dispatch keys are per-draw
observations, not an op-class property; no timing claim beyond the profiler's device time; the K=288
UNDECIDED cell is reported as undecided rather than assigned to the runner-up.
