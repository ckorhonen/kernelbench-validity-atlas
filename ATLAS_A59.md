# ATLAS_A59 — s211 second-shape replication of the matched-K path separation

**Prereg** `lab/s211_second_shape_replication.py`, commit 4ea2a74 frozen before execution (prereg_sha
a79462ff967d2a2f88fba97bbd1a0f671b51a7e9c203720af3beb65e2f760068). Spark GB10 sm_120, 6.2 s wall, 32 rows.
Flags: cudnn tf32 on, matmul tf32 off, benchmark off, deterministic off, seeds 4321+d. K5 shape-novelty
assertion passed against s210's tuples (both families fresh). K1/K2 controls 32/32 clean.

## Measured (draw-population rates, 8 draws/cell)

| cell | shape | K | exceed | rate | Wilson | rho median | top engine |
|---|---|---|---|---|---|---|---|
| C1p | conv 64→32 k3 16x16 B4 | 576 | 8/8 | 1.00 | [0.676, 1.0] | 3.472 | cutlass 5x_cudnn tf32 fprop / nchwToNhwc (order unstable) |
| C0p | conv 32→32 k3 16x16 B4 | 288 | 0/8 | 0.00 | [0.0, 0.324] | 0.025 | **magma_sgemmEx_kernel + winogradForwardData4x4** |
| G1p | gemm 512x2048x576 | 576 | 0/8 | 0.00 | [0.0, 0.324] | 0.729 | cutlass_80_tensorop_s1688gemm_64x64 |
| G2p | gemm 512x2048x8192 | 8192 | 0/8 | 0.00 | [0.0, 0.324] | 0.382 | cutlass_80_tensorop_s1688gemm_128x128 |

**Frozen verdict: INDETERMINATE_REPLICATION** (H_A2_conv_stays true, H_A2_gemm_low true, H_A2_conv_depth_inert
FALSE). Not read as a pass: the prereg's kill condition required conv depth-inertness, and it failed.

## What replicated and what did not

**Replicated.** The family-level separation reproduces at a fresh shape: conv at K=576 exceeds 8/8 with
rho median 3.47 (s210: 4.04) and gemm at K=576 is 0/8 with rho 0.729 (s210: 0.737). The gemm depth control
is also stable (K=8192 rho 0.382 vs s210 0.383). So the conv-vs-gemm admission gap is not an artifact of
s210's particular M=N=1024 / 32x32 shapes.

**Did not replicate.** Conv depth-inertness. s210's C0 (conv 32→64, k3, 32x32, B8, K=288) exceeded 8/8 at
rho 3.601 with a cutlass 5x_cudnn tf32 fprop top kernel. s211's C0p (conv 32→32, k3, 16x16, B4, K=288)
exceeded 0/8 at rho 0.025 and dispatched **magma_sgemmEx + winogradForwardData4x4** — a completely different
engine class, and one whose rounding tree sits near the fp64 anchor. So at matched K=288 the conv family
splits by shape: one geometry takes the TF32 cutlass fprop path and fails the gate, another takes the
Winograd/implicit-gemm path and passes it.

## The consequence for the lane

This is the first measured evidence that reference path is **shape-conditional inside a family**, which is
exactly what the spine hypothesis predicts: the boundary is not in raw shape space but in realized-dispatch
space. The s210 claim ("family is a proxy for path") must now be weakened to "family is a proxy for a
dispatch distribution, and the gate verdict tracks the realized dispatch, not the family label." That is a
stronger and more useful claim than s210's, but it is not yet established because the instrument cannot say
which kernel owned the time.

## Instrument defect D3 (found this tick, not repaired)

`engine_name()` sorts by summed `self_device_time_total` over the profiling window, which for a conv call
includes repeated launches of the same kernel across the whole profiler run and, for C1p, returns three
kernels whose ORDER FLIPS between draws (draw 0: cutlass, nchwToNhwc, copy; draw 2: copy, cutlass,
nchwToNhwc). The list is therefore not a top-time kernel and the ordering is not a signal — only the SET is
usable. s207's D2 repair ("top-time kernel") was implemented as `rows[:3]` on that same unstable sort, so it
repaired the alphabetical-set defect but not the top-time claim. Recorded as D3; the next instrument leg must
either take a single-launch profile or use `self_cuda_time_total` on one call, and must report the argmax
only when its margin over the runner-up exceeds a stated threshold.

## Non-claims

Two shapes per family; 8 draws each; one configuration; one arch; draw-population rates; no timing measured.
The C0p engine attribution is a SET, not a top kernel, per D3.

## Next

1. Repair the engine instrument (D3) and re-read s210/s211 conv cells with a single-launch argmax so the
   shape-conditional path claim has a real dispatch key.
2. Then the third conv geometry — chosen to straddle the two observed paths — as the discriminating leg.
