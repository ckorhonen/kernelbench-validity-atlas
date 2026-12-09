# ATLAS_A58 — matched-K mechanism separation: the conv-vs-gemm rate gap is a reference-path fact, not accumulation length

Date: 2026-12-08. Leg: s210 (prereg in script docstring, commit c959d58 frozen before run). GPU spark GB10,
2.4 s wall, 32 rows + engine passes, GPU idle, no service touched.

## Result

Four cells, one declared flag configuration (cudnn tf32 on, matmul tf32 off, benchmark off, deterministic off,
seeds 1234+d), 8 draws each, chunked-free in-process fp64 anchor (small tensors, no OOM).

| cell | family | K | exceed draws | Wilson | rho median | top kernel |
|---|---|---|---|---|---|---|
| C1 | conv (C_in 64, 3x3, out 32x32) | 576 | 8/8 | [0.676, 1.0] | 4.044 | cudnn nchwToNhwc transform (tf32 fprop beneath) |
| C0 | conv (C_in 32, 3x3) | 288 | 8/8 | [0.676, 1.0] | 3.601 | cutlass_tensorop_s1688fprop_optimized_tf32_64x64_32x5_nhwc |
| G1 | gemm (M=N=1024) | 576 | 0/8 | [0.0, 0.324] | 0.737 | cutlass_80_tensorop_s1688gemm_64x64_16x6_nn_align4 |
| G2 | gemm (M=N=1024) | 8192 | 0/8 | [0.0, 0.324] | 0.383 | cutlass_80_tensorop_s1688gemm_128x256_16x3_nn_align4 |

Controls: K1 A0 repeat bit-identical 32/32; K2 fp64 anchor deterministic 32/32.

## Frozen verdict

BRANCH_A_REFERENCE_DEPTH_C_DROPPED. At MATCHED accumulation length (K=576) conv exceeds 8/8 and gemm 0/8, so
hypothesis C (accumulation length owns the gap) is dropped by count, the same way B (nhwc layout stage) was
dropped in s209. Depth is inert inside both families (conv 288 vs 576 both 8/8; gemm 576 vs 8192 both 0/8), so
"depth" here is not a length but the arithmetic path the reference realizes.

## Scope and non-claims

One shape per family, 8 draws, one configuration, one arch. Rates are draw-population rates at fixed shapes,
not shape-population rates. Timing not measured. The conv cell's top kernel at C1 is the layout transform, so
the arithmetic kernel beneath it is named but not isolated — the mechanism statement is "conv references take
a transform-plus-tf32-fprop path whose rounding tree sits far from the fp64 anchor", which the rho medians
(4.04 vs 0.38-0.74) support but do not decompose.

## What is owed

A second shape per family under the same matched-K design, so the mechanism is stated over shapes and not one
point; the s205 fold-in prose pass; reseed replication T1/T3 (fifteenth deferral, stated in limitations).
