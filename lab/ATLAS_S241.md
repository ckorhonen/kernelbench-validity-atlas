# ATLAS_S241 — D21: warming and allocator pressure do not collapse T1's compiled-engine split

Prereg lab/s241_prereg.md @ 739a0c0, runner committed @ (see git log) BEFORE the first row. spark GB10,
36 fresh processes (3 arms x 12), 0 failures, 0 NONE keys, no service touched.

## Result — COIN_FLIP_UNEXPLAINED (frozen R4)
- CTRL (dummy forward on the same input): triton_per_fused_convolution_gelu_mul_native_layer_norm_0 9 / cudnn
  sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_*_tilesize128x128x16_* 3; output hash identical 12/12.
- PW (dummy forward on a disjoint batch-1 input, i.e. warmed): triton 6 / cudnn 6; hash identical 12/12.
- AL (CTRL + ~2 GiB retained allocation): triton 11 / cudnn 1; hash identical 12/12.
- All three arms mixed => neither pre-warming nor allocator pressure owns the split. s239's 4:4 at n=8 and
  CTRL's 3:9 at n=12 are consistent with one draw process at ~0.25-0.75 triton share, not with two states.

## Scope and non-claims
One task (L2/34), one shape, one arch, one torch build (2.14.1+cu130, cuDNN 92400), harness-default flags,
compiled arm only, no timing claim. The split is a property of this task under these flags until replicated.

## Instrument defects recorded, not repaired
- The runner's Clopper-Pearson interval was computed on the majority class and printed the complement
  (CTRL printed 0.0776-0.4989 for a 0.75 majority). Recomputed in the summary on the triton fraction; the
  verdict does not depend on the interval.
- The CP upper bound is conservative at n=12 by the standard construction (AL 11/12 -> upper 0.8667 < 0.9167);
  lower bounds are the operative reading.
- First launch: the ssh channel closed while the parent survived; the resumed launch recomputed 35 of 36 rows
  (rows are per-process files, so no partial row was scored).
