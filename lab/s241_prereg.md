# s241 prereg — D21: is T1's 4/4 compiled-engine split a coin flip or allocator/launch state?
Committed BEFORE the runner exists. No threshold may change after the first row is recorded.

## Question
s239 measured, at fixed task/seed/flags/build, that the compiled arm on T1 (L2/34
34_ConvTranspose3d_LayerNorm_GELU_Scaling) splits 4/4 between
cudnn sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_*_tilesize128x128x16_*_strided_execute_kernel__5x_cudnn
and triton_per_fused_convolution_gelu_mul_native_layer_norm_0, with one identical output hash in 8/8.
D21 asks whether that split is a fair coin (uncontrolled) or a function of allocator/launch state, which
s226's pre-warm control is the existing instrument for.

## Design (frozen)
- Task: T1 only (L2/34). Compiled arm only. 12 fresh processes per arm.
- Arm PW (pre-warm): before the measured forward, one dummy forward of the same compiled model on a
  small disjoint input (batch 1) to force cuDNN/Inductor kernel selection and allocator pool growth.
- Arm CTRL: identical call sequence with the dummy forward on the SAME input (so any difference is
  warming, not data). This is the s227 control arm re-run.
- Arm AL (allocator): CTRL plus a dummy tensor allocation of ~2 GiB retained across the measured call.
- Engine key: compute-filtered argmax per s226/s239 convention (plumbing symbols dropped), plus output
  hash and full kernel list per process.
- Flags: harness defaults recorded live (cudnn.benchmark False, deterministic False, cudnn tf32 True,
  matmul tf32 False) plus driver/torch/cuDNN versions.

## Frozen rules
- R1 (split rate): report the cudnn:triton split per arm with exact binomial CI; the s239 CTRL split is
  the reference (4:4).
- R2 (kill, pre-warmed collapse): if PW's split is unanimous (12:0 or 0:12) AND CTRL reproduces 4:4,
  verdict = WARMING_OWNS_SPLIT (allocator/launch-order state owns it).
- R3 (allocator): if AL's split is unanimous while CTRL is 4:4, verdict = ALLOCATOR_OWNS_SPLIT.
- R4 (neither): if both PW and AL remain mixed, verdict = COIN_FLIP_UNEXPLAINED and the split ships as a
  declared draw with its CI, no mechanism claimed.
- R5 (instrument): every process must produce a non-NONE compute key; any NONE is an instrument failure
  and the arm is re-run once, recorded.

## Non-claims declared pre-run
One task, one shape, one arch, one build; compiled arm only; no timing claim; the split is a property of
this task under these flags until replicated.
