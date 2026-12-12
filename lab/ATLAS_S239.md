# ATLAS_S239 — engine alternation at n=8 on the strict stratum (D18)

Verdict fired by the frozen rule: **ENGINE_DRAW_NO_BIT_PROPAGATION**. 48/48 rows ok, 0 instrument failures,
kill clause not fired.

## Measured
T1 (L2/34, `34_ConvTranspose3d_LayerNorm_GELU_Scaling.py`), compiled arm, 8 fresh processes: the compute
engine split 4/4 between `sm80_xmma_dgrad_implicit_gemm_indexed_*_nhwckrsc_nhwc_tilesize128x128x16_*_strided_execute_kernel__5x_cudnn`
and `triton_per_fused_convolution_gelu_mul_native_layer_norm_0`, share ~0.31 each. Output hash identical in
all 8. Reference arm: one engine in 8/8, share ~0.132, hash identical 8/8.

T2 (`68_conv_transposed_3D__square_input__asymmetric_kernel.py`) and T3
(`79_conv_transposed_1D_asymmetric_input_square_kernel___padded____strided____dilated__.py`): single engine
in 16/16 each, single hash. T2/T3 are conv_transposed tasks, so the dgrad engine key is correct there — my
prereg labelled T2 "gemm_flag_inert_control", which is wrong and is recorded as a declaration slip, not repaired.

## What this establishes
s236's 6-call observation reproduces at n=8 with a clean 4/4 split: engine selection on the compiled arm of T1
is a genuine draw at fixed shape, seed, flags and torch build, and it does NOT reach output bits on this task.
So the compiled side carries realization variance in dispatch while the realized value is stable here.

This is the mechanism the four failed magnitude keys lacked: magnitude can only be draw-conditioned where the
draw moves the realized value, and T1 is a measured case where it does not. The draw hypothesis survives as a
mechanism but loses its simplest form (engine draw => magnitude draw); the link must be measured per task, not
assumed from the engine label.

## Scope and non-claims
One arch, one torch build (2.14.1+cu130), fp32, N=8, three tasks, compiled arm = torch.compile of the
reference model. Engine stability on T2/T3 at n=8 does not establish population stability; T1 alone supplies
the draw. No timing claim.

## Instrument notes
The s226 compute-filter convention held (raw argmax was a plumbing kernel in 24 of 48 rows — verified by
recomputation from the row files, s239_verify.py; the filtered key named a real compute engine in all 48,
NONE count 0). K3 tie-out: s236's T1/C engine set was exactly the two
names observed here, so the alternation is the same phenomenon at higher n, not a new one.
