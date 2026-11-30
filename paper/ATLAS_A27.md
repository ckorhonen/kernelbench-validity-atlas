# ATLAS_A27 — conv-family flag-probe grid (s139): the collapse is not gemm-specific, the declaration→realization map is

Prereg: `lab/s139_conv_grid.py` docstring, committed at 8122b4f before the run. Artifacts:
`results/s139_conv_grid.jsonl` (72 cells, 6 task-draws), `results/s139_summary.json`,
`results/s139_analysis.json`. Analysis script `lab/s139_analysis.py` (CPU, recomputes every number below).

## What was asked

s137 measured, on three gemm tasks, that 12 nominal settings (cudnn tf32 × matmul tf32 × precision) collapse
to 2 bit-identity clusters with an identical partition on all six task-draws, both booleans inert at every
precision, and the split following the precision setting. Its predeclared family test: run the same grid on a
conv tuple where the cudnn flag is not inert, kill `>=4 clusters on >=2 tasks` => the collapse is gemm-specific
and the certificate key must be family-scoped.

## Measured

Three conv tuples (L1/66 conv_standard_3D asymmetric, L1/62 conv_standard_2D square input asymmetric kernel,
L1/67 conv_standard_1D), 2 s110 draws each, 12 nominal settings, chunked fp64 anchor per draw.

- **2 bit-identity clusters on 6/6 task-draws**, sizes 6/6. Frozen branch `BRANCH_CONV_SPACE_COLLAPSED`;
  the kill did not fire.
- **The partition is reproduced exactly by `cudnn.allow_tf32` on 6/6** task-draws. `matmul.allow_tf32`
  reproduces it 0/6 and the precision setting 0/6 — the inverse of s137's gemm result.
- TF32 realization: rho at 1e-4 = 4.839/4.978 (L1/66), 4.677/4.609 (L1/62), 4.782/5.506 (L1/67), frac
  0.156/0.206/0.152/0.178/0.192/0.179. FP32_SIMT realization: rho 0.0082/0.0082/0.0188/0.0206/0.0065/0.0074,
  frac exactly 0.0. Separation 587/609/249/224/732/747x.
- Both realizations are admissible at the benchmark's shipped 1e-2 gate (rho 0.046-0.055, frac 0).
- Engine class separates the clusters on 6/6 task-draws (TF32_TENSOROP or, on L1/66, an elementwise top-1
  labelled OTHER, versus FP32_SIMT); no two cells in different clusters share a class label.

## The finding

The collapse count is family-independent (2 in both families), so the certificate key "measured realization"
holds across gemm and conv and the family-scoped kill did not fire. What *is* family-specific is the
declaration→realization map: on gemm the precision setting selects the realization and both booleans are
inert (s137); on conv the cudnn tf32 flag selects it and precision plus the matmul flag are inert. The
practical consequence is that a declaration block cannot be trusted as a key in either family, and the
engine-class observation is a sufficient separator on this population (6/6) — which matters because it is
cheap to record per task, unlike a per-draw bit hash.

The second consequence is a guard-band statement. The shipped default (cudnn tf32 on) sits in the TF32
cluster on all three tuples, i.e. the reference's own deviation is 4.6-5.5x the 1e-4 tolerance with
15-21% of elements over it, while the alternative realization is clean at 0.0065-0.021. The 1e-4 gate
therefore has no decision power on these tuples unless the reference's realization is declared; at 1e-2
it does.

## Limits (declared before the run)

Three conv tuples, one arch (GB10 sm_120), two draws; conv only; bit identity by sha256 of raw fp32 bytes
rather than `torch.equal` on retained tensors (memory), collision probability negligible; the top-1
profiler label is a dominance observation, not a dispatch record, and L1/66's top-1 is an elementwise
kernel. Extent-keyed dispatch (s117b) is not tested here: each task was probed at its own shape only.
