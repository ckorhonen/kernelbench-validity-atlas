# ATLAS_S236 — the two-sided reproducibility leg: the frozen rule fired PAIR_STABLE, but the engine key moved inside the compiled arm

Prereg sha: see `results/s236_two_sided_repro_summary.json` (`prereg_sha`). Prereg committed at 3439b15
BEFORE the runner existed. GPU leg on spark from `~/kb-lab`, 36 fresh processes, 0 failures, no service
touched. Artifacts: `results/s236_two_sided_repro.jsonl` (36 rows), `s236_two_sided_repro_summary.json`,
`s236_rows/` (36 per-call files), `s236_run.txt`.

## Verdict as the frozen rule wrote it

PAIR_STABLE — `ref_draw` false, `cand_draw` false, 36/36 rows ok, 0 instrument failures. On the three
declared tasks (T1 L2/34 reference-side positive, T2 L1/68 gemm flag-inert control, T3 L1/79 negative
control), the reference call produced one bit-identical output hash across 3 same-process repeats and 3
fresh processes, and the torch.compile'd model produced one hash across its 3+3. Outputs finite everywhere.

## What the frozen rule could not see, and is recorded rather than repaired

The engine key is NOT stable inside the compiled arm on T1. Over six C1/C2 calls the argmax compute kernel
alternated between `triton_per_fused_convolution_gelu_mul_native_layer_norm_0` (share ~0.31) and
`sm80_xmma_dgrad_implicit_gemm_indexed_*` (~0.31), 3 triton / 3 cudnn. The output hash was identical across
all six regardless. So the compiled candidate resolves to different compute kernels across runs and still
returns bit-identical results — the fused Triton path and the cuDNN dgrad path agree bit-for-bit on this
task. That is a real observation: engine selection is a draw on the compiled side, but on these three tasks
it does not propagate to the output bits.

This means the prereg's `cand_draw` definition (output-hash distinctness) answered a narrower question than
"is the candidate realization a draw". By the engine criterion, `cand_draw` would be true on T1. I am
recording both readings and not redefining the verdict post hoc.

## Tie-outs and controls

- K1 identity: every row carries the task sha256 and the resolved (level,pid); 36/36 ok, 0 IDENTITY_MISMATCH.
- K2 engine key per call: recorded for all 36; distinct engine sets per (task, arm) are in the summary's
  `arm_table`. Reference arms R1/R2 are engine-stable on all three tasks; T1 C1/C2 are not.
- K3 declared draw: identical inputs across arms (weights seed 1234, the task's own `get_inputs`), so no
  observed bit difference can be input-driven.
- Harness flags recorded per row from the live process: `cudnn.benchmark False`, `cudnn.deterministic False`,
  `cudnn.allow_tf32 True`, `matmul.allow_tf32 False`, torch 2.14.1+cu130, cuDNN 92400. This is the library
  default, confirming P1's source reading that `eval.py` sets no flag.
- Predicate direction (D20, s240): `eval.py` L804 passes the reference first, but the order is inert. On this
  build `torch.allclose` is symmetric in its first two arguments and the boundary is `rtol*max(|a|,|b|)`
  (`results/s240_allclose_symmetry.json`, 12/12 symmetric, bisected boundary 1.0005e-4 at ref=1e4). The
  "reference-scaled" reading stated in the P1 audit is retracted; nothing in this leg's verdict depended on it.

## Reading

The construction's collapse condition fired as declared: on three tasks neither side's output is a draw, so
the pair-stability matrix is degenerate here and the construction reduces toward input sampling on this
sample. But the collapse is informative rather than empty, because it separates two things the framing
merged — *realization* variance (engine selection, which demonstrably moves on the compiled side) and
*output* variance (which was zero on all 36 calls). The reference side is both engine-stable and
output-stable at fixed shape on these tasks, which is a positive fact nobody has stated: FP32 cuDNN
reference paths on GB10 are bit-reproducible across fresh processes, unlike the fp64 dgrad path s229 K2
measured.

## Non-claims

3 tasks, one arch, one torch build, one dtype; torch.compile here compiles the *reference* model, not the
benchmark's own candidate path (which does not compile); a stable pair on three tasks does not prove
population stability; the engine alternation on T1/C is n=6 and is not a mechanism claim; timing not claimed.
