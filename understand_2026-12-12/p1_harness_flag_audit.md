# P1 harness flag audit — rev 423217d (2026-12-12)

Read from `KernelBench/src/kernelbench/eval.py` at rev 423217d, before any GPU leg.

## What the harness actually does with the reference

- `eval_kernel_against_ref` (L394) takes `seed_num=42`, `num_correct_trials=1` default, `precision=float32`.
- The reference model is constructed under `set_seed(seed_num)` (L487–492), moved to device and cast to
  `precision` (L563–564). **No cudnn flag is set anywhere in eval.py.** Grep for
  `cudnn|deterministic|benchmark|tf32|allow_tf32|set_float32` returns only docstring/comment hits (L88,
  L750) and Triton's own `get_empty_cache_for_benchmark` in timing.py.
- So the run inherits **whatever the process default is**: `torch.backends.cudnn.deterministic` and
  `torch.backends.cudnn.benchmark` are at their library defaults (False/False in torch 2.14 unless a user
  sets them), and `torch.backends.cuda.matmul.allow_tf32` / `cudnn.allow_tf32` are at library defaults
  (True for cudnn on Ampere+, False for matmul in recent torch). **The harness never declares these**, which
  is the same undeclared-flag finding as post 13, now confirmed at source level rather than inferred.
- Correctness (L727 `run_and_check_correctness`) calls the reference once per trial (`output = model(*inputs)`
  L777) and compares to the candidate with `torch.allclose(output, output_new, atol=tol, rtol=tol)` at L804,
  where `output` is the reference (first arg). **The argument order is inert.** On torch 2.14.1+cu130
  `torch.allclose` is symmetric in its first two positional arguments: the boundary sits at
  `rtol*max(|a|,|b|)` regardless of which operand is passed first (`lab/s240_allclose_symmetry.py`,
  `results/s240_allclose_symmetry.json`, 12/12 symmetric including rows where one operand is 100x the
  other; bisected boundary 1.0005e-4 at ref=1e4). So the tolerance is *max-magnitude-scaled*, not
  reference-scaled, and the earlier reading here ("rtol scales by the reference, the opposite of sylve")
  is RETRACTED. sylve_recursions' correction is right in effect — when the reference is the larger
  magnitude the two scalings coincide — and the mechanism sentence is what differs.
- Seeds: `num_correct_trials` seeds are derived deterministically from `seed_num` (L750–754), so input draws
  are seed-indexed and enumerable, not random per run. That is what made s228/s229 reproducible.

## Consequence for the exploration plan

1. **The engine is NOT pinned.** With `benchmark=False` and `deterministic=False` at defaults, cuDNN's
   heuristic engine choice is free to vary with workspace availability and with any autotune state that
   leaked in, and TF32 is live by default on the cudnn path. So the reference realization is a genuine draw
   in the harness as shipped — the pair-stability matrix is not a degenerate construction by default.
2. **The candidate side is also a draw** for torch.compile'd candidates (Inductor autotunes per shape), but
   the benchmark's own correctness path does not compile the candidate; the leaderboard's compiled candidates
   do. The matrix must report which side was compiled.
3. Because no flag is declared, the honest statement is: **the harness's reference realization is
   underspecified at source level**, which is a stronger and more citable claim than my earlier
   "undeclared flag" inference from measured rows. This is the first artifact of the new lane.

## Policy adopted from the reflection

Before any GPU leg, read the harness source for every flag the leg depends on. This was skipped for s229
(the fp64 anchor's non-reproducibility was discovered after 204 processes) and it cost a tick.
