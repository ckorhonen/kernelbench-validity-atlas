# ATLAS_S226 — fresh-process 16-redispatch leg: the draw is unstable, the engine is not

Status: measured 2026-12-10 ~16:4x EST on spark (GB10 sm_120, torch 2.14.1+cu130). Prereg commit 230789c
(docstring frozen pre-run). Artifacts: `lab/results/s226_redispatch.jsonl` (48 rows),
`s226_redispatch_summary.json`, `s226_compute_key_audit.json`. Script `lab/s226_redispatch.py`, run on spark
from `~/kb-lab`; 48 of 48 draws produced a finite rho, 0 instrument failures.

## Question

s224 grouped 17 census rows under one dgrad instance with a 16.8x rho span; s225 killed depth and extent as
explanations (NOISE_INSIDE_ONE_DISPATCH, R2 0.121, residual reduction 6.2% vs a 20% bar). Two readings survived:
(A) dispatch noise — the reference is run-dependent, so per-task rho is a draw property; (B) unnamed structure —
the draw is stable and something else owns the span. This leg discriminates them at the three cells s214 found
sharing ONE cutlass tf32 fprop instance, using 16 FRESH-PROCESS draws per cell (no in-process handle reuse),
rho defined exactly as s212, flags identical to s210/s211/s212.

## Result (frozen rule fired DISPATCH_UNSTABLE_DRAW)

W = max within-cell fresh-process spread = 1.582 (R-C1ps211), above the 1.17x bar.

| cell | K | rho min | median | max | spread | median/s212 | exceed |
|---|---|---|---|---|---|---|---|
| R-C1s210 | 576 | 6.783 | 7.461 | 9.158 | 1.350 | 0.976 | 16/16 |
| R-C0s210 | 288 | 6.566 | 6.852 | 8.053 | 1.226 | 0.965 | 16/16 |
| R-C1ps211 | 576 | 5.667 | 6.247 | 8.967 | 1.582 | 0.982 | 16/16 |

Reading: the same shape, same seed, same flags, re-dispatched in fresh processes, moves rho by 1.23x-1.58x within
a single cell. That is a real within-instance interval and it is the same order as the 1.17x cross-cell agreement
bar s214 used — which means the census's per-task rho cannot be quoted as a point value, and reading (A) stands
at the three cells measured here. The medians tie out to s212 at 0.965-0.982 (K4 diagnostic: s212's 4 in-process
draws sit inside this distribution), so the earlier numbers were not wrong, only over-precise.

## The engine is stable; the kill was an artifact

The prereg's KILL_ENGINE_UNSTABLE fired True, and it is an INSTRUMENT artifact, recorded as such rather than
reported as a finding. The frozen rule keys on the argmax kernel by device-time share; in a fresh process the
layout kernel `cudnn::engines_precompiled::nchwToNhwcKernel` is often the single largest device-time consumer
(16/16 draws in R-C1s210, 15/16 in R-C1ps211, 7/16 in R-C0s210) because the process pays for the first
NCHW->NHWC conversion. The compute-kernel audit (`s226_compute_key_audit.json`) shows the opposite of instability:
all 48 draws in all three cells resolve to the SAME compute instance,
`cutlass_tensorop_s1688fprop_optimized_tf32_64x64_32x5_nhwc_align4`, with compute share 0.33-0.56. So instance
identity is stable at fresh-process granularity; what varies is the magnitude, and the argmax-of-all-kernels
criterion is not the right key when plumbing dominates device time.

K1 (a0 bit-identical repeat) True in 48/48; K2 (fp64 anchor determinism) True in 48/48; K3 (same seed, second
fresh process) bit-identical by rho in all three cells (delta 0.0). So the spread is NOT seed noise — it is
dispatch-path or run-order noise at fixed inputs, which is a stronger statement than "different random weights
give different errors."

## Consequence for the column (the tick's shippable finding)

1. Instance annotation stays a grouping device, and it is now measured to be STABLE at fresh-process granularity
   for these three cells — this partially repairs s224's "divergent" reading at the one level it could test.
2. Per-task rho must ship with a draw interval, not a point. The measured interval here is 1.23x-1.58x, which is
   wide enough to explain part of the 16.8x dgrad span but not all of it: 16.8x / 1.58 = 10.6x still unexplained.
   So reading (B) is not eliminated — it is narrowed. The remaining structural question is now "what accounts for
   the residual 10x inside one instance," and s225 already removed depth and extent from the candidate list.
3. s214's band claim is restated: cross-cell agreement at 1.5x sits INSIDE the draw interval at 1.23x-1.58x, so
   "cells agree within 1.5x" was never a discriminating statement — it is compatible with a single cell drifting
   by 1.58x on its own.

## Non-claims

Three cells, one arch, one flag configuration, one torch build. rho is measured against an fp64 anchor on the
same inputs, so the numbers are arithmetic-error statements, not timing. The profiler's device-time share is used
only to name the instance; no performance claim is made. The engine-instability kill is reported as an instrument
artifact, not as a mechanism.

## Open

The residual ~10.6x unexplained span inside one instance after removing the draw interval, depth (s225) and
extent (s225) is the next boundary object. A candidate not yet tested: launch-order / allocator state dependence
of the cudnn workspace (testable by fixing the allocation order across draws or by pre-warming the layout kernel
before the measured call).
