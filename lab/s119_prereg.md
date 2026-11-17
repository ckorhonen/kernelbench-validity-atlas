# s119 prereg — engine class across the s115 extents (full measured column, no borrow)

Frozen before execution. GPU leg on spark (GB10 sm_120), profiler only, no timing claimed.
Commit this file together with the runner BEFORE the first row is recorded.

## Question
s117c keyed s115's ownership by an engine class measured at ONE extent per C_in (H=W=4, s117b) and
declared as its non-claim: "other extents at the same C are unmeasured". This leg removes the borrow
entirely by measuring the reference engine class on every distinct (H, W, C, CO) tuple that the 56
s115 rows actually use, and then asks two questions:

Q1 — is the reference engine class a function of C_in alone (extent-stable), or does it move with
output extent at fixed C_in?
Q2 — does the engine-keyed ownership difference (s117c: 0.739 TF32-tensorop vs 0.533 winograd, diff
0.206, z 2.91) survive when every row carries its own measured class instead of a borrowed one?

## Population
results/r1_conv_gated.jsonl (56 rows, sha256 e578e4a438659dda6b841dce50deb97877318a70ea745e12030cc245f3ef56bd),
distinct (H, W, C, CO) tuples = 38. One profile per tuple. Tie-out: the 4 tuples that s117b already
measured (H=W=4, C_in 16/32/64/256) must reproduce s117b's class, or the harness is not the same
instrument and the leg is INVALID.

## Procedure
Reference conv2d forward only (F.conv2d, padding=1, stride=1, no bias), flags exactly as s117b:
cudnn.allow_tf32 = True, cuda.matmul.allow_tf32 = False (the s71 default procedure A). Seed 0 draw
per tuple. torch.profiler CUDA activity, one warm call then one profiled call. Record EVERY CUDA
event name with self device time and its share, plus the top-1 name by self device time.

Classifier: identical engine-token rule to s117b (engine set = names containing implicit_gemm,
implicit_convolve, winograd, sgemm, cutlass, xmma; class from the highest-share engine name:
winograd -> WINOGRAD; tf32/tensorop/1688 -> TF32_TENSOROP; sgemm/simt -> FP32_SIMT; else OTHER_ENGINE).
Deliberately NO bare "cudnn" token in the engine set (s112 defect class: it pulls nhwcToNchw).
All raw event names are stored so a relabel is possible post-hoc without re-running.

## Frozen predictions
P1 (Q1): extent-stable. For each C_in with >= 3 measured extents (C_in 16, 64, 256 have 6 each), the
class is identical across H in {4, 7, 10, 14, 20, 28}.
Coded rule: if any C_in group shows >= 2 distinct classes -> BRANCH_CLASS_EXTENT_KEYED; else
BRANCH_CLASS_EXTENT_STABLE. Rationale: s117c's keying by C_in silently assumes this; s51's correction
predicts KEYED, so the two hypotheses are genuinely opposed and this is the discriminating test.

P2 (Q2): re-key s115's 540 failing q-rows by each row's own tuple class. The TF32-tensorop minus
winograd fraction among ieee failing arms must be >= 0.15 with z >= 2.0 -> BRANCH_OWNERSHIP_CLASS_KEYED_FULL.
If |diff| < 0.10 -> BRANCH_OWNERSHIP_CLASS_NOT_KEYED and s117c's engine-keyed reading is withdrawn to
"ownership is not a class property". Otherwise PARTIAL.

## Controls and kill clauses
K1 repeat: 3 tuples profiled twice; class must be identical across the repeat (class, not timing).
K2 coverage: every cell must yield a non-empty engine set; NO_ENGINE cells are recorded, never imputed.
K3 flags: assert cudnn tf32 True / matmul tf32 False at runtime and echo them into the artifact.
Kill: if >= 3 of 38 cells are NO_ENGINE, the column is PARTIAL and Q2 is reported only over measured
cells; if the 4 s117b tie-out tuples disagree, the leg is INVALID and no class claim is made.

## Non-claims
One draw per tuple (no draw band). Class is a dominance observation on the reference path only; the
candidate arms' classes are not measured here. No timing is claimed (host GPU is shared). Conv 3x3 s1
p1 fp32 only. The 38 tuples cover the s115 rows, not the benchmark.
