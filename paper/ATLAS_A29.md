# ATLAS_A29 — honest-comparator ladder on the b1 composite (s144, 2026-12-01)

Prereg: docstring of `lab/s144_b1_ladder.py`, committed at tick open before the run
(commit "s144 prereg frozen pre-run"). Artifacts: `results/s144_b1_ladder.jsonl` (7 cells),
`results/s144_b1_ladder_summary.json`. Run on spark GB10 sm_120, torch 2.14.1+cu130,
rev 423217d. Wall: ~11 s GPU (compile per cell dominated).

## What was asked

The identity file names torch.compile as the comparator, not eager. The b1 composite
(linear -> mean over dim 1 -> logsumexp -> gelu -> + residual) admits an algebraic collapse
(the mean lets the H-wide matmul become a single K-vector matvec), and that hand
construction has only ever been compared to eager. Reflection x1Uy71f1GOVsmCQt named this
as the one bounded measurement the original atlas program gets.

## Result

Ladder A (B=1024, K=1024), r = t_compile/t_hand, medians over 15 interleaved reps with L2
flush:

| H | hand ms | compile ms | eager ms | r | eager/hand |
|---|---|---|---|---|---|
| 32 | 0.1401 | 0.1176 | 0.1420 | 0.839 | 1.01 |
| 128 | 0.1414 | 0.1396 | 0.1547 | 0.987 | 1.09 |
| 512 | 0.1543 | 0.1750 | 0.1959 | 1.134 | 1.27 |
| 2048 | 0.1917 | 0.4033 | 0.4780 | 2.104 | 2.49 |

Ladder B (B=1024, H=1024), K varied: 1.439 (K=512), 1.947 (K=2048), 2.231 (K=8192);
eager/hand 1.82/2.00/2.80.

Frozen verdict **MONOTONE_SURFACE_IN_H** (summary artifact). Kill K1 (non-monotone) not
fired: no inversion beyond the noise band (0.024-0.132). Kill K2 (flat, <1.15x) not fired:
spread 2.51x. Collapse read P2 failed: CV of r/H is 1.086, so the advantage is not one
constant per collapsed column. Log-log fits: r ~ 0.372*H^0.209 (ladder A) and
r ~ K^0.158 (ladder B), both far sublinear because the op is memory-bound at these sizes.

P3 (declared: r decreases with K) is **falsified**: r increases across both K steps. The
direction was wrong because the compile arm's cost grows with K*H while the hand arm's
grows with K, so widening depth helps the hand arm more, not less.

## The boundary this locates

The hand-vs-compile boundary is a monotone surface in the collapsed reduction width with a
measured crossing between H=128 and H=512. Below it, torch.compile wins (0.839 at H=32,
0.987 at 128); above it the algebraic collapse wins (1.134 at 512, 2.104 at 2048). Every
arm is admissible at both gates, so this is a speed boundary, not an accuracy one: budget
ratios at 1e-2 are <=3.4e-6 and at 1e-4 <=3.4e-4, and the compile arm is bit-identical
across two invocations at the control point.

Consequence for the program: the atlas's continuous-collapse form does not come back. What
survives is a monotone, per-shape boundary in a shape coordinate (H), with a measured
crossing — a validity-domain statement of the original kind, but with per-shape magnitude
rather than a collapsed constant. The community claim "hand kernel beats eager" is true
here at every point (eager/hand 1.01-2.80) and does not transfer to compile: at H<=128
compile beats the hand construction. That replicates s98's direction on a second family.

## Declared amendments and limits

1. **Gate label.** The prereg called 1e-2 "the shipped gate". Verified this tick at rev
   423217d: `src/kernelbench/eval.py:83-95` maps fp32 to 1e-4 and fp16/bf16 to 1e-2, so
   1e-2 is the reduced-precision gate and 1e-4 is the fp32 shipped gate. The ladder ran
   both and every arm passes both; the comparison is gate-invariant. The label is corrected
   here, the numbers stand.
2. Flags: process default (cudnn tf32 ON, matmul tf32 OFF, precision 'highest'). The
   shipped procedure (matmul tf32 ON) is a declared variant not measured here.
3. Gate validation is a 256-row whole-row subsample per cell against an fp64 anchor of the
   same rows, not all-elements.
4. The hand arm is the algebraic-collapse construction in torch ops, not a Triton kernel.
5. One device, one composite, one draw per cell; timing variance is reported per cell.
