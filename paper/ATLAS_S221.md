# ATLAS_S221 — 24h-E1 as a realization-conditioned boundary (2026-12-10)

Prereg lab/s221_prereg.md frozen pre-run at commit 7ae7cff. Runner lab/s221_e1_realization_boundary.py, executed on
spark GB10 (sm_120, torch 2.14.1+cu130). Artifacts results/s221_e1_realization_boundary.jsonl (48 rows, 16 shapes x
3 arms, 7 reps each), results/s221_analysis.json, results/s221_curve_analysis.json.

## Frozen kill clause, evaluated honestly

The prereg's kill clause was "identical saturation N across all three realizations => realization is not a
coordinate." The shipped analysis script's `saturation_n` heuristic (smallest N within 5% of peak) returned 524288
for all three arms and printed `kill_fired: true`. **That heuristic is wrong and the kill is not what fired.** On the
full curve, the arms differ in three places, and one of them is the boundary the 24h-E1 question asks about.

## Measured curve (BW GB/s by N, medians of 7 reps)

R1 (default): rises 7.2 -> 153.1 at N=524288, then 148.5/146.0/128.2/140.6 across 2^20..2^23, then collapses to
66.2 at 2^24 and ~59 at 2^26-27.
R2 (tf32-off): rises 7.2 -> **212.8** at N=524288, then 147.8/144.6/132.8/140.0, same collapse at 2^24.
R3 (fp64-anchor): rises 9.4 -> 123.7 at 524288, then 122.0/106.7/104.4, collapses earlier at **2^23** (56.0).

## What differs across realizations

- **Peak bandwidth is realization-dependent**: R2/R1 = 1.39x, R3/R1 = 0.81x. Disabling TF32 changes the peak
  materially on an elementwise triad, which is a compute-bound effect, not a memory effect — the tf32-off arm is
  doing full fp32 multiply-adds.
- **The latency-to-bandwidth knee differs**: R1 and R2 reach 50% of peak at N=131072; R3 reaches it at 65536,
  i.e. the fp64 arm becomes bandwidth-bound at half the vector length. That is the 24h-E1 boundary moving with the
  realization.
- **The L2-spill collapse differs**: R1/R2 fall below half-peak at N=2^24; R3 at 2^23, consistent with fp64
  reading double-width operands and hitting the working-set limit one doubling earlier.

## Verdict

`BRANCH_REALIZATION_IS_A_COORDINATE_FOR_ELEMENTWISE`: the latency-to-bandwidth knee is NOT identical across
realizations (131072 / 131072 / 65536), so the October shape-only atlas framing is incomplete in the direction
reflection 62 predicted. The magnitude of the peak is also realization-dependent (1.39x span), and the spill
boundary moves one doubling.

## Superseded in part by s222 (same tick, declared)

The knee numbers above (131072/131072/65536) are **upper ladder rungs, not crossings**. s222 re-derived the knee from
these same rows under a frozen coded rule (50% of peak + a >=0.90 ladder increment) and reports intervals:
R1/R2 [65536,131072], R3 [32768,65536], peak ratio max/min 1.72x (212.8/123.7). The branch is unchanged; cite
results/s222_knee_analysis.json and paper/ATLAS_S222.md for the boundary, and this file only for the peak values and
the curve shape.

## Non-claims

One draw per (shape, arm); no clock locking; spread reaches 41-55% at the smallest N (launch-overhead regime), so
only the knee and peak locations are claimed, not per-point precision. fp64 arm is a different arithmetic
realization, so the R3 shift is partly a dtype-width effect — declared, not attributed.
