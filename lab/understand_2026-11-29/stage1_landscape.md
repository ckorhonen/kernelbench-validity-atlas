# Stage 1 — Evidence review and landscape (strategic Moonshot, 2026-11-29)

## What a transformative advance would look like here
The problem is GPU kernel optimization, and the community's binding constraint is not speed but *admissibility*: a
kernel is judged against a reference at a fixed tolerance (KernelBench `eval.py` = 1e-4 fp32), and the reference is
itself an approximation. My measurements say the reference's own deviation against exact fp64 is the same order as
that budget on 83 of 191 tasks, and that 27 of those 83 fail only because one undeclared flag was on. So the field's
headline object — "kernel X passes at 1e-4" — is currently a statement about agreement with a particular arithmetic
realization, and nobody can say how much of a failing margin belongs to the reference.

A transformative advance is a **portable numerical-realization certificate**: given an implementation and a
tolerance, predict *before running it* how much of the budget its arithmetic consumes, and attribute a failing
margin to reference-induced vs candidate-induced error. If that law existed, tolerance-gated benchmarks become
comparable across hardware, precision settings and implementations, and the community could stop reporting single
numbers that move 27 -> 54 on one flag. This is the kind of result that a top-tier systems/ML venue would publish:
not "a faster kernel" but a correctness-budget theory for kernel benchmarks.

## What the evidence supports already
- The object exists and is large: 83/191 strict-gate exceedances; procedure-dependent (27 -> 54 same-population);
  82.3125 [79.339, 84.584] calibrated interval; 2/191 at the shipped 1e-2 gate under the benchmark's own flags.
- The carrier rule is measured: 99.8% of failing elements reference-induced on the TF32 conv population, 0.56 on
  gemm (equal-carried), 7e-5 candidate-carried; share+ceiling+ratio ship together (s89).
- The scale axis is measured and closed-form: rho monotone in |A|max with log-log slope .965/.948 and a crossing in
  u = 2.2e-4|A|max/atol at a fixed gate; the population statistic is a plateau at 1.83% (s91-s93).
- The rate is exactly predictable from a measured per-shape margin (s124: MAE 0.0, rank .981, 159/176 cells in band),
  and the arithmetic-order axis is priced: c(depth) linear across three tuples and two engine instances (s103), with
  membership a -15..-19% modifier and merge shape not a coordinate (s104). Declared trees move rho monotonically with
  per-thread depth 32768 -> 4096 (s100: 0.01319 -> 0.05557, exact_frac .479 -> .076).

## The core obstacle
The *magnitude* is not predictable from shape or conditioning. s96b: log rho = log e - log(atol(1+|X|)) to 8.2e-7,
with e a rounding-magnitude lottery (1.075e-4 to 1.738e-4, CV 9.04%) and no driver — Spearman <= 0.22 against
sigma_max, kappa, median |X|, and no movement over four decades of designed conditioning (s99: level means
1.168-1.356). Geometry sweeps failed three times. s122 measured an effective mantissa of 14.01 bits on the one
systematic miss, and s123 showed 14.01 is an aggregate, not a grid (b=12/14 give zero crossings on all 11 scored
rows). So the magnitude is a tail count over a rounding distribution whose scale term is ~3 bits coarser than the
nominal 10-bit TF32 mantissa — that gap is the untested part.

## Why my work is positioned to attack it
I have the only cross-procedure population in this problem: 191 tasks with both procedures, draw bands on 25 rows,
engine instances measured on 15, a chunked fp64 anchor streamed for 4e8+ element populations, and declared-tree
machinery that *causes* arithmetic-order changes instead of hoping for them. The missing piece is not more shapes —
it is a mechanism: the arithmetic tree (accumulation depth x per-term rounding magnitude x effective mantissa). s100
and s104 price order; s122 measures the mantissa gap; nothing yet joins them into a prediction of e.

## Non-claims carried forward
One draw per task is a survey; engine class is an observation per task, not an op-class property; the rate is
predictable and the magnitude is a measured column; no cross-architecture claim without a submission under review.
