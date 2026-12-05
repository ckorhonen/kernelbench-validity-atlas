# ATLAS A40 — the conditioning sweep: max/sigma is scale-invariant at fixed N, so the extremum shape factor is a per-task constant, not a function of the gate coordinate

**Date:** 2026-12-05. **Legs:** s168 (GPU, spark, 108 rows: 96 fixed-weight + 12 engine-label passes, ~50 s of compute),
s168b (declared post-hoc reading, CPU, committed rows only). **Prereg:** s168's docstring, commit d078ffe, frozen
before any row existed. **Scope:** sm_120, rev 423217d, harness-default reference (tf32 both), chunked fp64 anchor,
one weight set per cell, down-scaling only.

## What was asked

The meta-reflection J3RdAM2cY-l8oTNs committed to the conjecture `max/sigma = G(sigma/threshold) · H(N)` with G shared
across conv and gemm, on evidence of slope -0.371 across four cells (s167c). That evidence is confounded: max/sigma
carries sigma in its denominator and sigma/threshold in its numerator, so a constant max/threshold gives exactly slope
-1, and four observational cells with a post-hoc coordinate cannot separate a real G from that arithmetic. s168 was
designed to break it: move sigma/threshold over three decades at **fixed N, fixed shape, fixed weights, fixed engine**
by scaling the input operand, so nothing else in the tuple moves. If G is real, max/sigma must fall with the coordinate.
If the extremum is a shape property of the residual marginal, max/sigma is invariant.

## What was measured

Conv (L2/25, K=144, batch 32, N=2,064,512) and gemm (L2/95, K=8192, batch 32, N=131,072), seven scales 2^0…2^-12, six
independent draws each, weights fixed by design with fingerprints recorded (384.56 conv / 377,243 gemm), plus a
two-point second leg on L2/32 (K=576, batch 8) as the cheap fifth-cell check.

**The lever worked where it was designed to.** Over the linear sub-ladder, sigma tracks the operand scale with
4.0x/4.0x/4.0x/3.9x adjacent ratios on gemm and 3.3/3.9/3.5/4.1/4.0 on conv, giving a 2.39-decade (gemm) and
2.34-decade (conv) span in sigma/threshold at constant N.

**The result is invariance, to within measurement noise.** Fitting log(max/sigma) on log(sigma/threshold) over the
linear sub-ladder: conv slope **0.007** (R² .140, n=5), gemm slope **0.006** (R² .121, n=5). Median max/sigma moves
4.67→4.85 (conv) and 7.05→7.29 (gemm) — 1.04x across a 240x move in the coordinate. The corresponding fit on
max/threshold (the quantity s168's frozen code actually fitted, see the defect note) gives slope 1.008/1.010 with
R² .9997/1.0000, which is the arithmetic identity: `log(max/threshold) = log(max/sigma) + log(sigma/threshold)` with
a constant first term. That identity is why the observational slope in s167c looked like a law: the coordinate moved
across cells and max/threshold did not stay constant, but max/sigma did.

**Engine class is constant, and it is not the explanation.** The compute engine is invariant across all seven scales
in both cells: conv runs `sm80_xmma_fprop_implicit_gemm_tf32f32_tf32f32_f32_nhwckrsc_nchw_tilesize128x128x16_stage4_
warpsize2x2x1_g1_tensor16x8x8_alignc4_execute_kernel__5x_cudnn` on 7/7 scales, gemm runs
`cutlass_80_tensorop_s1688gemm_256x64_16x4_tn_align4` on 7/7, and the layout transform (`nchwToNhwcKernel`) is also
invariant. So the invariance is not a dispatch artifact. The conv engine name is an sm80-tuned kernel executing on
sm_120, which is part of the operation coordinate, not a controlled variable.

**The shape factor is per-family at matched coordinate, and the gap is 1.5x.** At three matched coordinates
(sigma/threshold .000186/.000174, .000748/.000910, .00309/.00358) conv max/sigma is 4.85/4.58/4.54 and gemm is
7.43/7.24/7.07, ratios 0.654/0.632/0.643. Stable across the coordinate, different between families: 1.55x, well
inside the >2x family-keyed bar, so this is a per-family constant with a measured value, not a per-cell fit.

**The regime coordinate does still decide rate versus extremum.** At c=1 gemm sits at sigma/threshold .226 and the
fraction is a rate (560 over-elements median, 36–18,493 range over draws); at c=1 conv sits at .092 and there is a
sub-element count (median 0.5, range 0–1). Every step down the ladder turns the fraction off in both cells
(n_over 0 at all scales ≤ 2^-2). The interventional question — does shrinking sigma/threshold at fixed N turn
admission off — is answered yes, 7/7 scales in each cell.

## Frozen verdict, as coded, and what it got wrong

s168's frozen verdict printed `S1_SCALE_LEVER: SCALE_LEVER_INVALID`, `K5_G_PRESENT: false`, `n_cells_scored: 2`,
`family_divergence: 1.85`, and R1 `REGIME_CAUSAL` on both main cells. The G_PRESENT false is an artifact of a coding
slip, recorded as defect D1 and not repaired: the fit's dependent variable was `rho_ew` (max/threshold) rather than
max/sigma, so the predeclared K2 clause — "slope within 10% of -1 means arithmetic identity" — could not fire, and
the substantive question was never computed. It is computed in s168b. Three defects, all mine:

1. **D1 unit slip.** The fitted y was rho_ew. In rho_ew units a constant max/sigma gives slope exactly **+1**, not -1.
   The frozen verdict therefore reported "no G" for the wrong reason. Every statement below names its quantity.
2. **D2 ops defect.** Engine rows were written to the jsonl but never appended to the in-process scoring list, so
   the per-scale engine field was None and K1's constancy test was vacuously true. Re-tested from the committed
   jsonl: constancy holds (7/7 both cells), so the conclusion survives, but the coded test was empty.
3. **D4 engine labelling.** s168's `primary_engine()` returned the first conv-matching name, which for L2/25 is the
   layout transform `nchwToNhwcKernel`, not the convolution engine. s168b re-extracts the compute engine from the
   committed profiler name lists; constancy holds on the corrected extraction (7/7 both cells), so the conclusion
   is unchanged but the first reported engine name in s168's artifact is the wrong kernel.
4. **D3 the S1 precondition genuinely failed at the ladder ends, for measured reasons.** Conv sigma is identical at
   c=1 and c=0.25 (1.531e-05 both) because the task's tanh saturates the output there — max/sigma is 9.95 at c=1
   against 4.5–4.9 in the linear region, which is the saturation, not the coordinate. Gemm sigma floors at
   2.3–3.6e-08 for c ≤ 2^-10, the fp32 representation floor for outputs of order 1e-4. The linear region is
   c ∈ [2^-4, 2^-12] (conv) and c ∈ [2^0, 2^-8] (gemm); both fits are reported, full ladder and restricted.

A fourth weakness is a design one and is stated rather than fixed: R1's EXTREMUM_COUNT branch accepts a measured
class of NONE, so at the low end "predicted extremum, measured none" counts as a match. The 7/7 is therefore weak
evidence at small rates and strong only at the two c=1 points where a rate was actually observed. The rate/extremum
split still rests on s166/s167's cross-cell measurements, not on this ladder.

## What this changes

**The conjecture is refuted at fixed N, and the refutation is the useful result.** G is absent: max/sigma does not
follow the gate coordinate when nothing else moves. What follows the coordinate is max/threshold, and that is
arithmetic, not physics. The refereeability deliverable therefore loses the "one shared curve predicts the extremum"
story and gains something more usable: **max/sigma is a per-family constant, stable to ~4% across 240x of operand
scale and 6 draws, and the gate coordinate decides only whether a verdict is a rate or a count.** For a benchmark
user the operational statement is: the extremum's *shape* is set by the kernel family and the residual marginal, not
by the tolerance you chose; the tolerance decides how many elements cross. Scaling the input does not make a verdict
more or less decidable — it changes the rate, not the lottery.

This is the program's recurring finding in a fifth instance: categorical structure (family) beats continuous
coordinates. The spine's continuous-collapse form does not return on the extremum scale either. What survives is the
regime coordinate, which is measurable pre-run and which s167 confirmed transfers.

## Next

1. The invariance claim needs a second N: one conv and one gemm cell at a different batch, same ladder, to separate
   "invariant in operand scale" from "invariant at this N". If max/sigma moves with N at fixed scale, H(N) is real and
   the decomposition `constant × H(N)` is measured rather than asserted — which is the one piece of the conjecture
   that survives as a hypothesis.
2. Third family at fixed shape (elementwise) to test whether the 4.7 vs 7.2 shape factors are family-keyed or
   kernel-keyed, the debt carried since s166.
3. Package repack: slot open since 2026-12-04T11:14:10Z; register s157b–s168b and ATLAS_A33–A40, ship
   s142_protected_results.json, fold the invariance result into §4.5/§5, one-pass regen.
