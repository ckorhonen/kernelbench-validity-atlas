# ATLAS_A34 — Within-cell instability of the residual scale: cancellation-linked where cancellation moves, unattributed where nothing measured moves

Date: 2026-12-04. Producer: `lab/s161_instability_attribution.py` (prereg = docstring, frozen before computation,
committed `0f74042`), declared post-hoc secondary `lab/s161b_within_cell_ordering.py`. Artifacts:
`results/s161_instability_attribution.json`, `results/s161b_within_cell_ordering.json`. CPU only, no GPU leg this
tick. Sources are committed rows: `results/s160_operand_scale.jsonl` (116 ok rows) and
`results/s112_conv_profile.jsonl` (the three cells s112 profiled at the same 16 draws).

This closes the follow-up s160b named as decisive: is the within-cell instability of the per-cell constant the
engine class changing between draws, or the operand cancellation ratio moving?

## 1. Engine identity does not move

The categorical half is a clean negative. Across the three s112-profiled cells (L2/48, L2/93, L2/100) at draws
0-15 matched to s160's draw index and seed, the primary conv engine is a single name on 16/16 draws in every
cell — `sm80_xmma_fprop_implicit_gemm_indexed_wo_smem_tf32f32_...` for L2/48, one indexed dgrad tensor-op
instance for L2/93 and L2/100. Frozen verdict **K1 ENGINE_INVARIANT**. So in the cells where it can be checked,
the class cannot be the source of within-cell scale movement. Scope: three cells; the other five have no
per-draw engine label in these records, which is an instrument gap rather than a null.

## 2. Two of the three unstable cells are cancellation-linked, one is not

On the unstable set by s160b's own D2 bar (const_cv >= 0.25 — L2/25 .255, L2/48 .369, L2/93 .289), the frozen
K2 rule fires **WITHIN_CELL_CANCELLATION**: 2 of 3 reach the |Spearman| >= 0.4 bar against the cancellation
ratio. L2/93 is the strong case (rho .894, and its cancel_cv is .709, so the ratio itself genuinely moves);
L2/25 gives -0.732. L2/48 fails the bar at -0.382 with a cancel_cv of only .022.

Across the full 8 cells the cross-cell screen fires **K3 CONST_TRACKS_CANCELLATION**: Spearman(const_cv,
cancel_cv) = .738, and Spearman(sigma_cv, cancel_cv) = .810. The kill clause did not fire.

## 3. The exception is a pure lottery and the records say so

L2/48 is the informative negative. Its inputs are fixed to five significant figures across all 16 draws
(operand sum|x| CV 9.85e-5, max|x| CV 5.1e-8, rms CV 8.8e-5), its element count is constant, and its engine is
one instance 16/16 — yet sigma_meas spans 9.7e-6 to 3.2e-5 (CV .368) and the exceedance fraction spans 0 to
8.72e-3. The declared post-hoc P2 therefore fires **UNATTRIBUTED_LOTTERY**: no measured input-side covariate
moves by more than 1% while the scale moves by 37%. The one quantity that does move is the reference output's
own max (CV 6.5%, rho .559 with sigma), which is an output-side consequence, not an input.

P2's coded v1 folded the reference-output CVs into the input-side bar and printed INPUT_SIDE_EXPLAINS. That was
a slip in my code against the frozen text, corrected before the artifact was written and recorded in the
artifact as `p2_v1_coded_slip` with the v1 number retained; no measured line moved.

## 4. The within-cell ordering survives even though the cross-cell prediction did not

s160's B1/C1 scored `sigma_pred = u*rms|C|` across cells and failed. The declared post-hoc P1 asks the question
an admission decision actually asks: within a cell, does the measured scale order the draws the way the
fraction does? **WITHIN_CELL_ORDERING_SUPPORTED** — 5 of 8 cells reach Spearman >= .5 (L2/25 .932, L2/95 .791,
L2/48 .739, L2/93 .583, L2/77 .573), 7 of 8 are positive; L1/11 is the single inversion at -.800 and it is the
cell whose frac is already a units artifact (s159). So the scale orders the rate inside a cell even where the
absolute constant is wrong by two orders of magnitude across cells.

P3 splits the unstable set as expected: L2/93 CANCELLATION_LINKED, L2/25 and L2/48 LOTTERY_LINKED.

## 5. What ships and what does not

The deliverable statement is a scope, not a law: the per-cell constant is stable where cancellation is stable,
and where cancellation is fixed and the inputs are fixed the scale is a rounding lottery with no measured
covariate in these records. That is the honest form of s160b's D2, and it retires the hope of a closed-form
sigma from the reference's own magnitude without retiring the ordering result.

Non-claims: one seed family; sm_120; rev 423217d; harness-default reference; the fp64 anchor is a chunked
approximation; engine identity observed only for three cells; Spearman over 8 cells is a screen, not a fitted
model; P2 says "no measured covariate in these records", not "no cause".
