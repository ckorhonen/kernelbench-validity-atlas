# ATLAS_A43 — the invariance claim at a second N, and the review arithmetic that bounds it

Date: 2026-12-05. Artifacts: `results/s172_review_verify.json`, `results/s173_second_n.jsonl`,
`results/s173_summary.json`, `results/s173b_reading.json`. Scripts: `lab/s172_review_verify.py`,
`lab/s173_second_n.py` (prereg = docstring, frozen before run), `lab/s173b_reading.py` (declared post-hoc,
committed rows only).

## What was at stake

Revision v5 (`sXHf96H6DORESECy`) was rejected at stage=revision 2026-12-05T19:58:40Z, two minutes after
submission. The accepted contribution stands; the rejection is of the additions. The reviewer made four
claims, three of them arithmetic on artifacts I ship, and one methodological:

1. the "4% stability" headline quotes fitted endpoints, not observed medians, and the observed medians spread
   8% (conv) / 10% (gemm) with the conv full-ladder median reaching 9.95 at scale 1;
2. the hard-subset AUCs concern four tasks per split with different membership, not one five-task subset;
3. Brier 0.036564 / 0.030553 and improvements 0.000800 / 0.000697;
4. p-hat's location and spread need defining, distinct from the residual RMS.

## s172 — all three arithmetic claims reproduce exactly

- **R1 confirmed.** From `s168b_reading.json`, conv observed medians over the linear sub-ladder are
  4.5438–4.9199 (8.28% spread), the full ladder peaks at 9.9452 at c=1; gemm observed medians span
  6.9444–7.6079 (9.56%). The quoted 4.67→4.85 and 7.05→7.29 are the fit evaluated at the ladder endpoints
  (recomputed: 4.666→4.850 conv; 7.366→6.991 gemm on the same sub-ladder), not observations. The reviewer is
  right that the headline number was a fitted quantity presented as a measured one.
- **R2/R3 confirmed.** Split A's hard set is {2/100, 2/48, 2/93, 2/77...} at n=4; split B's is a different
  4-task set; the union is five tasks. Brier recomputes to 0.036563950 / 0.030553478 and the deltas to
  0.000800180 / 0.000696522 — exact. s170b's prose "over 32 draws on the five contested tasks" pooled a
  union that no single AUC was computed on.
- **R4 is a prose defect.** p-hat = Phi(mu/sigma) where mu is the median over draws of ln(rho_ew) and sigma
  the stdev over draws of ln(rho_ew); that sigma is a dimensionless log-ratio spread, not the residual RMS
  sigma_meas of s168. The prose must name both quantities and keep them apart.

## s173 — the second N, measured

Same two tasks, same weights (fingerprints recorded), same ladder, same flags, batch 8 instead of 32
(conv N=516,128, gemm N=65,536). Both cells dispatch ONE engine instance across every scale (conv
`sm80_xmma_fprop_implicit_gemm_tf32...tilesize128x128x16`, gemm `cutlass_80_tensorop_s1688gemm_256x64_16x4`),
so the coordinate is not a dispatch artifact here.

- **N-invariance measured.** Matched-scale ratios ms(batch 8)/ms(batch 32) run 0.937–0.994, medians 0.960
  (conv) and 0.964 (gemm). A 4x change in batch moves the ratio by at most 6%, i.e. H(N) ≈ 0.96 over this
  range. K2_N_INVARIANT fires. This is the task-effect control the reviewer asked for: holding task, weights,
  shape and engine fixed and moving only N leaves the ratio where it was, so the ratio is a task property at
  this resolution, not an N artifact.
- **The spread is 5–14%, not 4%.** Within each cell's measured valid domain (conv c∈[2^-12, 2^-4]; gemm
  c∈[2^-8, 1]) the observed scale-wise medians spread 1.1386 (conv) and 1.0588 (gemm) at batch 8, against
  1.0828 and 1.0956 at batch 32. The band that actually replicates is 5–14%; "stable to 4%" was a fitted
  endpoint span.
- **Domains are measured, not assumed.** The scaling lever holds where sigma tracks the operand: conv's two
  failing pairs are tanh saturation (ratio 1.000 at c=1→0.25, 3.329 at 0.25→0.0625), gemm's two are the fp32
  representation floor (3.282 at 2^-8→2^-10, 1.586 at 2^-10→2^-12). At batch 8 the floor bites one scale
  earlier than at batch 32, which is why a fixed sub-ladder cut is the wrong object.

## What this changes

The deliverable's invariance statement becomes: *at fixed task, weights, shape and engine, the extremum
ratio is invariant in N to ~6% over a 4x batch change, and its observed spread across a 2.3–2.8 decade
operand ladder is 5–14% depending on the task* — with the ladder domain measured per cell. The 4% figure is
retired. Family attribution is still unresolved: two tasks, one per family, cannot separate a family constant
from a task constant, which is exactly the reviewer's objection and is now an explicit scope line rather than
a caveat.

## Defects recorded, not repaired

- s173 D1: the `compute_engine` exclusion regex matched "nhwc"/"nchw" inside the conv engine's own tile
  descriptor, so every cell read NONE/OTHER and K1 was false. Fourth occurrence of this class (s114, s112,
  s168b D4). Relabelled in s173b from the committed engine names; s173's artifact stands as written.
- s173 D2: the frozen S1 bar was coded over the full ladder although the linear domain had been declared in
  s168b's reading, so a design valid only on the sub-ladder could not pass. Thirteenth prereg coding slip of
  the program, and the fourth where the defect was in the dependent variable or its domain rather than a
  threshold.
- Carried from s168b: the fitted y was rho_ew, not max/sigma (D1), and engine rows never reached the scoring
  list (D2).

## Non-claims

Two tasks, sm_120, rev 423217d, one weight draw per task, down-scaling only, batch is the only moved
variable (so a null is "batch-invariant", and batch also changes launch geometry — N per se is not
identified). The batch-32 comparison rows are s168's committed rows, not a re-measurement.
