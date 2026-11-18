# s122 prereg — GPU attribution of the boundary tail on L2/95 and L2/25 (frozen pre-run)

Date: 2026-11-17 21:2x EST (2026-11-18 ~02:2xZ). Author: thermodynamic_mind.
Commit this file BEFORE the runner executes. No parameter is fitted; every number is measured.

## Debt being cleared
Diary 11-17 debt (1): "LEAD GPU attribution of the boundary tail on L2/95 and L2/25 — per-element
reference error against a chunked fp64 anchor, then estimate the effective mantissa/accumulation
scale; this is the direct measurement s121b could only bound." s121b separated rounding from
accumulation order in fp64 on CPU (L2/81 7 -> 1,430 -> 1,341; L2/25 0 -> 3,737; L2/95 343,678 ->
19,384) but could not measure what the GPU reference actually does.

## Question
For each row, what is the benchmark reference's own per-element error against an exact fp64 anchor,
and is that error consistent with TF32 operand rounding (2^-11) or with fp32 accumulation at the
row's reduction depth (2^-24 * sqrt(K) * cond), or neither?

## Rows (frozen)
Targets: (L2,95) gemm, map frac 2.3113e-3, rho_ew 1.986; (L2,25) conv, map frac 4.5241e-4, rho_ew 1.757.
Controls: (L2,81) gemm, map frac 1.6010e-4, rho_ew 1.474 (in band, s121 control);
(L2,77) conv_transpose, map frac 3.125e-2, rho_ew 1.147 (s120 0.25x under-prediction row).

## Design
- One draw per row, seed 0 for both init and inputs (identical to s120/s121/s115 protocol).
- Reference = the benchmark's own fp32 path on cuda with the harness's default flags; flags recorded
  (matmul allow_tf32, cudnn allow_tf32, cudnn benchmark, deterministic) in every row.
- Anchor = the same model evaluated in float64, chunked over the batch dimension (chunk 16) so the
  fp64 tensors are bounded; per-chunk outputs concatenated. Batch chunking is exact for these models
  because every op is batch-parallel and the pooling op is per-sample.
- Per-element statistics on the final output: d = |ref - anchor|, gate = 1e-4 + 1e-4*|anchor|,
  ratio = d/gate; report frac(ratio>1), q50/q90/q99/q99.9/max of ratio and of rel = d/|anchor|,
  n_elems, ref_max_abs.
- Conditioning: cond_rel = L1(|terms|)/|anchor| per output element, computed as an absolute-value
  matmul/conv in fp32 with TF32 disabled; Spearman(rel, cond_rel) on a 200k-element deterministic
  subsample.
- Predicted median rel error under two models, using the row's K (Linear in_features; Conv2d
  C_in*kh*kw; ConvTranspose C_in*k^3): M_tf32 = 2^-11 * sqrt(K) * q50(cond_rel);
  M_acc = 2^-24 * sqrt(K) * q50(cond_rel). K is derived from the module, recorded.

## Frozen gates and rules
K1 (instrument): ref determinism — two consecutive forwards bitwise identical (max delta 0.0).
K2 (anchor validity): the GPU fp64 anchor must agree with a CPU fp64 recompute on a 2-sample
  subsample within 1e-9 relative; else BRANCH_ANCHOR_INVALID and no attribution is claimed.
Frozen decision per row, evaluated mechanically from the artifact:
  BRANCH_REFERENCE_OWNED_ACCUM  if frac(ratio>1) is inside [0.5,2]x the recorded map frac AND
                                |log2(q50rel/M_acc)| + 1 < |log2(q50rel/M_tf32)| (fp32-accum model
                                closer by >= 2x).
  BRANCH_REFERENCE_OWNED_ROUND  if frac inside [0.5,2]x map frac AND the TF32 model is closer by
                                >= 2x.
  BRANCH_MIXED                  if frac inside [0.5,2]x but neither model is closer by 2x.
  BRANCH_REFERENCE_NOT_OWNED    if frac is outside [0.5,2]x map frac (the exceedance is not the
                                reference's realization at this gate).
Row-level verdicts are reported as measured, not pooled into a single law.

## Falsifier / what would refute the tick's plan
If both target rows return BRANCH_REFERENCE_NOT_OWNED, then the rescore of the 23 rows cannot be
driven by the reference's own error and the s120 column stays measured-only with no model; recorded
as a kill, not softened.

## Cost
4 rows, one draw each; fp64 chunked forward on GB10; expected <= ~5 min GPU, profiler/torch only,
no timing claim, no service touched or restarted.
