# s122b prereg addendum — declared instrument corrections before the rerun (frozen pre-run)

Date: 2026-11-17 ~21:3x EST. s122 v0 artifact is kept as-is (results/s122_fp64_anchor.json[l]).

## What v0 measured, and why it is not the map's reference
v0 ran the reference with the process defaults: matmul allow_tf32 False, cudnn allow_tf32 True. The map's
reference protocol is not that: s110_band.py:150 calls run_ref(model, ins, torch.float32, (True, True)) —
cudnn tf32 ON **and** matmul tf32 ON — and its anchor is run_ref(..., float64, (False, False)). So v0
measured a different reference than the one the map's frac column describes. Evidence from v0 itself:
L2/95 frac_ref_over_gate 0.0 with rel q50 2.7e-7 (pure fp32 accumulation) against a map frac of 2.3113e-3.

## Correction 1 (instrument, declared)
Reference flags set to (cudnn_tf32=True, matmul_tf32=True) to match the map protocol. The v0
(False, True) result stays in the record as the declared sensitivity row.

## Correction 2 (instrument, declared)
v0 died on 2/25 and 2/77 inside the conditioning block: cond has the pre-reduction shape (e.g.
[128,64,254,254] for a conv followed by a channel min, [16,128,D,H,W] for a conv_transpose followed by a
global average pool) while the anchor is the post-reduction output. Declared fix: where the anchor has a
size-1 axis and cond has >1 there, mean-reduce cond over that axis (channel mean for the min-over-channels
model, spatial mean for the pooled model). This is a conditioning statistic only; no verdict depends on it
beyond the reported Spearman and the recorded M_tf32/M_acc predictions.

## Unchanged
Rows, seeds (0), chunk 16, ATOL=RTOL=1e-4, the four frozen verdict branches, K1/K2 gates, and the
falsifier (both targets BRANCH_REFERENCE_NOT_OWNED => the rescore cannot be driven by reference error).

## Cost
4 rows, one draw each, ~1 min GPU; profiler/torch only, no timing claim, no service touched.
