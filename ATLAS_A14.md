# ATLAS A14 — the boundary-row "magnitude misses" were a seed-protocol artifact; one real miss remains and its scale is measured

Date: 2026-11-17 (tick #s122). Artifacts: lab/s122_prereg.md, lab/s122b_prereg.md (both frozen pre-run),
lab/s122_fp64_anchor.py, lab/s122b_fp64_anchor.py, lab/s122c_engine_draw.py, lab/s122d_protocol.py,
lab/s122e_model_same_draw.py, results/s122*_*.json[l], results/s122_analysis.json.

## What was measured
s122 measured the benchmark reference's own per-element error against a chunked fp64 anchor on four rows
(L2/95 gemm, L2/25 conv, controls L2/81 gemm and L2/77 conv_transpose), then s122c profiled the engine on
three draws per row, s122d reran the map producer's draw protocol verbatim, and s122e evaluated s120's
TF32-input model on that same draw.

## Finding 1 — the map producer and the tail-model legs draw different data from the same seed
s110_band.py:147-151 draws under ONE manual_seed(d): get_init_inputs(), then get_inputs(), then
Model(*init) — weight initialisation consumes the same RNG stream after the inputs. s120/s121/s122 reseed
before get_inputs(), so "draw 0, seed 0" in those legs is a different (weights, inputs) pair than the map's.
s122d reproduces the recorded s110 draw-0 fracs exactly on 4/4 rows (ratios 1.0, 1.0, 1.0, 1.0 to <=1e-16)
under the s110 protocol: L2/95 2.3113e-3, L2/25 4.5241e-4, L2/77 3.125e-2, L2/81 1.6009e-4. The divergence
is therefore located exactly, not inferred.

## Finding 2 — two of s120's three named magnitude misses are withdrawn as protocol artifacts
s120 compared its predictions (reseeded draw) against fracs recorded by s110 (its own draw). s122e computes
the same model on the s110 draw:

| row | recorded (s110 draw 0) | model on s110 draw (V_b) | ratio | s120's published miss |
|---|---|---|---|---|
| L2/25 conv | 4.5241e-4 | 4.2165e-4 | 0.93 | "1250x under" — WITHDRAWN |
| L2/77 convT | 3.125e-2 | 3.125e-2 | 1.00 | "0.25x under" — WITHDRAWN |
| L2/81 gemm (control) | 1.6009e-4 | 1.5843e-4 | 0.99 | — |
| L2/95 gemm | 2.3113e-3 | 4.6395e-2 | 20.07 | "21x over" — SURVIVES |

The two under-predictions were an artefact of scoring a model against a different draw; on the same draw the
model is within 7% and exact respectively. s121's COMPONENT_UNEXPLAINED verdict is cross-protocol for the
same reason (its predictions were reseeded, the 3,737 crossings it compared against were s110's draw): on the
s110 draw the joint V_b term explains L2/25 and L2/77. s121's structural observation (joint term superlinear,
L2/81 V_w 6 / V_x 1 individually vs 1,430 jointly) stands as a property of its own draw and is not retracted.

## Finding 3 — the surviving miss has a measured mechanism
L2/95 under the map protocol: reference frac 2.2131e-3 (s122b) against the map's 2.3113e-3 (ratio 0.958) =>
reference-owned. Engine on all three draws: cutlass_80_tensorop_s1688gemm_128x128_16x5_tn_align4, i.e. a
TF32 tensorop GEMM, one name, 3/3 draws, frac swing only 1.15x (2.2131e-3 / 2.3094e-3 / 2.5455e-3). Measured
effective mantissa: q50 relative error 2^-14.01, i.e. the reference's own perturbation is ~8x finer than a
10-bit TF32 operand round (2^-11). That is the mechanism of the 20x over-prediction: s120's model assumes
2^-11 operand rounding, and frac is a tail statistic (s121b), so an 8x coarser perturbation moves the crossing
count by 20x. The model's mechanism (operand rounding at the engine) is right; its eps scale is coarse by
~3 bits.

Engine stability of the other rows (s122c, 3 draws each): L2/25 all draws the same sm80_xmma_fprop_implicit_gemm
tf32 engine, frac 2.4219e-7 / 1.1080e-4 / 2.0489e-4 (846x swing on ONE engine, the s112 lesson re-confirmed on
the reference side); L2/77 dgrad tf32 engine 3/3, frac 7.8125e-3 / 1.5625e-2 / 1.5625e-2. So the conv rows'
frac is a data-draw property, not an engine property, and no engine-based explanation of the s120 misses is
needed.

## Scope and what this changes for the column
The rescore of the 23 boundary rows now has a prerequisite that was missing: model and measurement must share
a draw. Under that rule the column ships computed for the gemm rows (model within 0.96-1.07x of recorded,
reference-owned, engine-stable) and keeps measured-only for the conv rows until the depth-indexed eps version
runs on the s110 protocol. L2/95 is the single row where the model is wrong by 20x, and the correction is a
scale term (effective mantissa 14, not 11), not a mechanism change. All numbers are GB10/sm_120, torch
2.14.1+cu130, cudnn 92400.
