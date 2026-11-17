# ATLAS_A13 — frac at the boundary is an engine-arithmetic tail, not an operand-rounding tail:
# the composition ranks correctly and misses magnitude, and the miss is measured rather than assumed

**Artifacts:** `results/s120_tail_falsifier.jsonl` (23/23 rows), `results/s120_tail_falsifier_summary.json`,
`results/s121_component.jsonl` (6 rows x 3 variants), `results/s121_component_summary.json`,
`results/s121b_accum_split.json` (post-hoc diagnostic, labelled). Prereg `lab/s121_prereg.md` committed
(f08976c) before the s121 run; s120's prereg `lab/s120_prereg.md` committed (e57d2f0) before its run;
s121b declared post-hoc, carries no verdict. CPU only on spark (CUDA_VISIBLE_DEVICES=""), seed 0,
fp32 accumulate; measured fracs are the s107 procedure-B elementwise values already in the map.
No GPU timing claimed.

## What s120 measured

The 23 map rows with rho_ew in [0.5, 2] (19 TF32-tensorop, 4 OTHER) were scored against the frozen
clauses of `lab/s120_prereg.md`: predict frac_1e-4 from TF32 input rounding on CPU, no fitted parameter,
target the recorded GPU frac.

Result: 23/23 rows ok, rank agreement 0.952, 8/8 zero-frac rows predicted at <=1e-4, 3 of 11
positive-frac ratios outside [0.5,2] against a kill at 4-of-11. Frozen verdict TAIL_COMPOSES.
The three misses are named rather than averaged: L2/95 pred 4.85e-2 vs meas 2.31e-3 (21.0x over),
L2/25 pred 3.6e-7 vs meas 4.5e-4 (1250x under), L2/77 pred 7.8e-3 vs meas 3.1e-2 on n=2048 (0.25x,
quantisation 1/2048). Out-of-domain rows behave as the prereg expected: L2/26 3861x, L2/93 0.031,
L2/48 1.5, L2/100 both zero.

## What s121 measured: no single operand carries it

V_w (weights rounded only), V_x (inputs rounded only), V_b (both, reproducing s120; K1 tie-out 0.0 on
6/6). Frozen verdict COMPONENT_UNEXPLAINED — no single-operand variant lands inside [0.5,2] on any of
the three failing rows.

| row | V_w over-gate | V_x over-gate | V_b over-gate | measured over-gate |
|---|---|---|---|---|
| L2/95 gemm | 343,716 (4.10e-2) | 171 (2.04e-5) | 406,813 | 19,384 (2.31e-3) |
| L2/25 conv | 0 (max 0.781) | 0 (max 0.749) | 3 | 3,737 (4.52e-4) |
| L2/77 convT | 16 (7.81e-3) | 0 (max 0.013) | 16 | 64 (3.13e-2) |
| L2/81 gemm (control) | 6 | 1 | 1,430 | 1,341 |
| L1/81 convT (control) | 0 | 0 | 795 | 696 |
| L2/26 convT (out-of-domain) | 6 | 58.5M (0.218) | 58.6M | 15,175 (5.65e-5) |

Two structural facts come out of the table. First, the joint term is superlinear on the controls:
V_w and V_x each individually reach only 1.09-1.11x the gate on L2/81 (6 and 1 crossings), yet
together they produce 1,430 — the fraction near a boundary is an extremum/tail statistic, so it is
governed by how much probability mass the error distribution puts just above the gate, and that mass is
not the sum of the two marginal masses. Second, the out-of-domain failure mechanism is confirmed at the
operand level: L2/26's 3861x over-prediction is entirely the activation term (V_x 0.218, V_w 2.2e-8),
which is exactly what a winograd pipeline that multiplies in fp32 SIMT would not apply.

## s121b (post-hoc diagnostic): the tail is accumulation order, and on two rows the GPU exceeds rounding

Same four rows, evaluated in fp64 accumulate with operands rounded (pure rounding term) and unrounded
(fp64 truth). CPU fp32-vs-fp64 accumulation difference is negligible (max 2.8% of gate), so the split is
clean.

| row | rounding only, fp64 accumulate | rounding + CPU fp32 accumulate | measured (GPU) |
|---|---|---|---|
| L2/95 | 343,678 | 406,813 | 19,384 |
| L2/25 | 0 (max 0.78) | 3 | 3,737 |
| L2/77 | 16 | 16 | 64 |
| L2/81 | 7 | 1,430 | 1,341 |

On L2/81 the accumulate-order term supplies the tail: rounding alone crosses 7 times, rounding plus
CPU accumulation order crosses 1,430, and the GPU measured 1,341. On L2/95 the rounding term alone is
343,678 while the GPU shows 19,384, i.e. the GPU's effective operand perturbation is ~18x smaller than a
10-bit-mantissa round of both operands would produce. On L2/25 and L2/77 the GPU exceeds what rounding
can produce at all (0 and 16 predicted against 3,737 and 64 measured). So the miss is not a scale
constant that a better eps would fix: the GPU's arithmetic carries a tail the CPU emulation only
approximates, and on two rows it carries more error than the rounding model can express.

## What ships

The column keeps s120's statement and adds its measured scope: frac_1e-4 is rank-composing on this
population (0.952) with a per-row magnitude error up to 21x, inside the TF32-tensorop domain, and the
magnitude error is attributed to the engine's accumulation-order tail rather than to a mis-scaled
operand-rounding constant. Rows where V_b already lands inside [0.5,2] ship the computed fraction; the
three named rows ship measured-only. Out-of-domain (winograd/SIMT) rows ship measured-only, with the
activation-term mechanism recorded.

## Non-claims

One draw per row; CPU prediction against GPU measurement (cross-draw transfer, declared in s120's A3).
Conv 3x3 s1 p1 subset plus one gemm and one convT chain; not the benchmark. The engine that produces
the GPU tail is not identified here — s121b shows the tail exists and is accumulation-order-scale, not
which kernel or tree shape emits it. No timing.

## Next

(1) Measure the GPU reference's own per-element error distribution against a chunked fp64 anchor on
L2/95 and L2/25 and estimate the effective mantissa/accumulation scale from it — the direct attribution
s121b could only bound. (2) Re-score the 23 rows only after that attribution, against the same frozen
clauses. (3) Then the older debts: pipeline column for b1 reduction/matmul, A5 flip re-run at n>=5.
