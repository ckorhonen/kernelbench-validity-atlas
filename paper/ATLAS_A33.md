# ATLAS_A33 — Operand-scale leg: the sigma predictor fails, and the failure is informative

Date: 2026-12-04. Producer: `lab/s160_operand_scale.py` (prereg = docstring, frozen before run, committed
`bb58b65`), post-hoc analysis `lab/s160b_dissociation.py`. Artifacts: `results/s160_operand_scale.jsonl`
(116/116 ok rows), `results/s160_summary.json`, `results/s160b_dissociation.json`. GPU leg on spark GB10,
185 s wall, no service touched.

This appendix closes the eight-tick-old operand-scale / conditioning-coordinate debt and answers the
asymmetric test reflection PJ1-oU78scbXNgqz named as decisive. The answer is negative for the school's
strong claim, and the reason is measurable.

## 1. What was run

Seven cells from the s110 ensemble (the five strict-gate mixed cells L2/48, L2/77, L2/93, L2/98, L2/100;
two unanimous controls L2/25, L2/95; and L1/11, whose 62.4x ratio s159 showed to be a units error), at 16
draws each and 4 for L1/11 (805M elements). Per (cell, draw) the leg records operand moments (numel,
sum|x|, max|x|, rms|x|), reference-output moments (rms|C|, max|C|), and the residual scale
sigma_meas = rms(C - R64) against a chunked fp64 accuracy anchor, plus the existing rho_ew/frac/maxabs.
No parameter is fitted anywhere in the measurement.

The declared predictor is `sigma_pred = u * rms|C|` with u = 2^-11, the nominal TF32 mantissa rounding —
the mean-zero random-walk form, in which K accumulated products with random signs give
rms|C| = sqrt(K)*rms(|ab|) and the residual scale is u*rms|C|. It uses only the reference output, so it is
computable without the anchor.

## 2. Frozen verdicts (all three fired, none repaired)

| clause | verdict | measured |
|---|---|---|
| A1 sigma predictor | **SIGMA_PREDICTOR_FAILS** | cell-median sigma_meas/sigma_pred spans 73.9x; pooled within-cell CV 1.727 |
| B1 rate ordering | **RATE_ORDERING_NOT_TRANSFERRED** | Spearman(predicted frac, observed rate) = 0.4286 over 8 cells |
| C1 rate prediction | **RATE_PREDICTION_FALSIFIED** | 6 of 8 cells off by more than 100x (worst L1/11 at 186,696x) |

The predictor's failure is not a near miss and not a scaling slip: the measured per-cell constant
sigma_meas/rms|C| ranges from 2.17e-5 (L1/11) to 2.77e-4 (L2/100), i.e. 0.044u to 0.567u — the residual
scale is between 1/23 and 1/2 of the nominal TF32 mantissa rounding, and which end it lands on is a
per-cell property. One cell (L2/93) sits at 3.289u, above nominal, and that is the cell where rms|C| is
4.6e-5 against an operand rms of 0.577: a cancellation ratio of 4.6e-5, so the u*rms|C| denominator is
structurally wrong there and the prediction collapses to 0.001x the observed rho.

## 3. The declared post-hoc dissociation test

The reflection's decisive question was asymmetric: does a predicted sigma reproduce the *stable* normalised
maximum while failing the *unstable* fraction? s160b answers it from the same 116 rows, declared post-hoc
and labelled as such.

**D1 DISSOCIATION_CONFIRMED, 8/8 cells.** On every cell with a defined fraction, the within-cell CV of the
residual scale is smaller than the within-cell CV of the fraction. The extremes are L2/100 (sigma CV 0.006
vs frac CV 2.550) and L1/11 (0.003 vs 0.359); the closest cell is L2/95 (0.009 vs 0.065). So the residual
scale is draw-stable and the exceedance fraction is not — the two estimands of the same residual
distribution behave differently across draws, exactly as the reflection hypothesised.

**D2 PER_CELL_CONSTANT_MIXED.** 5 of 8 cells have a within-cell constant stable at CV < 0.25 (L1/11 0.002,
L2/100 0.023, L2/95 0.011, L2/77 0.060, L2/98 0.171), but the constant spans 73.9x across cells, and three
conv/convT cells (L2/48 0.369, L2/93 0.288, L2/25 0.255) are not stable within themselves. The residual
scale is therefore a per-task measurement with a stable value on most tasks, not a universal constant.

**D3 family separation, descriptive only** (8 cells): conv_transpose median constant 2.77e-4 (n=3), gemm
9.93e-5 (n=2), conv 4.62e-5 (n=2), elementwise 2.17e-5 (n=1). The ordering follows accumulation depth in
the same direction s103 measured for the order term, but with one cell per family for elementwise and two
for the others this is a hypothesis, not a result.

## 4. What this changes

The rate column does not ship as a predictive model. s153b's finding stands as a measurement — 5 of 23 conv
cells are draw-dependent at the strict 1e-4 gate and 0 of 23 at 1e-2 — but the reason is now measured rather
than inferred: the *fraction* is a bulk-shape probe that moves between draws while the *scale* and the
normalised maximum are stable. s159's dimensionless recomputation remains valid (it put all 16 defined cells
in [0.5,2.0] with sigma inverted from frac); what s160 shows is that the inversion cannot be replaced by a
closed-form prediction from the reference output's own magnitude.

The honest deliverable is unchanged in shape and now better justified: per-task measured magnitude (the
constant, on the tasks where it is stable) plus the class-level share, with the rate carried as a measured
interval rather than a predicted one. The spine's continuous form does not return on this evidence.

## 5. Non-claims

One seed family, sm_120, rev 423217d; harness-default reference, not the producer procedure; the fp64 anchor
is a chunked approximation of exact arithmetic; u = 2^-11 is nominal and not fitted; 8 cells means D3 is
descriptive. D1's "frac_cv > sigma_cv" is a within-cell comparison of two different functionals of the same
residual distribution and is not a claim that sigma is constant across cells.
