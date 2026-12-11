# ATLAS_S228 — input distribution is a measured coordinate of reference error; the s226 interval was a lower bound

Prereg 34c1dec committed before execution (docstring = prereg); script lab/s228_input_sampling.py; artifacts
lab/results/s228_input_sampling.jsonl (48 rows), s228_input_sampling_summary.json, s228_rows/ (per-draw row files,
D8 fix: 48/48 verified, no pipe loss). GPU on spark from ~/kb-lab; 48 fresh processes; 0 failures; no service touched.

## Result

Fixed cell R-C1s210 (C_in 64, C_out 64, k3, 32x32, B8), s226 flags. All 48 draws dispatch the SAME instance
(cutlass_tensorop_s1688fprop_optimized_tf32_64x64_32x5_nhwc_align4), so nothing here is a dispatch effect.

| family | n | rho min | rho max | median | within spread | exceed rate |
|---|---|---|---|---|---|---|
| F1 gaussian | 12 | 6.9645 | 9.0359 | 7.6131 | 1.297 | 12/12 |
| F2 heavy-tail t(3) | 12 | 8.2688 | 13.9206 | 9.7195 | 1.684 | 12/12 |
| F3 scale sweep 0.01-10 | 12 | 0.0797 | 70.4259 | 4.0070 | 883.50 | 6/12 |
| F4 spatially correlated | 12 | 2.4890 | 3.0310 | 2.6847 | 1.218 | 12/12 |

Frozen rule fired SAMPLING_DOMINATES (S_all 883.5 >= 1.975), but the clause fired on F3, which sweeps the scale
coordinate by design. The substantive readings:

1. **Scale is a first-order coordinate, with a measured slope.** rho rises monotonically with x_std inside F3
   (log-log slope 0.968 over x_std 0.01 -> 10, four decades; the slope is estimated on 12 points at 4 scale levels,
   3 seeds each, and 3 points per level cannot separate level from seed — declared as a scaling estimate, not a law).
   frac_over goes 0.0 / 0.0 / 0.41 / 0.75 across the four scale levels. This is the s90/s91 scale boundary
   reappearing on a fresh shape and a fresh population, and it now has an exponent.
2. **Family is a second coordinate at fixed scale.** At x_std ~1, F1 gives 7.61 and F4 gives 2.68 (2.84x lower,
   spatially correlated inputs are more forgiving). F2 at the same nominal variance gives 9.72 (1.28x higher).
   Family and scale are not interchangeable: F4's 2.68 sits inside F3's unit-scale band (7.17-8.83) only by being
   2.7x below it, while F2's 9.72 is above that band.
3. **The s226 interval was a lower bound by ~4.3x.** Pooled over F1/F2/F4 at fixed scale the spread is
   5.59x (2.489 -> 13.921), against s227's 1.58x over 16 Gaussian seeds. So the census's per-task
   rho carries an input-sampling interval that 16 Gaussian seeds under-measure by about a factor of four.
4. **Exceedance is family- and scale-conditional.** 12/12 exceed at 1e-4 for F1, F2, F4; 6/12 for F3 (the three
   smallest-scale levels pass: rho 0.080/0.083/0.087). So "conv exceeds at 1e-4" is a statement conditional on
   weight/input scale, not a property of the shape.

K1 same-process repeat bit-identical 48/48; K2 anchor deterministic 48/48; K3 F1 median / s226 median = 1.020
(the fresh Gaussian family reproduces the recorded population).

## Column consequence

rho ships as rho(shape, flags, input family, scale) with a measured interval, not as a shape scalar. The interval
for Gaussian inputs is ~1.3x, for the pooled declared families ~5.6x, and the scale axis is a power law with
exponent 0.97. The 16.8x dgrad span (s224) is now bracketed: 5.6x of it is reachable by sampling alone
at this cell, so the sampling explanation is live but not sufficient; the discriminating test is named in s229.

Non-claims: one shape, one arch, one flag config, one torch build; timing not claimed; the F3 slope is estimated
on 12 points across 4 scale levels (3 seeds each) and is not yet a calibrated law; heavy-tail t(3) is one
parameterisation of "wider".
