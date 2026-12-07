# ATLAS_A53 — the reference error profile's intercept is family-conditional; the variance-space "floor" is an extrapolation

Date: 2026-12-07 (tick s194/s194b). Prereg: `lab/s194_log_refit.py` docstring, committed 927ffda before the run.
Artifacts: `results/s194_log_refit.json`, `results/s194_log_refit_ladders.csv`, `results/s194b_deep_floor.json`.
CPU only, committed rows (s186_weight_condition.jsonl 15 cell-arms × 5 rungs; s168_scaled_sweep.jsonl deep rungs).

## What was asked
The follow-up paper's profile is sigma^2 = A^2 + (B c)^2 with A a floor. s192 V3 showed the recorded fit
objective (sigma^2 on c^2) weights the saturated top of the ladder and over-predicts the smallest rung by
9.13x/3.54x/22.89x on three cells. This leg refits in log space (relative residuals), reports per-rung
residuals, and asks whether A is identified by data or extrapolated.

## Frozen outcome and its defect
Frozen clauses returned **INTERCEPT_IDENTIFIED_KEEP_A** (P3 on 10/15, P1 6/15, P2 5/15). P3 is degenerate
where the model fits exactly: when RMS_best = 0.0 the 1.1x A-band collapses to a point and A=0 is excluded by
floating-point noise. **D1 recorded**; the substantive reading below does not rest on P3.

## Measured (log-space refit, relative residuals)
| cell | arm | M0 bottom-3 RMS | M1 p | log-space A | variance-space A (s186) | A ratio |
|---|---|---|---|---|---|---|
| conv L2/25 | w1 | 0.0656 | 0.736 | 3.22e-07 | 7.66e-06 | 23.8x |
| conv L2/25 | w025 | 0.0610 | 0.957 | 4.79e-08 | 1.20e-06 | 25.1x |
| conv L2/25 | wr | 0.0591 | 0.939 | 1.01e-07 | 8.53e-06 | 84.4x |
| conv L2/32 | w1 | 0.1082 | 0.951 | 5.44e-07 | 7.63e-06 | 14.0x |
| gemm L2/40 | w1 | 0.0000 | 1.000 | 8.33e-10 | 0.0 | — |
| gemm L2/95 | w1 | 0.0080 | 0.997 | 2.29e-08 | 4.02e-07 | 17.6x |
| convT L2/77 | w1 | 0.00007 | 1.000 | 3.16e-09 | 2.79e-08 | 8.8x |

The log-space A is 9-84x below the variance-space A, and the log-space model predicts the bottom rung within
1.0-1.1x on 13/15 cell-arms. So the recorded fit's A is an artifact of weighting the saturated top, as s192 said.

## Deep-ladder test (s168, declared post-hoc in s194b)
Structural argument stated before reading: zeroing the weight scale removes the multiply-accumulate terms, so
reference and anchor execute the same bias-only path and sigma(0)=0 by construction. A positive A is curvature
unless a measured rung at or below it exists.

- **conv L2/25**: sigma falls to 2.01e-08 at c=2^-12, i.e. 5.0x below s194's A median (1.01e-07) and 380x below
  the variance-space A. Slope 0.977 (r2 0.9996) over 2^-12..2^-4 with sigma/c spread 1.16 => proportional over
  two decades; above 2^-4 the output saturates (tanh) so sigma plateaus. **Floor refuted.** Deep refit A=1.58e-08
  with RMS 0.555 and the profile interval including 0 => intercept not identified.
- **gemm L2/95**: slope 0.820 with sigma/c rising 3.14x at the bottom. Deep refit over 7 rungs: A=2.17e-08,
  B=2.96e-05, RMS 0.005, bottom prediction 1.01x, interval excluding 0. **Floor identified** at 2.2e-08 — four
  decades below the top rung, and 1.01x from the deepest measured point (2.26e-08).
- conv L2/32 has only two deep rungs (0.5, 1.0), so no deep test; gemm L2/40 and convT L2/77 are exactly
  proportional (A ≈ 0, RMS 0.000).

## Reading
The two-term profile is **family-conditional**, not universal. A floor is identified where the ladder reaches
it (gemm L2/95, A≈2.2e-08, 0.5% fit over seven rungs); on conv the error is proportional over the measured
domain and the top plateau is a saturation of the output magnitude, not an error floor. The paper's A (from
the variance-space fit) is 380x above conv-25's measured floor and must not be quoted as an observed floor.

## Consequence for the repair round (mechanical)
1. §3.2/§5 profile sentence becomes: sigma is proportional to the weight scale over the measured ladder on conv
   (slope 0.977, sigma/c spread 1.16 over 2^-12..2^-4) and exactly proportional on gemm L2/40 and convT L2/77;
   a representation floor is identified only on gemm L2/95 (A=2.17e-08, RMS 0.005 over 7 rungs).
2. Retire "3/5 cells with an unvalidated intercept" in favour of "intercept identified on 1 of 5 cells, refuted
   on conv L2/25, and A≈0 on two cells".
3. The 4x weight-rescale "relative invariance" is homogeneity of a proportional law, not evidence for two
   sources (s192 F4 already conceded this; this leg supplies the measurement).
4. Non-claims: down-scaling only; conv-32 deep test absent; one weight condition per arm; sm_120 rev 423217d.
