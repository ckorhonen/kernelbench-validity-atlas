# ATLAS s230 — the within-task rho interval saturates on scale (0.32x / 0.92x across a 1000x scale ladder)

Prereg 3e3ee22 (docstring = prereg, committed before execution). Artifacts: `lab/results/s230_scale_family.jsonl`
(64 rows), `s230_scale_family_summary.json`, `s230_rows/` (64 per-cell files, s228 D8 convention). GPU on spark from
`~/kb-lab`, 64 fresh processes, 0 failures, 0 saturation cells, no service touched.

## Frozen verdict

`INTERVAL_SATURATES` — max G 0.916 <= 1.5. Per-task G (spread at x_std 100 / spread at x_std 0.1): L2/26 0.324,
L2/16 0.916. The within-task rho interval does not grow with input magnitude across a 1000x ladder; it shrinks
(L2/26: 9.56 -> 4.41 -> 2.96 -> 3.10) or is flat (L2/16: 3.23 -> 3.30 -> 2.95 -> 2.96).

## Measured substance

- **Magnitude is a first-order coordinate, as a median shift, not as a spread.** F1 median rho per scale: L2/26
  0.118 / 3.919 / 41.744 / 367.628; L2/16 0.443 / 4.327 / 41.950 / 375.726. Log-log slopes 1.150 and 0.977 — the
  s228 synthetic-cell slope (0.968) transfers to real composite dgrad tasks, so rho is proportional to input
  magnitude with an exponent near 1 at fixed shape. This is the first cross-task replication of s228's scale law.
- **Family is a second coordinate at fixed scale, and its effect decays with scale rather than vanishing.** F1/F4
  median ratio L2/26: 9.00 (0.1) -> 4.13 (1.0) -> 2.70 (10) -> 2.84 (100); L2/16: 3.10 -> 2.84 -> 2.82 -> 2.74.
  At the census scale (1.0) the family effect is 4.1x / 2.8x, matching s229's F1-median/F4-median 2.61x on these
  tasks. D11 (family x scale unseparated) is discharged in the direction that matters: family and scale are
  separable, and family's effect is bounded above by ~9x at the smallest scale tested.
- **Instrument stable.** One compute instance in all 64 cells (sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32...,
  compute share 0.12-0.16); K1 64/64 bit-identical; K4 engine-stable. K2 fp64 anchor repeat 0.0 — s229 D13's
  non-determinism of the composite fp64 dgrad path reproduces at 0/13 controls, so it is a property of the path,
  not of a particular seed.
- **K3 tie-out.** F1 at x_std 1.0 vs s229's task median: 1.74 (L2/26), 1.50 (L2/16). The new seeds sit higher than
  s229's, which is consistent with the interval being a sampling property, not a stable per-task constant.

## Reading

The column consequence changes shape. s229 said the per-task rho ships as an interval with a sampling-explained
floor and an unattributed >=10.4x residual. s230 says the interval's WIDTH is a bounded function of (family, scale)
and does not inflate as magnitude grows, while its LOCATION moves with magnitude at exponent ~1. So the census
column can ship a declared interval ceiling plus a magnitude-scaling term — but the >=10.4x census span remains
unexplained, because that span is across tasks at the census's own scale, and s230 measured only within-task spread.

## Non-claims

2 tasks, one arch, one flag config, one torch build, one input family pair; timing not claimed; rho is arithmetic
error against an fp64 anchor; scale is applied as a post-draw multiplier so distribution shape at large magnitude is
untested; the 9.56x spread at x_std 0.1 (L2/26) rests on n=8 with the smallest rho near 0.02, where the 1e-4 absolute
floor of the rho denominator dominates.

## Debts touched

D11 (family x scale) DISCHARGED for these two tasks. D10 (F3 slope with 12 seeds/level) partially answered: the
slope replicates at n=4 per level on two tasks (1.15 / 0.98) but the per-level seed count is still below D10's bar.
D13 (fp64 anchor non-determinism) reproduced at 0/13. D12 (saturation flag) instrumented and fired 0/64.
