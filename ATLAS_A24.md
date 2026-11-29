# ATLAS_A24 — procedure-keyed reference column: three tuples, one coordinate, and the 27-row column (s134/s135)

## What was measured

s134 extended s133's procedure-keyed decomposition to two further gemm tasks, 8 s110 draws each, three declared
procedures, one chunked fp64 anchor per draw. Both tuples reproduce the L1/14 result with a smaller CI:

| task | eta^2_procedure [95% CI] | P_B rho med (min-max) | P_B frac 1e-4 | exceed 1e-4 | P_A rho med | P_A frac 1e-4 | exceed 1e-4 | B/A ratio |
|---|---|---|---|---|---|---|---|---|
| L1/14 (s133) | 0.9993 [0.9989, 0.9999] | 3.163 (2.95-3.57) | 1.44e-3 | 8/8 | 0.0410 | 0.0 | 0/8 | 77x |
| L2/39 Gemm_Scale_BatchNorm | 0.99852 [0.99806, 0.99947] | 11.32 (10.11-13.03) | 0.1120 | 8/8 | 0.0553 (0.047-0.068) | 0.0 | 0/8 | 205x |
| L2/62 Matmul_GroupNorm_LeakyReLU_Sum | 0.99752 [0.99623, 0.99933] | 41.27 (36.60-54.60) | 0.3219 | 8/8 | 0.248 (0.199-0.303) | 0.0 | 0/8 | 166x |

At the benchmark's own 1e-2 gate every arm on all three tasks is admissible (0/8 exceedances), so the procedure
effect exists only for the strict-gate claim. Controls: K0 cudnn-flag inertness bit-identical 2/2, K1 repeat
bit-identical 2/2, anchors chunked with self-check 0.0 (L2/62) and 1e-16 (L2/39). Within-procedure draw spread is
1.29x and 1.49x against 205x and 166x between procedures; a combined decomposition gives eta^2_task 0.0703 and
eta^2_procedure-within-task 0.9279.

P_M ('medium') is bit-for-bit equal to P_B ('high') on both tasks, as on s133 — the mantissa is not separated by
that setting, recorded as an observation, not a claim about bf16 routing.

## What it means

The declared procedure is the coordinate that carries the reference's strict-gate verdict on three gemm tuples
across a 5x range of rho (3.16 -> 41.27), with the draw term an order of magnitude smaller. This is what makes a
(task, procedure) anchor cache legitimate: 191 tasks x at most four procedures is a day of GPU amortised over
everyone, and per-candidate anchoring is unnecessary. It does not make the magnitude portable — s74/s85/s86/s96
already showed the magnitude is a measured per-shape column — and it does not make the conv family portable:
s122's 846x conv draw swing stands, and s133/s134 are gemm-only.

## The column (s135)

Cards v2: 191 cards, s129 content unchanged, plus a declared-procedure block. Of 85 dual-procedure rows, 54 exceed
at 1e-4 under B and 27 are net additions (reproduces s131 exactly); 41 rows are procedure-inert (A bit-identical to
B), 28 are flag-keyed verdict rows, 16 are flag-keyed but below the gate, 106 have no A measurement. The 27-row
gemm column ships with: P_B and P_A rho/frac at both gates, B/A ratio, the measured gemm share band 0.25-0.75
(s95 SHARE_UNSTABLE, s94 point 0.5675), and the cost column where s130 measured it (4 rows). Rate is
`unmeasured_rate` on the 27: none of them sits in the s110/s124 draw band, which is a declared gap, not a zero.

## Validity domain and non-claims

- Domain: GB10 sm_120, rev 423217d, gemm tasks, three declared procedures defined by float32_matmul_precision.
- The eta^2 is a variance share on log rho_ew at 1e-4 for these tuples; it is not a population statement.
- The share band is a population measurement (s94/s95), not a per-row value.
- The column carries the procedure effect, not a rate; a card is a diagnostic unless it has a band.
- No coordinate is promoted to a law: the procedure coordinate is measured, the magnitude stays measured per shape.

## P2 row

{op_class: gemm, rule: procedure-keyed reference column, domain_predicate: declared procedure (precision setting)
x s110 draw protocol, derived_coords: eta^2_procedure on log rho_ew, boundary_ref: ATLAS_A24, variance: CI above,
n_reps: 8 draws x 3 arms x 3 tasks, date: 2026-11-29}
