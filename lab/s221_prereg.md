# s221 PREREG — 24h-E1 as a realization-conditioned boundary (frozen before any run)

Date: 2026-12-10. Commit this file before executing `lab/s221_e1_realization_boundary.py`.

## Object

The October-parked 24h-E1: the elementwise-triad latency-to-bandwidth edge, now run as a boundary over a
**realization axis** rather than shape alone. Reflection 62 committed this as the return to the atlas.

## Arms (realization axis, declared)

- R1: default reference (torch eager, TF32 allowed as the environment defaults).
- R2: tf32-off reference (TF32 disabled at matmul/cudnn flags).
- R3: fp64-anchor realization (fp64 compute, cast back to fp32 output).

All three realize the same mathematical triad `out = a*x + b*y` at the same shapes. The axis is the realization,
held fixed: shape lattice, dtype fp32, layout contiguous.

## Shape lattice (monotonicity first, then bisection)

Vector length N swept over a doubling ladder 2^12 .. 2^27 with the byte budget held per element fixed.
For each N, measure achieved bandwidth for each arm. The boundary of interest: the N at which achieved bandwidth
saturates (the latency-to-bandwidth transition).

## Procedure

1. Monotonicity check on achieved BW vs N for each arm. If non-monotone, report the non-monotonicity as wave
   interference data and bisect on the largest monotone run only.
2. Locate the saturation N per arm by bisection between the last sub-peak point and the first saturated point.
3. Compare saturation N across arms.

## Kill clause (pre-declared)

If the saturation N is identical (within the measured variance band) across all three realizations, the
realization axis is **not** a coordinate for elementwise work; the atlas stays shape-only and that scope is stated.

## Secondary (declared, not a branch)

- Record achieved BW peak per arm to check whether the peak itself is realization-dependent.
- Record per-arm variance across repeats (n>=5) so the variance field is mandatory per policy P2.

## Artifacts

results/s221_e1_realization_boundary.jsonl (per shape x arm), s221_analysis.json (monotonicity, bisection, kill
evaluation). Script: lab/s221_e1_realization_boundary.py. Run on spark GB10; results copied back.

## Non-claims

One arch, one environment, one draw per shape per arm. No clock locking available (user perm). No claim about
non-elementwise families.
