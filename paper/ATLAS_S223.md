# ATLAS_S223 — second shape family for the elementwise realization knee (2026-12-10)

Prereg = lab/s223_prereg.md, committed b4e54ce BEFORE the script ran. Script lab/s223_e1_family2_boundary.py;
defect re-derivation lab/s223b_evenonly_reanalysis.py (committed rows only, no new measurement).
Artifacts: results/s223_family2_boundary.jsonl (48 rows, 48/48 correctness-passed, 0 errors),
results/s223_knee_analysis.json, results/s223b_evenonly_analysis.json. GB10 sm_120, torch 2.14.1+cu130, spark.

## Why this exists

s222's knee rested on one kernel, and P4 forbids adopting a boundary from one family because "realization
coordinate" and "this kernel's occupancy" are confounded. s223 measures a second family in the same coordinate
(bytes touched) so the confound can be separated.

## Family 2 as measured

Strided transpose-copy (`y = x.t().contiguous()`), fp32, square 2D working set, ATen copy engine, 2 arrays at
8 bytes/element (vs the triad's 5 at 20), zero arithmetic intensity. Arms R1 default / R2 tf32-off / R3 fp64-anchor.

## Measured (frozen rule, all rungs)

- R1: knee [262144,524288] (184.1 -> 373.4 GB/s), peak 373.4, spill 2^20 by rule.
- R2: knee [65536,131072] (75.2 -> 148.3 GB/s), peak 290.9, spill 262144.
- R3: knee [32768,65536] (32.9 -> 89.0 GB/s), peak 171.1, spill 131072.

Three distinct intervals => kill A did not fire; realization is a coordinate in this family too. Overlap with
family 1's [65536,131072]/[65536,131072]/[32768,65536]: R2 and R3 overlap, R1 does not => 2 of 3, so the frozen
branch is BRANCH_KNEE_IS_FAMILY_LEVEL, not BRANCH_KNEE_IS_KERNEL_SPECIFIC.

## Defect found in my own ladder, reported not hidden

Odd-k rungs realize n = 2^k as a square of side 2^((k-1)/2) PLUS a remainder row of half the square's size, so
those rungs are two differently-shaped copies, not one rung of one shape. The artifact is visible in the rows:
at k 12-21, R1 even-k mean BW is 87.3 GB/s against odd-k 169.9 (ratio 0.51), because the half-size remainder row
is a smaller, differently-coalesced copy averaged into one number. R3 shows no such alternation (76.1 vs 75.9),
which is consistent with the defect being a launch/coalescing artifact of the small side rather than a physics
difference.

s223b re-derives the knee restricted to even-k square-only rungs under the same frozen rule: R1 moves to
[65536,262144], R2 to [65536,262144], R3 to [16384,65536]. All three then overlap family 1, so the family-level
verdict holds under the defect-free reading as well. R1's knee is NOT stable across the two readings
([262144,524288] vs [65536,262144]) and must be quoted as defect-sensitive; R2 and R3 intervals are stable in
their upper rung.

## Non-claims and standing caveats

One draw per cell; no clock lock; ladder resolution only, no bisection; spread reaches 2.08 (R1) and 3.38 (R2)
relative in the launch regime, so those rungs carry no boundary information. R2 is inert for a pure copy, so the
arm-ordering test in this family is carried by R1 vs R3 alone. Cross-family comparison is in bytes touched, not
kernel identity; the two families are not the same work and the overlap statement is about the ladder index only.

## What is adopted

The knee is adopted as a FAMILY-LEVEL ladder interval for elementwise-family work on GB10, with the realization
arm named in every quote and the R1 interval marked defect-sensitive. No bisection is claimed; the boundary is a
ladder interval, and the next boundary claim still requires the instance-keyed census overlay before any number
of this class is quoted in aggregate.
