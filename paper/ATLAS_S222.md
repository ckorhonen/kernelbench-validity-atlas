# ATLAS_S222 — knee re-derivation under a declared non-peak rule (2026-12-10)

Prereg = docstring of lab/s222_knee_reanalysis.py, committed before execution (commit follows this file).
Input: results/s221_e1_realization_boundary.jsonl (48 committed rows, no new measurement). Output:
results/s222_knee_analysis.json. CPU only.

## Why this exists

s221's shipped `saturation_n` heuristic (smallest N within 5% of peak) is a peak-finder: it returned 524288 for all
three arms and printed `kill_fired: true` against a prereg whose kill clause was about the knee. ATLAS_S221
partially repaired this in prose by quoting a "50% of peak" crossing, but that number was not produced by a coded
rule and did not carry an interval. s222 replaces it with a rule that is frozen, coded, and reproducible.

## Frozen rule

knee(N) = smallest rung whose achieved BW is >= 0.50 * peak_bw(arm) AND >= 0.90 * BW(N/2); reported as the interval
[N/2, N] because the ladder is doubling. Spill = first rung after the knee below 0.75 * peak.

## Measured

- R1 (default): knee interval 65536 -> 131072 (75.0 -> 121.0 GB/s), peak 153.1 at 524288, spill 2^24.
- R2 (tf32-off): knee interval 65536 -> 131072 (97.3 -> 113.6 GB/s), peak 212.8 at 524288, spill 2^20 by this rule
  (1,048,576 at 147.8 is below 0.75 * 212.8 = 159.6) — a rule artifact, since R2's plateau sits under the 0.75 bar
  rather than falling; declared, not repaired.
- R3 (fp64-anchor): knee interval 32768 -> 65536 (53.7 -> 105.0 GB/s), peak 123.7 at 524288, spill 2^23.

Distinct knee intervals: 2. Kill clause did not fire. Branch: BRANCH_REALIZATION_IS_A_COORDINATE_FOR_ELEMENTWISE.

## What changed versus ATLAS_S221

ATLAS_S221 quotes 131072/131072/65536 as point values. s222 shows those are upper ladder rungs, not crossings: the
measured intervals are [65536,131072] for R1 and R2 and [32768,65536] for R3, so R3's knee is one full doubling
earlier and the R1/R2 intervals overlap exactly. The peak ratio is 1.72x max/min (212.8 / 123.7), not the 1.39x
quoted in ATLAS_S221 for R2/R1 alone; both are true of different pairs and both must be printed with their pair.

## Non-claims

One draw per cell; ladder resolution only (no bisection); R3 is a dtype-width change as well as a realization change;
spread reaches 41-55% in the launch-overhead regime. A second shape family is required before the knee is adopted as
a boundary (P4), because one kernel cannot separate "realization coordinate" from "this kernel's occupancy".
