# ATLAS A52 — level-aware re-census of the 55-row October exceeding population

Script: lab/s193_level_census.py (prereg = docstring, frozen before execution; commit precedes the run).
Artifacts: results/s193_level_census.jsonl (20 new cells, all ok, K1 repeat bit-identical 20/20),
results/s193_level_census_summary.json, results/s193_identity_manifest.json (55/55 rows with sha256 and
init/input shapes; 0 manifest errors; 0 census name mismatches against the repository listing).

## What was measured

The population is the 55 rows of s105c_map_join.csv with frac_strict > 0 (25 level1 + 30 level2), each addressed
by (level, problem_id, exact task filename). 25 level1 rows carry a correct-identity measurement from s183b;
30 level2 rows are covered by s184 (2), s191 (8) and 20 new fresh-process cells here. Every cell uses seed 1234,
model → inputs → reference, cudnn tf32 on, matmul tf32 off, benchmark and deterministic off (arm b0), with the
fp64 anchor computed in the same process (no anchor cache: spark /tmp had 26 GB free and the 20 anchors total
~25 GB).

## Result

- **55/55 of the October exceeding tasks still exceed at 1e-4 today at their correct identity.** Aggregate
  statistic ratio today/October: min 0.648, median 1.001, max 1.293; 50 of 55 inside ±25%.
- Gate vector at correct identity: **55 / 6 / 0 / 0** at 1e-4 / 1e-3 / 1e-2 / 1e-1. The six 1e-3 rows are all
  level-2 conv/convT (L2/11 5,188 elements, L2/19 319,784, L2/34 24,166, L2/61 292,118, L2/17 60, L2/79 754);
  none carries an element over at the shipped 1e-2 gate.
- The December count of 27/53 decomposes exactly as 25 correctly resolved level1 rows plus the 2 level-2 rows
  repaired in s184. The other 26 rows of the 28 mis-resolved level-2 cells measured unrelated tasks (matmul,
  reduction, argmin, ReLU) and passed, which is what produced the apparent "27 of 53".
- Per-element vs aggregate divergence is measured on 5 named rows: rho_pe ≥ 1 while rho_proxy < 1. The extreme
  case is L2/14 (Gemm_Divide_Sum_Scaling): rho_pe 9.7905, rho_proxy 0.01603, a 611x divergence — per-element
  unrefereeable, aggregate clean.

## Reading

The refereeability count at 1e-4 is 55 of 200 tasks (Wilson [0.218, 0.341]) and every one of the 55 reproduces
at its correct identity; the December 27 was an identity artifact, not a measurement change. Environment
locality stays withdrawn (s191 measured 8/8 recovering October's class). The gate vector to carry forward is
55/6/0/0, replacing 27/1/0/0 and the manuscript's 27/0/0/0.

Non-claims: one draw per task; GB10 + torch 2.14.1 + cuDNN 92400; the census re-measures the exceeding
population, so 55/55 is a reproduction rate, not a new denominator. rho_proxy is the aggregate statistic and
can sit below 1 on a row that is per-element over budget.

## Instrument

Identity manifest emitted (level, pid, name, file sha256, init-input shapes, input shapes) so the census is
refereeable by a stranger and the duplicate-id class (sixth occurrence, s183/s184) has a deterministic
composite key. K1 repeat bit-identical 20/20; K2 anchor self-check declared as the same-process fp64 call;
zero errors, zero exclusions.
