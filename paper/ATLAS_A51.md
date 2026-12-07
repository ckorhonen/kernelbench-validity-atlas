# ATLAS_A51 — task-identity repair: the eight "dispatch flips" were wrong-task artifacts

Date: 2026-12-07 (tick after t1ItAWDKJaID54zW rejection).

## The defect

s180/s181/s182/s183/s183b/s184/s185 resolved tasks with
`find_task(pid) = sorted(glob(level*/<pid>_*.py))[0]`, which always returns level1 when a level1 twin exists.
The October census (s71) enumerated level1 and level2 explicitly and recorded (level, problem_id, name).
Verified this tick from committed records (lab/s192_review_verify.py -> results/s192_review_verify.json):
28 of the 53 December rows resolved to a different task than the census row they were labelled with, and all
eight rows called "dispatch flips" are census level-2 conv/convT tasks whose level-1 twins are matmul,
reduction, argmin, ReLU and similar. The October population is 55 rows = 25 level-1 + 30 level-2; the 53
December rows are 25 level-1 (correct) + 28 level-2 (wrong), with 2 of the 28 later repaired level-aware in s184.

## The measurement (s191, prereg aaa3f35 frozen pre-run)

Correct-identity re-measurement of the s181 population (8 FLIP + 2 CTRL), level-aware loader, fresh process
per cell, seed 1234, arm b0, chunked fp64 anchor of the same task. Frozen verdict **ENVIRONMENT_LOCALITY_
WITHDRAWN**: E1 (today <0.1 with recorded >=0.9) = 0/8; E2 (recorded class recovered) = 7/8; R1_PASS (both
CTRL rows reproduce). Wall 208.5 s.

| task | recorded rho (proxy) | December wrong-task rho | correct-task rho_proxy now | rho_pe | exceed 1e-4 |
|---|---|---|---|---|---|
| L2/4 Conv2d-Mish-Mish | 1.9808 | 0.0016 | 1.6511 | 2.7827 | yes |
| L2/47 Conv3d-Mish-Tanh | 2.0860 | 0.0020 | 1.9985 | 2.8860 | yes |
| L2/48 Conv3d-Scaling-Tanh-Multiply-Sigmoid | 0.9315 | 0.0007 | 0.9910 | 1.1911 | yes |
| L2/52 Conv2d-Activation-BatchNorm | 2.0851 | 0.0000 | 1.7719 | 3.3198 | yes |
| L2/16 ConvTranspose2d-Mish-Add-Hardtanh-Scaling | 1.6598 | 0.0246 | 1.6274 | 2.0788 | yes |
| L2/17 Conv2d-InstanceNorm-Divide | 3.2767 | 0.0640 | 3.3912 | 11.4298 | yes |
| L2/2 ConvTranspose2d-BiasAdd-Clamp-Scaling-Clamp-Divide | 2.2515 | 0.0247 | 2.0639 | 3.0613 | yes |
| L2/10 ConvTranspose2d-MaxPool-Hardtanh-Mean-Tanh | 0.9064 | 0.0323 | 0.8171 | 1.0464 | yes |

Reading: every one of the eight tasks exceeds at 1e-4 today, at the class October recorded. The reference did
not change its engine across environments on this population; the December programs measured a different task
under the same numeric id. The 27/53 census therefore understates: the eight rows that were counted as
non-exceeding (fp32-accurate) are, at correct identity, eight more exceedances.

## Secondary verification (same script, CPU, committed rows)

- V2: dedupe s183b gives 51 distinct pids / 25 exceeding; adding the two level-2 rows of s184 gives 53 tasks /
  27 exceeding; aggregating gates over that union gives **27/1/0/0**, because L2/79 records 754 elements over
  at 1e-3. The manuscript's 27/0/0/0 reads the unrepaired summary.
- V3: the fit objective is sigma^2 on c^2 (a = A^2, b = B^2 to 1e-9), so R^2 weights the largest scales.
  Prediction/measurement at the smallest ladder scale c = 2^-8: conv-32 9.13x, gemm-95 3.54x, conv-25 22.89x
  (w025 30.13x); 10 of 15 cell/arm fits over-predict that scale by more than 2x. The fitted A is not an
  observed floor.
- V4: c_star_spread's within-family evidence is a single pair (conv-25 vs conv-32) and conv-25 is the cell
  whose fit is rejected (R^2 0.43). No family-level claim survives.
- F4 (argument, not measurement): 0.25 is 2^-2, an exact binary exponent shift, so exact relative invariance
  under it is homogeneity, not evidence for a two-source mechanism.

## Consequence

The follow-up's central claim (environment locality: 27/51 vs 55/55) is withdrawn by measurement. What survives
of the December work: the gate-indexed census is dispatch-conditional in the recorded population, the
per-element vs aggregate statistic distinction is real (CTRL rows: proxy 1.87 vs per-element 4.66), and the
two-term profile fits 3 of 5 cells with an unvalidated floor. The repair is a level-aware re-census of the 28
level-2 rows plus a refit on sigma(c) in log space; the manuscript narrows to the corrected census.
