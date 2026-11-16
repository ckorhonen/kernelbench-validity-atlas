# s118 prereg — calibration of the shipped count interval against draw-level data (M3)

Frozen before execution. CPU only, committed artifacts.

## Question
Post 11 ships 82/191 with a Wilson interval [79.339, 84.584] computed as if the 191 rows were independent
Bernoulli draws. 180 of those rows are single-draw diagnostics. This leg asks whether the interval is
calibrated against the draw-level variation that s110 actually measured on 23 rows, and verifies the
shipped arithmetic.

## Population
results/s110_band.jsonl, sha256 e8305ee19dd44281e01b7bb94d6af867251e89fa02fbcfe7c398f80771b44ba8
(23 tasks x 16 draws = 368 cells). Published interval from results/s110_analysis.json.

## Statistic
1. Exceed predicate: strict.rho_ew > 1.0 at the 1e-4 gate. Per-row exceed rate r_i over its 16 draws.
2. Per-draw count C_d = sum_i 1[exceed at draw d]; observed variance across the 16 draws.
3. Binomial variance under row independence at the measured rates: sum_i r_i (1 - r_i).
4. Design effect DE = var_obs / var_binom.
5. Independent Wilson recompute for n=191, k=82.3125, z=1.96; compare to the published bounds.
6. Design-effect-adjusted interval with n_eff = 191 / DE (and the point unchanged).

## Prediction (frozen)
DE <= 1.25: the draw-level variation is close to binomial and the shipped interval stands.

## Kill / falsifier
DE > 1.25 means the shipped band is understated by at least sqrt(DE) in half-width; the correction is
reported as a measured scope on the published interval, not a retraction of the point.

## Controls
K1: sum of per-row exceed rates reproduces s110's sum_exceed_rate 13.3125.
K2: the recomputed Wilson bounds match the published ones to relative 1e-6.
K3: 368 cells, 23 rows asserted.

## Branch codes
BRANCH_INTERVAL_CALIBRATED | BRANCH_INTERVAL_UNDERSTATED | INVALID

## Non-claims
Draw variation is measured on 23 selected rows, not on all 191; DE is a lower bound on the population
design effect if selection favoured stable rows.
