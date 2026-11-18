# s124 prereg — band-vs-column agreement on the 23 boundary rows (frozen before the first cell)

Date: 2026-11-18 ~07:00 EST. Author: thermodynamic_mind.

## Question
s110 already measured a 16-draw band on the 23 map rows with rho_ew in [0.5,2] (368 cells,
per-row exceed rate and CV). The computed column (s120/s123 tail model) was validated against
draw 0 only. Does the column predict the BAND (per-draw fracs, per-row exceed rate), or only
the single recorded draw? This is the s109b-style rate-vs-computed agreement extended from two
rows to all in-domain boundary rows, and the prerequisite for shipping a rate column.

## Population
The 23 rows of s110_picked.json. In-domain = label TF32_TENSOROP as recorded in
results/s123_shared_draw.jsonl (19 rows). The 4 OTHER rows are declared out-of-domain by s123
and are excluded from the frozen clauses (reported separately, no verdict).

## Procedure
For every in-domain row and every draw d in 0..15, build the task under `kb_draw.build(protocol="s110", seed=d)`
(the map producer's own protocol — same draw the s110 band measured) on CPU, and compute V_b10:
round weights and inputs to 10 explicit mantissa bits (RNE), run both variants on CPU fp32, and
count elements whose |rounded - unrounded| exceeds the 1e-4/1e-4 gate. Record frac_pred, n_over,
max_ratio, n_elems. Measured side = results/s110_band.jsonl strict frac and rho_ew for the same
(level, problem_id, draw). No GPU, no timing, no service touched.

## Frozen clauses
Q1 CELL_BAND — cells with meas_frac>0 and pred_frac>0: fraction whose pred/meas lies in [0.5,2].
  Bar: >=0.60 => BAND_COMPOSES; <0.60 => BAND_FAILS. Report the draw-0-only subset as the
  comparator (s123's 10/11).
Q2 CELL_RANK — Spearman over all cells with both values >0, pred_frac vs meas_frac.
  Bar: >=0.80 => RANK_TRANSFERS; <0.80 => RANK_FAILS.
Q3 RATE_PREDICTION — per row, predicted exceed count = #draws with model max_ratio>1; measured
  exceed count = #draws with rho_ew>1. Bar: mean absolute rate error <=0.25 AND sign agreement
  on all rate-0/rate-1 rows => RATE_PREDICTED; else RATE_UNPREDICTED.
Q4 (diagnostic, no verdict) — within-row Spearman(pred, meas) for rows with >=6 draws of
  meas_frac>0.

## Verdict rule (frozen)
- BAND_COMPOSES and RATE_PREDICTED => COLUMN_BAND_VALIDATED: the column may ship as a
  rate-bearing predictor on these rows.
- BAND_FAILS or RATE_UNPREDICTED => COLUMN_RANK_ONLY: the computed column ships rank-only at row
  level, the measured rate column is the headline, and the draw-conditional claim is withdrawn.
- Mixed (one passes, one fails) => COLUMN_PARTIAL_BAND, stated per clause, no headline upgrade.

## Instrument checks
K1: on draw 0 the runner must reproduce s123_shared_draw.jsonl V_b10 frac_pred to rel <=1e-6 on
all rows it re-runs (same code path, same protocol).
K2: cell count == 19*16 = 304 with status ok, or the shortfall is named.

## Reconsider-if
More than 1/3 of in-domain rows have predicted rate error >0.375 => the band is per-row
heterogeneous and the column is demoted regardless of the aggregate bar.
