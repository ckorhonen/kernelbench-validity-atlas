# ATLAS A16 — the computed column tracks the draw BAND, not just draw 0: 159/176 cells in band, exact exceed classification on 304 cells, and the one row that misses carries all 16 of its magnitude misses

Date: 2026-11-18 (tick #s124). Artifacts: lab/s124_prereg.md (frozen pre-run, commit a8067b8),
lab/s124_band_model.py, lab/s124_analysis.py, results/s124_band_model_sh{0..3}.jsonl (304/304 ok),
results/s124_summary.json, results/s124_ship_table.json. CPU only on spark (torch 2.14.1+cu130, GB10 host,
no GPU context, 4 shards x 5 threads, ~7 min), `kb_draw.build(protocol="s110")` as the only draw constructor.
Measured side = the s110 band artifact (results/s110_band.jsonl, 16 draws x 23 rows), so prediction and
measurement share each draw.

## Why this leg exists

s110 measured the 16-draw band on the 23 boundary rows in November; s123 validated the computed column
against draw 0 only. The open question was whether the column predicts the band or only the single recorded
draw — the difference between shipping a point and shipping a rate. The 4 OTHER rows (L2/48, L2/100, L2/93,
L2/26) stay out of domain by s123 and out of the frozen clauses here; they are unchanged.

## Q1 — cell band (frozen bar 0.60): 0.9034, and 0.99375 away from L2/95

Of 176 cells with both a positive prediction and a positive measurement, 159 land inside [0.5,2] = 0.9034
(pass). All 17 out-of-band cells are named: 16 are L2/95 (ratios 18.08-23.36 across every draw except none
inside), 1 is L2/98 draw 10 at 5.0x (0.00488 predicted against 0.000977 measured — a one-element difference
at n=1024). Excluding L2/95 the rate is 159/160 = 0.99375. The draw-0 comparator is 10/11 = 0.9091, so band
agreement is not worse than draw-0 agreement: the column does not decay off the draw it was fitted on.

## Q2 — cell rank (frozen bar 0.80): 0.9806

Spearman over the 176 positive cells = 0.9806 (pass). The model orders per-draw fracs across rows and draws.

## Q3 — rate prediction (frozen bar MAE <=0.25, all rate-0/rate-1 rows agreeing): exact

Predicted exceed rate (model max_ratio>1 per draw) equals measured exceed rate (band rho_ew>1 per draw) on
all 19 rows: MAE 0.0, no sign disagreements. Fractional rates reproduce exactly — L2/98 1/16 = 0.0625,
L2/77 15/16 = 0.9375. At cell level the gate-crossing classification is tp 176 / fp 0 / fn 0 / tn 128: on
304 cells the model never calls an exceedance wrong, and never misses one.

## Q4 (diagnostic) — within-row tracking and the width of the band

Within-row Spearman for the 9 rows with >=6 nonzero measured draws: L2/15 1.000, L1/81 0.999, L2/35 0.988,
L2/25 0.985, L2/68 0.974, L2/10 0.964, L2/77 0.948, L2/53 0.921, L2/81 0.850; L2/95 0.365 (the scale row),
L2/98 below the n>=6 gate. The band is genuinely wide on some rows — measured frac CV 1.04 (L2/25), 1.04
(L2/35), 1.01 (L1/11), 3.87 (L2/98) — and the model reproduces that width rather than averaging it away.

## Verdict and consequence

COLUMN_BAND_VALIDATED (Q1 pass, Q2 pass, Q3 pass). The prereg's reconsider-if (>1/3 rows with rate error
>0.375) did not fire; no row exceeded 0.0 error. So the column may ship as a rate-bearing predictor on these
rows: the measured rate with its Wilson bound is the headline, and the computed rate is the cross-check that
agrees with it cell for cell. L2/95 remains the one row where magnitude is ~20x over on every draw while its
exceed classification is right — the s122b 14.01-bit scale term, now shown to be a stable row property rather
than a draw artifact (its frac CV is 0.065, the tightest in the set).

The count interval is untouched: 82.3125, [79.339, 84.584], design effect 0.496 (s118). What changes is the
row schema: a boundary row can carry a computed rate, so the 19 in-domain boundary rows move from "measured
only" to "rate, measured + computed cross-check". The 180 diagnostic rows are unaffected and remain declared.

## Declared instrument defect

The runner stored `k1_rel_s123 = None` whenever s123's reference frac was exactly 0.0 (falsy), so 8 zero-frac
rows read as instrument failures in v0 of the analysis. The analysis now recomputes K1 from the artifacts
(ref==0 requires got==0): 19/19 rows, rel 0.0, bad list empty. v0 artifact kept; this is the fifth slip of the
prereg-coding class recorded in this program, and it did not change a verdict.

GB10/sm_120, torch 2.14.1+cu130. CPU-only leg; no GPU context, no service touched.
