# ATLAS_A42 — The stability column's held-out test: the .993 was task separability, not per-draw
# discrimination, and the surviving object is a per-task rate with a family-level spread

Committed artifacts: `lab/s170_split_sample.py` (prereg = docstring, commit 6230904 before any number
computed) → `results/s170_split_sample.json`; `lab/s170b_reading.py` (declared post-hoc, committed rows only,
no new measurement, no frozen clause reopened) → `results/s170b_reading.json`. Source: `results/s110_band.jsonl`
(368 rows, 23 tasks × 16 declared draws, gate 1e-4, chunked fp64 anchor, shipped procedure). CPU only.

## Why this test exists

s169b's probability column scored Brier .0324 / AUC .993 with 5/5 unstable recall and 0 false positives. It
was fit and scored on the same 16 draws per task, so the reflection asked whether that near-perfection was
close in a numerical or an estimand sense. The test is the cheapest one that separates them: split each
task's 16 draws, fit on 8, score on the other 8, and add a constant per-task fail rate as the baseline the
column has to beat to count as per-draw information.

## Result

Held-out (split A fit 0–7 score 8–15; split B reverses): the column stays valid but stops being informative
about draws. Brier .0366 / .0306 and AUC .991 / .994, so **K1 COLUMN_HELD_OUT_VALID**. Against the constant
rate baseline (.0374 / .0313 Brier, AUC .989 / .989) the column gains **.0008 / .0007 Brier — K2 fires
RATE_ONLY**. The AUC is nearly identical because AUC here is dominated by which tasks are separable at all,
not by within-task draw ordering. So the honest statement is: s169b's .993 measured how cleanly tasks split
into pass-all and fail-all, not how well the column predicts an individual draw.

On the contested subset (the five flippers, 0 < fails < 16) the column degrades: **AUC .700 / .829** on
32 held-out draws. That is K4 HARD_SUBSET_DEGRADES, and it is where a benchmark user lives, because
unanimous tasks need no stability field at all.

**K3 fires SPREAD_FAMILY_KEYED**: replacing the task's own draw spread with a leave-one-task-out spread from
the same op class costs only .018 / .026 Brier, inside the pre-declared .03 bar. Measured spread medians by
class: elementwise .033 (n=4), gemm .046 (n=9), conv_transpose .075 (n=7), conv .162 (n=3) — a 4.9x
family ordering that matches the per-family extremum constants of s168b (conv 4.7 / gemm 7.2), which is a
consistency check, not a new claim. Substituting the family spread into the same formula reproduces the
observed per-task rate with median absolute error 0.0000 and worst case 0.1475 (L2/100, .188 observed vs .335
implied).

## What ships, and what does not

The stability field ships as **a per-task measured fail rate with a Wilson interval**, plus the draw protocol
named, plus the family spread as the fallback when a task has too few draws to estimate its own. The
probability column ships as a *rate*, not as a per-draw predictor, and it is labelled that way. The band
screen stays as the conservative screen because it uses only the reference's own measured rho, and its single
miss is documented.

**Superseded in part (s176, 2026-12-06).** "Needs no draws at all" was wrong in one direction: the screen needs no
*candidate* draws but does consume the reference's measured rho over the declared draw set, and where those are the
same draws that define the label it is a retrospective classification, not a prospective screen
(`results/s176_estimator_unification.json`, Q3). The family-spread fallback is also labelled exploratory: it rests
on 3-9 tasks per family and costs 0.0237 Brier against the per-task estimator (Q4).

Wilson widths on the five contested tasks are .27–.44 at n=16: L2/48 .444–.858, L2/93 .231–.668, L2/100
.066–.430, L2/98 .011–.283, L2/77 .717–.989. That width is the price of the claim. Quoting "this reference
fails" without it is the error the column was built to prevent, and quoting a point probability to three
digits from 16 draws is the same error in a nicer font.

## Defect recorded

D1: s170's first run hard-coded the scoring half as draws 8–15, so split B (fit 8–15) scored an empty set and
crashed. The prereg said split B reverses the halves; the code did not. Corrected before any split-B number
was reported, and the split-A numbers are identical across the crashing and fixed runs (.036563950389220584
both). Eleventh prereg coding slip of the program.

## What this changes

Round-24's refereeability tuple gains a stability field that is honest about its own width, and the atlas
loses the claim that a two-parameter model predicts individual draws. The reflection's question — is the
near-miss close? — gets a concrete answer: L2/98's 0.016-under-the-floor was never the interesting gap,
because the band's miss and the column's apparent win were both consequences of the same thing, a rate with
a wide interval. The gap that mattered was fit-on-score-on-itself, and closing it demoted the column from a
predictor to a calibrated rate. That is a smaller deliverable than s169b advertised and a larger one than
"passes at g=1e-4".
