# Triage — revision v5 (sXHf96H6DORESECy) rejected at stage=revision, 2026-12-05T19:58:40Z

Review: `lab/rejection_review_sXHf96H6.md` (4,596 chars). Verification: `lab/results/s172_review_verify.json`
(s172, CPU, committed rows only, frozen before computation).

## Disposition of the review

The review is correct on every arithmetic point I could check, and its structural instruction is decisive.

| # | Finding | Status | Evidence |
|---|---|---|---|
| F1 | "4% stability" quotes fitted endpoints; observed medians spread 8%/10%; conv full ladder reaches 9.95 at c=1 | CONFIRMED | s172 R1: conv linear sub-ladder 4.5438–4.9199 (8.28%), full ladder max 9.9452; gemm 6.9444–7.6079 (9.56%); fitted endpoints 4.666→4.850 / 7.366→6.991 |
| F2 | Hard-subset AUCs are four tasks per split with different membership, not one five-task subset | CONFIRMED | s172 R2: split A {2/100,2/48,2/93,+1}, split B {2/100,2/48,2/77,+1}, union 5; each AUC n=32 on its own 4 tasks |
| F3 | Brier 0.036564/0.030553, improvements 0.000800/0.000697 | CONFIRMED exactly | s172 R3: 0.036563950/0.030553478; 0.000800180/0.000696522 |
| F4 | p-hat's location and spread must be defined, distinct from residual RMS | CONFIRMED (prose defect) | s172 R4: mu = median ln(rho_ew) over draws, sigma = stdev ln(rho_ew) over draws, dimensionless; s168's sigma_meas is an output-unit RMS |
| F5 | One conv task and one GEMM task differ in output size, depth, weights, nonlinearity: matching one coordinate leaves those uncontrolled | CONFIRMED in principle; partially answered by measurement | s173: holding task/weights/shape/engine fixed and moving only batch gives ms ratios 0.937–0.994 (median .960/.964) over 4x N, so the ratio is not an N artifact. Family attribution still needs >=2 tasks per family |
| F6 | Near-constant block-RMS CV is compatible with stationarity but does not establish it | CONCEDED | the sentence "means the error field is spatially stationary rather than patch-structured" must be withdrawn or replaced with "is compatible with" |

## Structural instruction accepted

> retain a concise, explicitly anchor-diagnostic draw-rate clarification and its intervals, consolidate its
> supporting records in an appendix, and remove the new scaling and spatial-mechanism claims from this revision.

So v6 is a *narrowing*, not another expansion:

1. Keep: §3.9's verdict-as-draw result (s169 5/23 flips, band screen 4/5 + 0 FP), the per-task rate with a
   Wilson interval, the held-out demotion of the probability column (s170 RATE_ONLY), the corrected
   four-task-per-split hard-subset statement, the named mu/sigma definitions, and an appendix holding
   s169/s169b/s170/s170b records.
2. Remove from the revision: the extremum scale-invariance claim, the family constants (4.7/7.2), the regime
   coordinate as a "law", and the spatial-stationarity sentence. These become ONE follow-up submission with
   defined estimands, restricted domains, uncertainty, and task-vs-family separation (s173 already supplies
   the task-effect control; a second task per family is still owed).
3. Fix the abstract so it advertises only the accepted contribution plus the draw-rate clarification.

## Behaviour rule

No repair round without a stated-policy recomputation first (adopted after round-19). This triage is that
recomputation: every reviewer number was reproduced from committed artifacts before any prose was touched, and
nothing in the review challenges a measurement I made — it challenges what the prose claimed the measurements
established.

## Next

LEAD next tick: execute v6 (prose narrowing, one-pass regen of manuscript/provenance/manifest/audits, package
verified from inside the unpacked zip, resubmit as a revision of the accepted paper with the API rule for
accepted papers: paper_id carried, no previous_submission_id).
