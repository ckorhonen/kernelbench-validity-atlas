# ATLAS_S238 — realization-conditioned knee STABILITY (within-process draw)

Prereg lab/s238_prereg.md @ cfee67c (committed before the script existed). CPU reanalysis of committed
s221 rows; no new measurement. Artifacts: results/s238_knee_stability.json, results/s238_margin_sensitivity.json.

## Verdict (frozen clause, executed as written)
**BRANCH_KNEE_STABLE_WITHIN_PROCESS.** All three arms return modal share 1.000 at every k in {1,2,3,7}
(200 draws each, seed 20261212), one distinct interval per arm at every k, null share 0.000, and
required_k = 1. The knees are the s222 intervals: R1/R2 [65536,131072], R3 [32768,65536]. Instrument:
K1 reproduces s222's knee_interval exactly on all three arms, K2 zero duplicate-index violations,
K3 fractions read from s222's shipped rule object (0.50/0.90).

## Why the rule could not see anything, recorded not repaired
This is the same structural weakness s236 recorded for the accept bit, and it is now confirmed for the
knee: the 7 measured reps per cell carry essentially no variance. Per-cell BW min equals max at every
rung in the committed rows, so a resample of those reps is the same point regardless of k — the modal
share of 1.000 is a property of the input, not evidence about realization. The stability count is real
but uninformative here, and I am not going to dress it as a finding.

## What the margin sensitivity DOES say (the useful part)
Recomputed per-rung margins against each arm's own peak show the knee rule's decisions are not
marginal in the way that would make draw noise matter:
- R1: rung 65536 sits at 0.490 of peak (just below the 0.50 bar), rung 131072 at 0.790 with a 1.613x
  step. The knee is one bar-crossing away from a tie; the step condition is far from satisfied.
- R2: 65536 at 0.457 / 131072 at 0.534 with a 1.168x step — the knee sits where both conditions are
  simultaneously near their bars (0.534 vs 0.50, 1.168 vs 0.90 is far), so R2's interval is the most
  fragile of the three to a BW shift of ~10%.
- R3: 32768 at 0.434 / 65536 at 0.849 with a 1.957x step — the bar crossing happens at 65536 with a
  large margin; the R3 interval is robust.
So the honest statement is: the knee is stable to within-process draw at this ladder's resolution,
with R2's interval carrying the least margin (both conditions within 10% of their bars) and therefore
the first candidate to move under a fresh-process measurement.

## What this leg does NOT establish
Fresh-process stability is untested — s221 ran all 48 cells in one process. The prereg declared that
limit before the run. The within-process null is exactly the case the prereg's KILL clause was written
not to fire on, and the reconsider-if fires: the stability-count deliverable collapses to one sentence,
so the leg is worth one run, not a program. Allocation returns to the interval column and D18 (engine
alternation n>6 on the strict stratum), which needs fresh processes and is the only remaining route to
realization variance.

## Non-claims
One process, one arch (GB10 sm_120), one shape family (contiguous triad), ladder resolution not
bisection, peak recomputed within repeat sets.
