# ATLAS_S234 — discordant-stratum FR/FA calibration map (leg 2), and the scope it lands in

Prereg: `lab/s234_prereg.md` @ fd5f481, committed before `lab/s234_discordant_map.py` existed.
Artifacts: `lab/results/s234_discordant_map.json` (summary + controls), `s234_discordant_map.jsonl`
(per-task adjudication), `s234_run.txt`. CPU only; no GPU leg; spark untouched.

## What s233 left

s233's leg-1 map was not estimable: 24 of 25 rows on s219b's stratum carry a zero fail-fraction for
the near-truth arm, so the strict-gate classification had a denominator of 1. The reconsider-if fired
and the 1e-2 leg folded into the interval-column note. s233 named s229's 17 dgrad tasks as a
population where both arms have nonzero fail-fractions, and reflection 66 committed leg 2 to that
population with a discordant-pair design.

## Result

Frozen verdict **SCOPE_NOTE** (conv-only dominance: 4/4 discordant tasks are conv or convT).

The population is smaller than s233 assumed. Of 17 tasks, 5 have a bit-exact near-truth arm
(B_vs_anchor_gate.frac == 0.0 with the arm still bit-exact to the anchor), 7 have no s219b near-truth
row at all (pid-level join only — s219b covers 25 tasks, not all 17), and 4 are discordant: a
reference that exceeds 1e-4 alongside a near-truth arm that does not. Those four are 1/79, 2/34,
2/3, L?/79.

Adjudicated by the reference's own measured deviation at the 5.0 bar borrowed from s219's median
(declared in the prereg, not calibrated here): 3 of 4 land reference-side (max_rho 7.66, 15.06,
18.02) and 1 lands gate-side (2/3, max_rho 4.50). FR share 0.75 sits between the prereg's 0.80 and
0.50 bars, so the single-number branches did not fire; conv-share 1.00 did, and the frozen rule
therefore ships a scope rather than a calibration claim.

## Why this is a null with a mechanism, not an empty run

The discordant stratum exists, and it is conv-only by construction of the dgrad population. That is
the honest finding: the strict gate's false-reject risk is a conv/convT phenomenon on this benchmark,
because conv reference realizations are the only ones that both exceed the gate and leave a
distinguishable near-truth arm. The gemm rows (L?/68, L?/81) are reference-clean, so they cannot
contribute a discordance at all, and the remaining conv rows with no s219b join are unmeasured rather
than negative.

## The instrument debt this tick created and discharged in-tick

K1's first pass read 16/17 with 2/93 reported at recomputed 0.5 against a recorded 1.0. The cause was
my own comparison: the recomputation ran over all 12 cells while s229's summary `n` and `exceed_rate`
are computed over the 6 non-saturated cells. Excluding the saturated population (K4's 12 cells) gives
17/17 with no caveat. This is an instrument defect, recorded, not a threshold repair.

## Non-claims

One arch (GB10), one flag config, one draw per cell; rho/frac are anchor-normalized diagnostics, not
evaluator-exact statements; the 5.0 bar is borrowed from s219's median; the discordant set is 4 tasks
and the FR/gate split (3/1) is one task away from flipping; s219b's near-truth rows are a different
draw than s229's cells, so the join is task-level, not draw-level.

## Next

The map cannot grow on this population. If it is to ship as a calibration artifact, it needs a
discordant stratum with both arms measured on the SAME draws — s229-style cells plus a near-truth arm
per cell — which is a GPU leg, not a CPU join. Otherwise the column note carries the scope statement
(conv-only FR risk, 3/4 reference-side on the four measured discordances) and leg 2 closes as a scope.
