# ATLAS_S219B — the evaluator's own predicate rejects on 11/25, not 27/28; the mechanism is exact and the proxy over-rejected

Prereg lab/s219b_prereg.md (frozen pre-run, commit 57fb1b1); AMENDMENT v1 lab/s219b_amendment_v1.md (K1 rel bar
1e-6 -> 1e-4 on a draw-distributed quantity, one row at 3.6e-5; denominator 27 rows -> 25 distinct tasks, two
level-2 twins sharing pid 54/61 with level-1 rows). Artifacts: results/s219b_evaluator_exact.jsonl (25 ok),
s219b_evaluator_exact_summary.json (v0, INSTRUMENT_FAILED retained), s219b_analysis.json (amended). GPU leg on
spark GB10, ~8 min, one draw at seed 0, venv untouched.

## Frozen verdict
**EVALUATOR_EXACT_WEAKER.** torch.allclose(B, A, atol=1e-4, rtol=1e-4) — the benchmark's own call on real fp32
tensors — returns False on **11 of 25** distinct tasks (0.44), below the majority bar (13 of 25 / 14 of 27). The
maxabs proxy in s219 over-rejected: s219 said 27/28 = 96.4%, the evaluator says 11/25 = 44%. The floor-direction
claim survives as a real, quantified rejection but must be restated at the evaluator-exact rate.

## The mechanism is exact, and it is the opposite of a proxy artifact
On 24 of 25 rows the candidate's evaluator-exact failing fraction equals the reference's own over-budget
fraction against the fp64 anchor to within 1e-3 (delta median 0.0, e.g. 54: 0.0410654 vs 0.0410627; 17: 0.5185372
vs 0.5185327; 34: 0.3183370 vs 0.3183362). The candidate fails on precisely the elements where the reference
itself is over budget. This is the |C-X| <= t + |R-X| structure made per-element: the reference's over-budget set
IS the candidate's failing set. The one row that differs (pid 11, delta 0.070) is the one where B is itself
0.264 of truth, so B contributes its own failures too.

## Why the proxy over-rejected
s219 tested `|A-B|_max <= t*(1+|A|_max)`, a single global-max condition. The evaluator is per-element with
`|A|` as the local reference value. On rows where the worst element of A-B sits where |A| is small, the global
proxy trips; the per-element predicate does not, because most of A's over-budget elements coincide with B's (B
tracks A closely: B_vs_anchor frac is 0 on 23 of 25 rows). The two statistics answer different questions and s219
conflated them — the same statistic-class lesson as s199/s192, now on the candidate side.

## The hidden-error ceiling is real and large where it applies
Among the 14 rows that pass evaluator-exact, one (pid 65, Conv2d_AvgPool_Sigmoid_Sum) passes with B at
**283x over the 1e-4 budget against truth** (B_vs_anchor maxabs 283x t), because A is over budget in the same
places. Median passing B_over_t is 0.158, but the tail is unbounded in principle. So both halves of the s219
question are real: the benchmark rejects accurate kernels on 11/25, and it certifies agreement-not-accuracy on
the rest, with at least one measured row where a pass hides a 283x deviation from truth.

## Scope and non-claims
One draw (seed 0, s71 protocol); tf32-off is one near-truth construction, not the candidate space; the fp64 anchor
carries ~1e-13 relative error, four orders below the gate; 25 tasks is the strict-exceed-and-fails stratum inside
the 200-task denominator, not a selection. The 283x figure is one row, stated as a named instance, not a rate.

## Consequence for the paper
The contribution restates at the evaluator-exact rate: on 11/25 strict-exceed tasks the benchmark's predicate
rejects a candidate that is within 0.02x of truth, because its reference is over budget on the same elements;
on the delivered slice it passes a candidate up to 283x from truth. Both directions are measured, both are
per-element, and both are outside v3's claim set (v3 counts reference exceedance, not candidate outcomes).
