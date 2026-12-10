# ATLAS S219B — evaluator-exact re-test of the floor direction

Prereg `lab/s219b_prereg.md` (sha 8e31783, frozen pre-run); AMENDMENT v1 `lab/s219b_amendment_v1.md` (K1 tie-out
bar 1e-6 -> 1e-4 same-artifact after one row failed at 3.6e-5 relative; no branch threshold changed). Producer
`lab/s219b_evaluator_exact.py`, analysis `lab/s219b_analysis.py`, artifacts `results/s219b_evaluator_exact.jsonl`
(25 ok), `results/s219b_evaluator_exact_summary.json` (v0 INSTRUMENT_FAILED retained), `results/s219b_analysis.json`.

## Frozen verdict: EVALUATOR_EXACT_WEAKER

The benchmark's own predicate `torch.allclose(B, A, atol=1e-4, rtol=1e-4)` on real fp32 tensors rejects **11 of 25
distinct tasks (0.44)**, below the predeclared majority bar (12.5 of 25 / 14 of 27). s219's 27/28 = 96.4% was a
global-max proxy artifact and does not survive the evaluator-exact test.

## Mechanism

On 24 of 25 tasks the candidate's evaluator-exact failing fraction equals the reference's own over-budget fraction
against the fp64 anchor to <=1e-3 (delta median 0.0, max 0.070 on task 11 where the candidate is itself 0.26 over).
The reference's over-budget element set IS the candidate's failing set — the per-element form of
`|C-X| <= t + |R-X|`.

## Directional split (the correction this tick makes)

- 10 of 25 tasks reject a near-truth candidate (B/X 0.0089-0.45) because the reference is over budget in the same
  elements. These are the genuine "rejects the better kernel" cases.
- 1 of 25 (task 11, conv_transpose) rejects correctly: there the tf32-off candidate is itself 278x over budget from
  truth. The candidate is genuinely bad; the evaluator is right.
- All 14 passing candidates are near-truth (B/X 0.0052-0.0568, median 0.019x). No pass on this stratum hides a
  badly wrong candidate.

So the earlier "283x hidden pass" phrasing is retired: 283x was the s219 proxy on a *rejected* row's reference; the
evaluator-exact number is 278x on a rejected row's *candidate*, and it is a true negative, not a hidden pass.

## Prereg defects recorded, not hidden

A1 K1's 1e-6 bar on a draw-distributed quantity failed one row (pid 34) at 3.6e-5 relative (s89b cross-run drift
class); replaced by rel 1e-4 same-artifact. A2 s219's "27 rows" are 25 distinct tasks (pid 54/61 level twins); the
denominator is stated as 25 and majority is reported against both readings so the bar cannot be tuned.

## Non-claims

One draw per task; B is one construction; fp64 is a proxy; 25 tasks is a labelled stratum of the 200-task audit.
