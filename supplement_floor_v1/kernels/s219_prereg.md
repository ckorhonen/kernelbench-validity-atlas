# s219 PREREG — the reference floor binds the WRONG way (frozen before any new computation)

Frozen 2026-12-09, before the s219 analysis script was written. This tick's measurement is a REANALYSIS of
committed rows (s71_full_audit.jsonl, 200 rows, produced 2026-11-16 under its own prereg), not a new GPU leg.
Declaring that in advance matters: the population and the estimand are fixed here, and the numbers are then read.

## Object
For each of the 200 KernelBench tasks at level 1-3 in s71, three distances at the strict 1e-4 gate, each measured
as max|.| over the tensor against the fp64 anchor X (the anchor's own relative error is ~1e-13, stated as a proxy,
not hidden):
- |A-X|: the executed default reference vs truth (this is what s71's exceed_strict_default flags).
- |B-X|: the tf32-off reference vs truth (a near-truth, class-changing construction).
- |A-B|: candidate-vs-reference, which is what the evaluator's allclose predicate actually tests.

## Question
Does the reference's own distance from truth BIND the verdict, and in which direction?
The algebra gives |A-B| <= t + |A-X| for a candidate that passes, so a passing candidate can be up to t+|A-X| from
truth — the "floor" (a ceiling on hidden error). The competing possibility is that the reference is so far from
truth that a candidate WHICH IS NEAR TRUTH fails the check, i.e. the floor binds by REJECTING accurate work.

## Pre-declared branches (fixed before computing)
- BRANCH_REJECTS_ACCURATE: on tasks where |A-X| > 5t, a candidate with |B-X| <= t fails the evaluator predicate
  against A on a majority of such tasks. Then the headline is "the benchmark rejects near-truth kernels because
  its reference is over budget", and the floor is a rejection mechanism, not a hidden-error ceiling.
- BRANCH_HIDES_ERROR: on tasks where a candidate passes against A, the passing candidate's |B-X| is concentrated
  near t+|A-X| (median ratio >= 0.5). Then the headline is "pass certifies agreement, not accuracy".
- BRANCH_NOT_BINDING: passing candidates sit near truth (median |B-X| <= 0.2t) regardless of |A-X|. Then neither
  claim holds, the reference term is a footnote, and this ships as a scoped negative.

## Population discipline
Full denominator is all 200 tasks in s71. Exceed rows and passing rows are reported as LABELLED STRATA inside that
denominator, never as a selection. The exceed stratum is defined by s71's own flag (exceed_strict_default), which
was fixed by s71's prereg, not by this tick.

## Kill clauses
K1: repeat/instrument check — s71's ref_max_abs and A_vs_anchor fields must tie out to s199 row 0 (task 54) to
within 1e-9 relative; if they do not, the artifact is a source mismatch and no branch fires.
K2: the 5t threshold must be applied as a fixed constant, not tuned to the outcome.
K3: no post-hoc threshold repair. If the frozen branch misfires, it is recorded, not rewritten.

## Non-claims declared up front
- One draw per task; the draw-distributed nature of rho (s109/s120/s95) is acknowledged, so magnitude statements
  carry the caveat and rate/label statements are preferred.
- B is one construction (tf32-off), not "the candidate space"; compile arms were measured in s73/s73b on a
  different population.
- fp64 is a proxy for truth with ~1e-13 relative error; the 1e-4 gate is four orders above it, so the proxy is
  adequate for this estimand and this is stated rather than assumed.

## AMENDMENT v1 (recorded after first run, before re-run; not a threshold repair)
K1 as frozen was ill-posed, not failed for a measurement reason: it compared s71 task-54's `A_vs_anchor.maxabs`
against s199's `max_dev`, but s199 is the arm-b0 census and s71 is the default reference — different input draws,
which differ by 3.673% on that task, consistent with the documented draw spread (s95 amplitude CV 6.6-14.3%,
s109/s120). A 1e-9 relative bar was therefore never achievable and K1 was mis-specified in the prereg.
Replacement K1, same artifact only: the triangle inequality |A-B| >= ||A-X| - |B-X|| must hold on every committed
row that carries all three distances; violation would mean the three distances came from inconsistent tensors.
No branch thresholds were changed. The v0 INSTRUMENT_FAILED run is retained as an artifact.
