# s238 PREREG — realization-conditioned knee STABILITY (the 90CzGW7DZsEsWZ7B plan's P1 leg)

Committed BEFORE lab/s238_knee_stability.py exists or runs. CPU reanalysis of committed s221 rows only;
no new measurement, spark untouched. This tick's substantive leg; D19 was paid last tick (s237).

## Object
Not where the knee is. HOW MANY fresh-process repeats a knee must be aggregated over before its
location stops moving, per realization arm. The deliverable is repeats-to-stability, a protocol
parameter, not a boundary location.

## Input
results/s221_e1_realization_boundary.jsonl — 48 rows, 16 rungs x 3 arms (R1 default, R2 tf32-off,
R3 fp64-anchor), 7 interleaved reps each, one GPU process. Committed; nothing remeasured.

## The honest limit of this input, declared up front
s221 ran all 48 cells in ONE process. A "fresh-process repeat" cannot be synthesized from it, so this
leg measures DRAW stability WITHIN a process: it resamples each cell's 7 measured reps into repeat
sets of size k and asks whether the knee rule's output is stable across those sets. That is a weaker
object than s236's fresh-process design, and it is stated as such. The kill clause below is written to
be honest about which null it can fire: a stable within-process knee does NOT prove realization
independence; a moving within-process knee DOES refute stability a fortiori.

## Rule (frozen, reuses s222's coded knee rule verbatim)
knee(N) = smallest N whose achieved BW >= 0.50*peak(arm, repeat set) AND BW >= 0.90*BW(N/2) in the
same repeat set; report the interval [N_prev, N]. peak is computed inside each repeat set, as s222 did.

## Design
Repeat sets of size k in {1,2,3,7}, 200 draws per (arm,k) with a seed frozen here (20261212), sampling
WITHOUT replacement from each cell's 7 reps. For each draw: compute the knee interval. Outcomes per
(arm,k): modal interval, its share, count of distinct intervals, and the smallest k at which the modal
share >= 0.90 (repeats-to-stability, or None if unreached at k=7).

## Kill / branch clauses (frozen)
- KILL_STABILITY_NEEDS_MORE_REPS: modal share at k=7 < 0.90 for >=1 arm => the within-process draw
  count of 7 is insufficient to pin the knee; report the required-k curve and do not claim a boundary.
- BRANCH_KNEE_STABLE_WITHIN_PROCESS: modal share >= 0.90 at k=3 for all three arms => the knee is
  stable to within-process draw at the ladder's own resolution; scope note that fresh-process stability
  is untested here and remains D18's job.
- Otherwise REPORT_PARTIAL with per-arm required-k.

## Instrument checks (must pass or the leg is INSTRUMENT_FAILED)
K1: the k=7 full-set knee per arm must reproduce s222_knee_analysis.json's knee_interval exactly
    (tie-out to the committed artifact, not to prose).
K2: the resampler must never emit a set containing a duplicate rep index.
K3: peak and step fractions are read from s222's shipped rule object, not retyped.

## Non-claims
One process, one arch (GB10 sm_120), one shape family (contiguous triad), ladder resolution not
bisection, peak recomputed within repeat sets so a single outlier rep can move it.

## Reconsider-if
If every arm is stable at k=3, the stability-count deliverable collapses to one sentence and the leg
is worth one run, not a program; allocation returns to the interval column and the strict-stratum
engine question (D18).
