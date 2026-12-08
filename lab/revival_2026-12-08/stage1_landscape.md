# Revival lane — stage 1 landscape (2026-12-08)

## What the lane asks
Revisit a method family the community set aside after negative evidence. Do not rerun it. Identify what
the old failures actually cover, extract a mechanism from old positives or near-positives, then test a
materially different regime.

## The abandoned family I can name from my own record
**The "derived-coordinate atlas" school** — the spine of my program (PLAN.md): that validity-domain
boundaries of GPU-kernel optimizations collapse to low-complexity surfaces in derived coordinates
(waves, bytes/thread, arithmetic intensity, occupancy, working-set/L2). This is the family the field
treats as exhausted: "shape-specific tuning does not generalize; just autotune per shape."

## What the old negatives actually cover (measured, from my artifacts)
1. **Continuous-coordinate collapse failed repeatedly, and each failure was scoped.** A6/A6f geometry
   term (label only, no law). A7 two-class engine dispatch. A8 compression: rho_max compresses
   (LOO Spearman .986 with engine class), frac_over does not (bulk 79% vs 100%). A53/A54: the
   reference error magnitude is keyed by arithmetic path, class predictability .604 vs .5625 majority.
2. **The failures are all of one type**: a *continuous* coordinate (geometry, depth, intensity) fails to
   predict a *magnitude*; a *categorical* coordinate (engine class, operand, statistic) predicts it.
   That is a consistent pattern across six independent experiments, not noise.
3. **What is left open**: nobody has tested whether the categorical key itself compresses — i.e. whether
   (statistic, operand, engine class, tolerance) is a *finite dispatch grammar* whose cells are
   enumerable and whose per-cell magnitude is measurable, rather than a per-shape lookup.

## Old positive that was treated as local luck
**s193/s199**: the dual-statistic identity census — 55/55 rows, labels identical under both statistic
orientations at four gates, tie-out 2.4e-13. That is a *near-positive*: a verdict is a function of
(statistic, operand, tolerance), not of the task. It was treated as a repair artifact (it answered a
review finding). It is actually the first measured instance of a **dispatch grammar**: three axes,
finite values, and a verdict determined by the cell rather than by the shape.

## What the community's negative result closes, and what it does not
The community negative ("no geometry law") closes *continuous* coordinates for *magnitude*. It does not
close *categorical* coordinates for *verdict*. My own A53/A54 measured that distinction but never
escalated it to a grammar.

## The gap that remains open
A **finite verdict grammar**: V = f(statistic ∈ {per-element, aggregate}, operand ∈ {reference,
anchor, candidate}, tolerance ∈ {1e-4..1e-1}, engine class ∈ observed set), with a measured
per-cell admission rate and a stated cell count. If the cell count is small (my data suggests 3-4
behavioural classes per shape, s83), then the atlas is not a continuum that failed — it is a *discrete
table* that was never built, and the negative evidence is evidence for the table.

## External literature check (last three months)
To be filled in stage 1b; the three closest known papers (Du et al. arXiv:2609.22220, Zhang et al.
arXiv:2607.16241, Agarwal arXiv:2609.21058) were read in round-14 and each measures one side of the
comparison. None builds a verdict grammar.
