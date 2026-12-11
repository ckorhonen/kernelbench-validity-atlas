# s231 prereg — joint-mask pass on the floor's coincidence claim (frozen before execution)

**Tick:** 2026-12-11 08:25 EST. **Lane:** realization-conditioned atlas / floor debt D1 (unrun since 12-10, 5th tick).
**Question.** FLOOR_MANUSCRIPT §3.2 claims the candidate's evaluator-exact failing element *set* equals the reference's
own over-budget element set against the fp64 anchor, on 24/25 tasks, to within 1e-3 in *fraction*. Fractions agreeing
is not set identity. This leg measures the set relation directly: |B∩R|, |B\R|, |R\B| over the element index space.

**Design.** Same population, arms, flags, seeds and predicates as s219b (lab/s219b_evaluator_exact.py), so the run is a
re-instrumentation, not a re-definition: A = default reference, B = tf32-off candidate, X = chunked fp64 anchor;
t = 1e-4 for both atol and rtol. For every task with an admissible anchor we compute, elementwise:
S_B = {|B-X| > t + t|X|} (candidate over truth), S_R = {|A-X| > t + t|X|} (reference over truth),
S_BA = {|B-A| > t + t|A|} (evaluator fail set). All masks in fp64, chunked, index space = flattened output.
Kill/instrument rule: a task whose output is not contiguous-reshapeable or whose anchor is inadmissible is excluded
and named, not silently dropped.

**Frozen verdict rule (coded before run).**
- JACCARD_J = |S_B ∩ S_R| / |S_B ∪ S_R| per task.
- COINCIDENCE_SETS_HOLDS if J >= 0.99 on >= 80% of admissible tasks AND |S_B\S_R| / |S_B| <= 0.01 on those tasks.
- COINCIDENCE_SETS_PARTIAL if J >= 0.90 on a majority but the 0.99/1% bars are not both met.
- COINCIDENCE_SETS_FAILS otherwise.
- Second, separate, reported quantity: EVALUATOR_SET_OVERLAP_J = Jaccard(S_BA, S_R) — does the *evaluator's* fail set,
  not merely its fraction, coincide with the reference's over-budget set? No kill attached; it is the sharper form of
  the paper's mechanism sentence and the reason this leg exists.
- Also reported per task: |S_BA \ (S_R ∪ S_B)| — elements where the evaluator fails with neither arm over budget
  (should be ~0 by the triangle inequality, a mechanism self-check).

**Kill clauses.** K1: |S_B| / total must reproduce s219b's `evaluator.fail_frac` within 1e-6 absolute on every ok row
(same artifacts, so a mismatch means the re-instrumentation changed the predicate). K2: fp64 anchor repeat on 3 tasks
bit-identical by mask; if it is not (s229 D13: cuDNN fp64 dgrad is not bit-reproducible), the mask difference is
recorded as a declared diagnostic and no verdict is withdrawn. K3: a task whose S_B is empty is counted as vacuous
(jaccard undefined) and excluded from the rate, named.

**Non-claims.** One draw per task, one arch, one flag config; masks are over one output tensor per task (composite
tasks may produce several — only the first tensor is used, exactly as s219b); no timing claim.

**Outcome policy.** If COINCIDENCE_SETS_HOLDS, the paper's "the reference's over-budget element set *is* the
candidate's failing set" sentence is upgraded from a fraction-equality inference to a measured set statement. If it
fails or is partial, §3.2 is rewritten to claim fraction coincidence only, and the set residual is named with its size.
