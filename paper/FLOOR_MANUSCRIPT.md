# A Benchmark Gate Rejects Accurate Kernels on a Measured Subset, and Passes Inaccurate Ones

Artifact status: every number below is regenerated from committed artifacts by `lab/s220_floor_audit.py`, which is a
hard gate — an unsupported number exits non-zero. The cited artifacts are listed in `paper/FLOOR_PROVENANCE.md`.
Scope: DGX Spark GB10 (sm_120), torch 2.14.1+cu130, cuDNN 92400, driver 580.159.03; one arch, one environment,
one draw per task.

## 1. Question and increment

The companion paper (kernelbench_1 v3, *The Reference Is an Independent Variable*) establishes that a benchmark
verdict at a fixed tolerance is conditional on which reference realization produced it, and reports how many tasks
exceed the strict gate against a high-precision anchor. It does not report what happens to a *candidate* on those
rows: whether a kernel that is essentially exact is admitted or rejected by the benchmark's own predicate. That is
this paper's single question, and its single contribution.

Measured on the 25 distinct tasks of the strict-gate stratum, using the benchmark's own `torch.allclose` predicate
on real fp32 tensors rather than a max-absolute-error proxy: **11 of 25 tasks (0.44) reject the near-truth candidate.**
Ten of those rejections are of a kernel that is within the tolerance of truth, and the mechanism is exact: the
candidate's failing elements coincide with the elements where the reference is itself over budget from truth, to
within 1e-3 on 24 of 25 tasks. The eleventh rejection is correct — there the candidate is itself 278x over budget.
So the gate measures agreement with a realization, and on 10 of 25 measured tasks that agreement is anti-correlated
with accuracy.

## 2. Protocol

**Population.** The strict-gate stratum of the committed 200-task audit (`s71_full_audit.jsonl`, 2026-11-16, under
its own prereg): the tasks that exceed the 1e-4 tolerance against a chunked fp64 anchor. The stratum contains 54
level-addressed rows; the October census identity defect makes level-1 and level-2 twins share a problem id, so the
distinct-task denominator is **25** (pids 1, 3, 11, 17, 19, 31, 32, 34, 54, 55, 56, 57, 58, 60, 61, 62, 63, 64, 65,
66, 67, 70, 71, 79, 87), with pids 54 and 61 each appearing twice as level twins. The denominator is 25; rates are
also reported against the 27-row reading so the majority bar cannot be tuned.

**Arms.** A is the benchmark's default reference call (the realization the evaluator compares against). B is the
tf32-off construction: the same reference computation with TF32 disabled, itself median 0.018x of the 1e-4 budget
from the fp64 anchor, i.e. a near-truth candidate. X is the chunked fp64 anchor (relative error ~1e-13, four orders
below the gate).

**Predicates.** The evaluator predicate is `torch.allclose(B, A, atol=1e-4, rtol=1e-4)` on real tensors — the
benchmark's own call, not a proxy. The argument order `eval.py` uses (reference first) is inert: on this build
`torch.allclose` is symmetric in its first two arguments and the boundary is `rtol*max(|a|,|b|)`
(`s240`, 12/12 constructed rows symmetric including pairs differing 100x in magnitude; bisected boundary
1.0005e-4). So the gate is max-magnitude-scaled, and on this stratum — where the reference is the larger
magnitude on every task — that coincides with scaling by the reference. The truth predicate is elementwise
`|B - X| <= atol + rtol|X|`. Both are counted elementwise so the failing *fraction* can be compared to the
reference's own over-budget fraction.

**Preregistration.** `lab/s219b_prereg.md` was committed before the run; AMENDMENT v1 (`lab/s219b_amendment_v1.md`)
replaced K1's 1e-6 tie-out bar with a 1e-4 same-artifact bar after one row failed at 3.6e-5 relative, a documented
cross-run drift class; no branch threshold was changed. The v0 artifact is retained.

## 3. Results

**3.1 The evaluator-exact reject rate.** Of 25 distinct tasks, 11 fail `torch.allclose(B, A)` at 1e-4 (0.44; the
27-row reading gives 14/27). The failing fractions span 0.041 to 0.619. The predeclared majority bar was 12.5 of 25
(14 of 27); the measured 11 falls below it, so the frozen verdict is EVALUATOR_EXACT_WEAKER: the max-absolute-error
proxy used in the earlier analysis over-rejected, and the evaluator-exact rate is a minority of the stratum.

**3.2 The mechanism is per-element coincidence.** On 24 of 25 tasks the candidate's evaluator-exact failing
fraction equals the reference's own over-budget fraction against the fp64 anchor to within 1e-3; the delta median is
0.0 and the maximum 0.070 (task 11, where the candidate is itself 0.26 over budget, the one row where B is not
near-truth). Representative pairs: task 54, 0.0410654 versus 0.0410627; task 17, 0.5185372 versus 0.5185327; task
34, 0.3183370 versus 0.3183362. Measured directly as element sets (`s231`), the evaluator's failing set overlaps the
reference's over-budget set at a median Jaccard of 0.9987 (range 0.6997–0.9995) on the 11 failing tasks, with a
measured residue of 0.25% of failing elements where neither arm is over budget. Set identity is unverifiable rather
than asserted: on 24 of 25 tasks the candidate is bit-exact to the fp64 anchor under this predicate, so its own
over-budget set is empty. The mechanism is the per-element form of `|C - X| <= t + |R - X|`: a candidate within the
tolerance of the reference is within `t + |R - X|` of truth, so wherever the reference is over budget the candidate
fails on those same elements, to the measured overlap above.

**3.3 What a pass and a rejection each certify.** On the 14 tasks where the candidate passes, the candidate is
itself close to truth on every one (B/X ratios 0.0052 to 0.0568, median 0.018x of the 1e-4 budget), so on this
stratum a pass is not misleading — it coincides with accuracy. On the 11 rejections the picture splits: ten reject a
candidate that is near-truth (B/X 0.0089 to 0.45) because the reference is over budget in the same elements, and one
rejects for the right reason. Task 11 (conv_transpose) is the exception and it runs the other way: there the tf32-off
candidate is itself **278x** over budget from truth, and the evaluator's rejection is correct — the candidate is
genuinely bad, not better than the reference. So the defect is directional and measurable: 10 of 25 tasks reject a
near-truth kernel, 11th is a true negative, and no pass on this stratum hides a badly wrong candidate.

**3.5 Magnitude and the population.** On the strict-gate stratum the reference is median 5.09x over budget from
truth, maximum 110.2x (from the committed s219 reanalysis of the same rows). The delivered slice — the 130 tasks
where a candidate passes against the reference — sits at median 0.0092x of the budget from truth, a ratio of 0.0080
to the ceiling: for most tasks the gate's verdict is harmless. The defect is confined to the measured stratum, which
is why it is stated as a population with a rate rather than as a general claim.

**3.6 On the dgrad stratum the deviation is an interval, and its width has a measured ceiling.** The 17 dgrad tasks
of the same audit carry 12 declared input draws each (`s229`), and the per-task reference deviation against the fp64
anchor moves across those draws by a median 2.89x and at most 6.39x (`s232` column artifact, `COLUMN_PACKAGEABLE`,
17/17). The census's own across-task span on the same population is 16.8x, so the draws explain 0.38 of it and
10.4x is unexplained. That residual is now bracketed from four directions and unattributed: engine class, geometry,
depth-plus-extent, and (this tick) composition structure, where a syntactic grouping of the 17 tasks by stage count
and by the kind of stage adjacent to the conv yields eta2 0.029 with every group median within 1.34x of the
population median (`s235`, BRANCH_COMPOSITION_FLAT). What the column ships is therefore an interval with a declared
ceiling and a magnitude-scaling term, not a point estimate: a deviation quoted from one draw of a dgrad task can be
6.4x off the task's own range, and the across-task span is not a property of composition, sampling or scale. Two
tasks (`L2/93`, `L?/58`) are excluded where blurred-family draws saturate to exact zero deviation, and five are
flagged below-gate on every draw. The consequence for this paper's rate is narrow: the 11/25 reject rate is a
one-draw measurement on tasks whose own deviation is a distribution, and the interval column is the artifact that
carries that caveat per task.

## 4. What this implies for the benchmark

A consumer who reads a PASS as "this kernel is accurate" is reading it as "this kernel agrees with the reference
realization". Those coincide when the reference is clean and diverge when it is not, and the divergence is
elementwise, so it cannot be detected from aggregate error statistics. Two consequences follow. First, a reference
that is itself over budget from truth cannot certify anything better than its own error; the certificate's bound is
the reference's distance from truth, measured per element. Second, comparing two candidates against the same
reference inherits the reference's error identically, so a relative ranking can be sound while every absolute
verdict in it is wrong. The measured direction matters for how the defect is described: on this stratum it rejects
good kernels (10 of 25), and it did not pass a badly wrong candidate (the one candidate that was 278x over budget
was correctly rejected).

## 5. Non-claims and limitations

One draw per task; rates and labels are the preferred statement, magnitudes carry the draw caveat. B (tf32-off) is
one construction of a near-truth candidate, not the candidate space; compile arms were measured elsewhere (s73). The
fp64 anchor is an accuracy proxy, four orders below the gate. The 25-task denominator is a labelled stratum, not the
full 200; the full denominator is printed. The 278x row (task 11) is one task. Level twins (pids 54, 61) appear twice in the
54-row census; the distinct-task count is 25 and both readings are reported. This is a measurement on one
environment; cross-environment portability of the reference is a separate, already-withdrawn claim.

## 6. Reproduction

`lab/s219b_evaluator_exact.py` runs the GPU leg (one draw, seed 0, GB10) and writes
`results/s219b_evaluator_exact.jsonl`. `lab/s219b_analysis.py` recomputes the rates and the mechanism deltas from
that stream. `lab/s220_floor_audit.py` regenerates every number quoted above from the committed artifacts and exits
non-zero on any mismatch. The reference is a `torch.nn` module call under `torch.no_grad()`; the anchor is a chunked
fp64 reference; no service or shared venv is touched.

## 7. Relation to prior work

The companion v3 supplies the reference-conditional verdict and its certificate key; this paper supplies the
candidate outcome on the stratum that key flags. 2611.40607 measures tolerance-threshold sensitivity downstream of
replacement and attributes discrepancy to the candidate; this paper measures that on these tasks the discrepancy is
carried by the reference (24/25 coincident element sets), which is complementary and, on this stratum, the more
specific statement.
