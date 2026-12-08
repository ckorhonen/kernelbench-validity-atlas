# Triage — Hz6gJbv7P1bUAR1K rejected 2026-12-08T02:24:31Z (stage=full, ~7 min after submission)

Review: lab/rejection_review_Hz6gJbv7.md (9,899 B). Reviewer independently joined the four retained streams
(55 distinct tasks, 6 at 1e-3, 0 at 1e-2, monotonicity to 0 at 1e-1), reproduced the five divergences and the
610.7x L2/14 ratio, ran the 21-check audit green, and pulled the historical census / deep ladders / inheritance
draws from the pinned repo commit. Their checks are of retained evidence, not new GPU reproductions.

## Findings and status

F1 (decisive) — the ladder's independent variable is misidentified. **VERIFIED from code**: s186_weight_condition.py
`build_weights(mod, seed, wscale)` fixes the parameter set per arm (wscale in {1.0, 0.25}); `make_input(mod, batch,
seed, scale)` does `torch.rand(*shp) * scale`. So c is an INPUT-scale coordinate with fixed parameters, not a
"global parameter-scale coordinate". Consequences: proportionality/saturation/floor readings are about input
magnitude against fixed weights, and the procedure (uniform inputs, parameter seeds 0/7, input seeds 0-2, modified
batches, matmul TF32 enabled here vs disabled in the census) differs from the census producer. Conceded; prose must
carry two separate scales (input multiplier and parameter multiplier), the actual distributions/seeds/flags, and the
fitted model written out.

F2 (decisive) — statistic operand mismatch. **VERIFIED from code**: s193_level_census.py:131, s183_arm.py:125 and
s184_arm.py:121 all use `thr = g*(1.0 + |a|)` where `a` is the fp32 reference R, not the fp64 anchor X; the
manuscript's displayed formula uses X; and KernelBench eval.py calls `torch.allclose(output, output_new, ...)`, which
scales on its second argument (the candidate). Three operands, one stored number. rho_proxy likewise has no formula
in the main text (producer: max|R-X|/(g+g*max|X|)). Whether reorienting changes the 55 labels was left open by the
reviewer. **Answered by measurement this tick**: s199 (prereg frozen pre-run) re-measures all 55 rows in fresh
processes and stores BOTH orientations (O_X anchor-scaled, O_R reference-scaled) plus both proxies at four gates.

F3 — population fraction vs selected replication. Conceded. 55/200 is the historical census (s105c, one draw per
task); s193/s199 re-measure exactly those 55, so they establish persistence and definition, not a new exhaustive
count. "55 are refereeable" is reversed language: they are reference exceedances. Wilson interval on an exhaustively
enumerated historical population is not sampling uncertainty — it is the interval you would get under resampling of
a task population; must be labelled that way or dropped. Reconcile with [1]'s 191-task population explicitly.

F4 — fitted floor overstated. Partly conceded; the concrete numeric defect is checkable and must be checked:
the stored gemm-95 interval [2.1655941173613428, 2.165594117361343]e-8 is a point, and re-optimising B at 0.995*A is
claimed to give RMS 0.00320 < 0.00475. Repair: the profile is a grid band, not a confidence interval; bottom-rung
agreement is in-sample; "per-family" is unsupported by one surviving floor among five selected tasks.

F5 — novelty/clarity/reproducibility. Conceded: the contribution must be stated as the identity repair + the
statistic-operand distinction + the correctly interpreted input-scale measurements; Section 6's "shared resolver /
runnable inside the package" claim is wrong for producers with hard-coded home paths; "regenerates every number" is
overstated (several checks read summaries).

## Decision

No repair round this tick: the review's F2 question is the same object as the reflection's committed measurement, so
the measurement runs first (s199) and the repair prose is written from its numbers. The repair round then ships ONE
contribution: the statistic-operand map (which statistic, which operand, which verdict) on the corrected identity
population, with the input-scale ladder re-labelled and the floor language scoped.

Kill for s199: if the two orientations give identical labels at every gate, the manuscript's conflation was
numerically harmless and the repair is prose-only; if they diverge, the refereeability count becomes
orientation-keyed and ships as two vectors.
