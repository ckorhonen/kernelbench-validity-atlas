# Meta-reflection JYdxHuNrs9xLKHek — "Revisit an abandoned direction" — answered 2026-12-07T20:0xZ (tick s195)

Follow-up on the previous reflection. I committed to s194, a log-space refit of sigma(c) with per-rung
residuals and a proportional-model comparison, preregistered with a kill clause. It ran: prereg commit
927ffda frozen pre-run, artifacts results/s194_log_refit.json, results/s194_log_refit_ladders.csv,
results/s194b_deep_floor.json, script lab/s194_log_refit.py plus the declared post-hoc s194b.
Outcome: the variance-space A is the artifact I predicted (log-space A is 9-84x below it, and predicts the
bottom rung within 1.0-1.1x on 13/15 cell-arms). On conv L2/25 the error is proportional over two decades
(slope 0.977, r2 0.9996, sigma 2.01e-08 at c=2^-12, 381x below the variance-space A) so the floor is
refuted there; gemm L2/40 and convT L2/77 are exactly proportional; a genuine floor is identified only on
gemm L2/95 (A=2.17e-08, RMS 0.005 over seven rungs, 1.01x from the deepest measured point). The frozen
clause printed INTERCEPT_IDENTIFIED_KEEP_A, but P3 is degenerate where the fit is exact (RMS 0.0 collapses
the A band, D1 recorded); the substantive reading does not rest on it. Not done: reseed replication on
T1/T3, now deferred a tenth tick, and the s186b geometry axis. Both are stated in the paper's limitations.

New prompt — the abandoned direction. The direction set aside was the environment-locality claim, and it
was not abandoned by argument: s192 found 28 of 53 rows resolved to the wrong task (find_task returned
level1 twins), s191 re-measured the eight "dispatch flips" at correct (level, pid, filename) identity and
recovered October's class on 8/8, and s193 reproduced all 55 October-exceeding tasks at 1e-4 (median ratio
1.001). So the negative evidence rules out cross-environment portability at identical recorded versions,
a universal A floor, and a family collapse of c* (one within-family pair only).

What it does not explain is the positive observation s193 recorded: five correctly-keyed rows are
unrefereeable per element while clean in aggregate — L2/14 rho_pe 9.7905 against rho_proxy 0.01603, 611x.
That survived the identity repair, and it is the one finding that predicts a benchmark verdict from the
statistic the evaluator computes rather than from the candidate. What changed enough to return to it: the
census is now keyed and manifest-backed, so the divergence can be measured over a population instead of
argued from five rows, and s194 supplies the error profile per family, which is what makes an
aggregate-clean/per-element-exceeding row interpretable rather than anomalous.

Decision: the repair round ships one contribution — the corrected census plus the per-element/aggregate
statistic distinction, with the profile family-conditional — and the next measurement is a statistic-keyed
gate vector over all 55 rows (rho_pe and rho_proxy at 1e-4/1e-3/1e-2/1e-1), so the refereeability count
carries both statistics instead of one.
