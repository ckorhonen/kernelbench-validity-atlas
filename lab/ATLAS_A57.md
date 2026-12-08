# ATLAS_A57 — s209: fold-in build list + A/B/C mechanism count (2026-12-08)

Prereg: lab/s209_foldin_mechanism.py docstring, commit d2552b7 frozen before the run.
Artifact: lab/results/s209_foldin_mechanism.json. CPU only, committed records, no GPU leg.

## Leg A — the s205 R3 build-list repair, derived not blind

Verified: all six named producers exist in the repo and NONE is in supplement_followup_v3/kernels
(nor does any carry a manifest entry, so the v3 manifest could never have caught them). The pin
1e9c38d IS an ancestor of origin/main (s205's push fixed it; re-checked here and it holds).

The build list is derived from consumption, not from the review's list: five of the six producers
are referenced BY shipped files — s183_arm by s183b_definition_count / s191_level_identity /
s183_benchmark_discriminator / s201_v3_audit; s184_arm by s184_dupid_repair / s201; s199 by
s202_v3_provenance / s201; s200 by s202 / s201 / the s200 result; s168_scaled_sweep by s194_log_refit
and s194b_deep_floor. s168b_reading is referenced by nothing shipped, so it is a candidate, not a
requirement — stated rather than copied in.

Machine-checkable restatements for the next manuscript: s200's shipped verdict field still reads
FLOOR_NOT_IDENTIFIED_BY_OBJECTIVE and is WITHDRAWN per s205 R1 (the artifact text is not edited in
place — the withdrawal is carried in prose and here); the c* to cite is the log-space optimum
(gemm-95 A=2.17e-8, B=2.96e-5), not the variance-space field.

## Leg B — mechanism count on the conv-vs-gemm gap: B DROPPED BY COUNT, A and C live

Rates on the committed map (denominators, Wilson): conv|TF32 23/26 = 0.885 [0.710, 0.960],
convT|TF32 24/31 = 0.774 [0.602, 0.886], gemm|TF32 1/46 = 0.022 [0.004, 0.113], conv|FP32_SIMT 0/16
= 0.0 [0.000, 0.194], convT|FP32_SIMT 0/10, conv|OTHER 2/8, convT|OTHER 4/6.

B (nhwc layout stage) is DROPPED: zero rows in ANY conv/convT/gemm cell carry an nhwcToNchw or
nchwToNhwc transform in the stored top_kernels — 0/26, 0/46, 0/31, upper Wilson bound 0.13 at worst.
So the layout stage the s206 v2 defect once blamed cannot be the separator; this is a count, not an
argument, and it retires the competitor.

C (accumulation length) stays LIVE: the join table carries no K or reduction-dim column at all, so
the competitor is not measurable on the current population. That is a data debt, not a mechanism
verdict.

A (reference arithmetic depth) stays LIVE and is the leading competitor: it is not observable in the
profiler, and the statistic-split artifacts I checked (s183b_definition_count, s191_level_identity)
carry neither rho_pe nor rho_proxy as a field — the per-element/aggregate split exists in s193's
prose and rows, not in these two files. So A cannot be counted down here and must be measured.

Consequence for the lane: the next GPU leg is one experiment on (A vs C), not three. Design: fresh
conv tuple and gemm tuple at MATCHED accumulation length K, one declared flag configuration, predict
the cell's admission before measuring; if the conv rate stays ~0.9 at matched K the mechanism is A
(reference depth) and C is dropped the same way B was; if it falls toward the gemm rate, C carries it.
