# ATLAS_A54 — statistic operand orientation is inert on the 55-row exceeding population

Artifacts: lab/s199_orientation_census.py (prereg = docstring, commit 9a54a97 frozen pre-run), results/
s199_orientation_census.jsonl (55/55 ok, 0 errors, wall 294.3 s on spark GB10), results/
s199_orientation_census_summary.json, results/s199b_tieout.json (declared post-hoc CPU re-join, no new measurement).

## Question

The Hz6gJbv7P1bUAR1K review established that three operands are in play for the per-element statistic: the
manuscript's displayed formula divides by g(1+|X|) with X the fp64 anchor; the producers
(s193_level_census.py:131, s183_arm.py:125, s184_arm.py:121) divide by g(1+|R|) with R the fp32 reference; and
KernelBench eval.py calls torch.allclose(output, output_new, ...), which scales on its second argument, the
candidate. The review explicitly left open whether correcting the orientation changes the 55 labels.

## Measurement

All 55 rows of s105c_map_join.csv with frac_strict>0, addressed by (level, pid, exact filename), fresh process per
cell, seed 1234, model->inputs->reference order, cudnn tf32 on / matmul tf32 off, benchmark off, deterministic off,
fp64 anchor in-process. Per gate g in {1e-4,1e-3,1e-2,1e-1} both orientations stored: O_X with thr_i = g(1+|X_i|)
(candidate = the exactly-correct fp64 realization, i.e. the evaluator's operand order for the question "would an
exact implementation fail against this reference") and O_R with thr_i = g(1+|R_i|) (candidate = the reference
itself). Both aggregate proxies stored, plus the |R|/|X| ratio at the argmax-deviation element.

## Result

Frozen verdict ORIENTATION_INERT. Labels identical under both orientations on 55/55 rows at all four gates; the
gate vector is 55/6/0/0 under both. Max per-row relative difference in rho across all gates 0.0031; max
|frac_X - frac_R| at 1e-4 5.4e-5. K1 bit-identical 55/55. Tie-out to s193 exact: max relative delta 2.4e-13 for
rho_pe (O_R) and 1.0e-13 for rho_proxy (O_X), so the re-measurement reproduces the shipped record bit-for-bit and
the s199 harness is sound.

Mechanism: the two denominators differ only where |X_i| is far from |R_i|. At the argmax-deviation element the
ratio |R|/|X| spans 0.985-1.316 over the 55 rows, never above 1.5. The tightest label margin is rho 1.047 (L2/10,
4.7% over the gate) and its argmax-element ratio is 1.000, so the invariance is measured rather than lucky. The
population is conv/convT dominated (25 conv, 28 conv_transpose, 1 gemm) and 52 of 55 references dispatch the
nchw->nhwc conversion kernel first; no row's statistic sits within 0.4% of a gate boundary except through that
measured ratio.

## What it means for the paper

The operand defect is a definition and labelling defect, not a numerical one: the refereeability count does not
change when the orientation is corrected, so the repair can state the operand explicitly and ship the invariance
as a measured result rather than hedging. The honest statement is two-sided: O_X is the evaluator-exact predicate
for an exact candidate, O_R is the reference-judged statistic; on this population they agree to 0.3%, and the
agreement is a measurement with a named mechanism (|R|/|X| <= 1.32 at the worst element), not an identity.

## Non-claims

One draw per task; GB10 + torch 2.14.1 + cuDNN only; the census re-measures the 55 exceeding rows, so this is a
persistence and definition result, not a new 200-task denominator. The invariance is not claimed outside
conv/convT on this arch: a row whose argmax element sat at a deep cancellation (|X| << |R|) could in principle
flip, and none of the 55 does at these gates.
