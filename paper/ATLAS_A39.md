# ATLAS A39 — held-out validation of the s166 tuple: the regime coordinate transfers, the family shape factor does not

Scripts: `lab/s167_heldout.py` (prereg = docstring, committed 54a4edc before any row existed),
`lab/s167b_analysis.py` (scoring pass from the committed rows after the in-run scoring block was lost to an ssh
exit), `lab/s167c_reading.py` (declared post-hoc: two scope defects recorded, one cross-cell relation labelled
hypothesis). Artifacts: `results/s167_heldout.jsonl` (90 rows, 90 ok), `results/s167_summary.json`,
`results/s167c_reading.json`.

## Design

Two tasks not in s166, chosen so depth moves away from the fitted cells: L2/32 Conv2d(64→128, k3) at accumulation
depth K=576 (4x s166's conv depth 144) and L2/40 Linear(4096→4096) at K=4096 (half s166's gemm depth 8192). One
model instance per cell under manual_seed(0), reused for every batch and draw; 8 independently seeded draws per
(batch,draw); batch swept 1..64 (conv) and 1..512 (gemm); chunked fp64 anchor per draw; block-rms structure over
4096-element blocks; alt-weight control at the largest batch. Frozen bars, each with its own falsifier, were fixed
before the run: P1 within-task extrapolation band 0.75–1.35, P2 cross-task family shape factor (1.74 conv / 1.54
gemm, from s166) band 0.70–1.40, P3 regime transfer at sigma/threshold 0.15/0.12, P4 weight-keying control.

## Result

**P1 — within-task extrapolation holds on both cells once the declared exclusion is coded.** Conv: fit on batches
1/2/8 predicts batch 64 at ratio 0.920 (R² .998). Gemm: the frozen fit returned 7.0e-7 because it included batch 1,
which the prereg itself had declared a regime discontinuity — gemv-style engine, sigma 7.2e-8 against 1.3e-4 at
batch 2, a 1,800x step. The same clause on the in-regime batches (2/8/32) predicts batch 512 at 0.9475, R² .984,
inside the band. Frozen verdict P1_PARTIAL; intent-consistent verdict P1_EXTRAPOLATES. The defect is recorded, not
repaired silently: a declared exclusion must be a filter in the fit code (seventh prereg slip of this class).

**P2 — the bold transfer claim is refuted, and the miss is directional.** Predicting the held-out cells' max/sigma
from family and N alone: gemm 0.708 / 0.742 (inside the band, pinned to its floor), conv 0.361 / 0.353 (a 2.8x
over-prediction). s166's shape factor was a per-cell fit wearing a family label; a fourfold depth change inside the
same family moves it out of band. Frozen P2_CELL_KEYED, 2/4 band hits.

**P3 — the regime coordinate transfers on both held-out tasks.** Conv measured sigma/threshold .566 (bar .15) and
the frozen prediction POPULATION_RATE was confirmed: fraction .08231 → .08276 across a 64x N span (ratio 1.006)
with over-counts 5,290 → 341,572. Gemm measured .867; the frozen rule printed OTHER only because batch 1's frac of
exactly 0 forced the coded `min(frac)>0` test, and on the in-regime batches the ratio is 1.0105 →
POPULATION_RATE, matching the prediction. A pre-run measurable coordinate decided rate-versus-extremum on two unseen
tasks. Frozen verdict P3_PARTIAL (one cell scored, one coded-out); intent-consistent P3_TRANSFERS.

**P4 — the weight control did not fire, which is itself a finding.** s166's alt-weight control moved the level by
6.66 sigma (conv) and 4.60 sigma (gemm); s167's moved it by 1.27 and −0.22 sigma. Weight sensitivity is task-keyed,
not family-keyed: the fingerprint requirement stands, but its firing rate is not universal, and P2's factor was read
on two cells where weights happened not to matter.

## Cross-cell relation (hypothesis, declared post-hoc)

Across the four cells measured in s166 and s167 (two per family), log max/sigma against log sigma/threshold has slope
−0.371 (R² .66, Spearman −0.80), monotone decreasing inside both families: conv .092→7.6 and .566→2.9; gemm
.226→6.35 and .867→4.24. The direction explains P2's failure: s166's factor was fitted at .09–.23 and over-predicts
the held-out cells at .57–.87, which is what a decreasing function of the regime coordinate predicts. The mechanical
confound is stated: max/sigma carries sigma in its denominator and sigma/threshold carries it in the numerator, so a
constant max/threshold would give slope exactly −1; measured −0.371 says max/threshold is not constant, but four
cells cannot separate "real function" from "partial cancellation". Successor design: s168, a designed sweep moving
sigma/threshold over three decades at FIXED N and fixed shape by operand scaling, with kill clauses written pre-run
(>2x family divergence ⇒ family-keyed; slope within 10% of −1 at fixed N ⇒ arithmetic identity; engine class moving
with the coordinate ⇒ dispatch fact, scope to fixed-engine cells).

## Validity domain

Two held-out cells; sm_120, rev 423217d; harness-default reference (cudnn tf32 on, matmul tf32 on); one seed family
per cell; the fp64 anchor is a chunked approximation; engine class recorded but not controlled across batch; E2
intra-kernel nondeterminism was killed 24/24 in s164 and is not retested here. The regime column is a pre-run
measurable quantity on this population; the shape factor is a per-task column, not a family constant.
