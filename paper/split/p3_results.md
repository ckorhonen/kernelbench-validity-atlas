# 3 — GB10 results

All numbers here are from committed artifacts on GB10/sm_120, torch 2.14.1+cu130, unlocked clocks, one
fp64 build. Populations are stated with each result because the populations differ: 56 convolution shapes
for the engine map, 24 reduction shapes for the input-draw rate, 34 shapes for the held-out contract table.

## 3.1 The engine distribution, observed

The reference call was profiled directly (`results/s63_engine_predicate.jsonl`, 56/56 rows, 0 errors;
prereg frozen in the script docstring before the run). Under the benchmark's default flags the dispatched
engines are TF32_TENSOROP 35, WINOGRAD 19, FP32_SIMT 2. Under `allow_tf32=False` they are WINOGRAD 37,
FP32_SIMT 18, OTHER 1. Under fp64 they are FP64 56.

The transitions between default and tf32-off are the interesting object, because they are what an
"engine-class swap" consists of on this population: TF32→SIMT 16, TF32→WINOGRAD 18, WINOGRAD→WINOGRAD 19,
SIMT→SIMT 2, TF32→OTHER 1. On the 11 rows where the delivered arm changed under that swap, the engine class
changed 11/11 (10 TF32→SIMT, 1 TF32→OTHER).

That supports the attribution for those rows and simultaneously bounds it. Nineteen Winograd and two SIMT
rows do not move at all under the flag swap — their reference is flag-inert — and 18 rows move from a
tensor-op to Winograd without changing the delivered arm. So the sentence "the engine-class swap alone
changes the delivered arm" is correct only for the observed transitions, and the distribution above has to
be printed whenever it is said. This is a correction to an earlier draft that generalised from the 11
moving rows to the population.

## 3.2 Reference deviation by engine class

The deviation surface is two-class on this device, and the two classes differ by more than an order of
magnitude in both $\rho_{\max}$ and $\text{frac\_over}$: Winograd 10.195 / 0.0052 versus TF32 tensor-op
251.69 / 0.782 at the same C=256. The fp32-SIMT class sits below both (im2col control 0.657; cudnn-off
0.192). Inside the fp32 class there is a genuine depth law — $\rho_{\max}$ rises monotonically from 0.005 to
5.82 with kernel depth — but that law does not cross classes.

For fp32 matmul the reference crosses the budget near K = 3608-3632 at M=N=1024, but the crossing is a
stochastic transition rather than a threshold: in the six-seed follow-up (`results/a10_crossing_neighborhood.json`,
prereg frozen in its docstring) 4 of 6 draws pass at K=3608 and 2 of 6 at K=3632, no seed is monotone in
$\rho$ across the neighborhood, and the sharp-transition test fails, so the artifact's own verdict is
STOCHASTIC_TRANSITION and the measured object is a pass-probability curve (0.33 at 3584, 0.17 at 3600, 0.50 at
3616, 0.33 at 3632, then 0.0 from 3680). The single-draw bracket in the earlier draft is retained only as an
observation, and the attribution to accumulation depth is a hypothesis this follow-up does not settle.
The LayerNorm reference on the official L1/40 shape consumes 2.53x its budget at kappa 1000
(`results/a11_layernorm_reference_dist.json`), so the reference-side problem is not confined to convolution.

Two things follow. First, the reference's own error is comparable to the gate's budget on shapes a kernel
author would treat as interchangeable — which is why the paired intervention in §2.2 moves anything at all.
Second, the deviation *ranks* better than it *prices*: $\rho_{\max}$ compresses
out-of-fold at Spearman 0.833 from geometry alone and 0.986 with the engine class
(`results/a8_analysis.json`), while $\text{frac\_over}$ does not compress without the class (bulk accuracy
0.7917 without it, 1.0 with it). Spearman measures ordering, not magnitude, and the magnitude law itself
failed its own test (Appendix A.5), so "predictable in magnitude" is claimed here only in the ranking sense.
That asymmetry is why §1.3 defines Q1 as a diagnostic and Q3 as a
class-level predictor.

## 3.3 Verdict movement under the paired intervention

The anchor swap changes the delivered arm on 21/56 rows under policy R, and under policy F it changes the
selection state on 52/56 rows (48/52 arm changes among rows valid under both, 4/56 deliveries lost); set
membership on 52/56 rows over the full declared pool (48/56 hand-only), and 341 arm verdicts; the
engine-class-only swap changes the delivered arm on 11/56 under R and the selection state on 35/56 under F
(15/36 arm changes, 20/56 deliveries lost), membership on 35/56 full-pool and 15/56 hand-only,
and 145 verdicts (§2.2, `results/s147_reference_intervention.json`).
The regret consequence is bounded rather than dramatic: median regret delta 0.0, maximum 66.55 pp.

The per-arm pattern is itself informative and was mislabelled in an earlier draft. Under the **anchor** swap
every IEEE tile flips on 48 rows, the baseline arm on 52 and its compiled twin on 49, and every TF32 tile on
0 rows, because the TF32 tiles fail the gate under every reference and the IEEE tiles sit near it. Under the
**engine-class** swap those same arms flip on 15 (each IEEE tile), 35 (baseline), 35 (compiled twin) and 0
(TF32) rows respectively. The 52/49/48 figures that an earlier draft attributed to the engine-class swap are
the anchor-swap counts; both interventions are recomputed from the committed rows in
`results/s145b_authoritative_table.json`. This is the mechanical reason the pool's apparent diversity
overstates its behavioural content (§3.5): the five IEEE tiles share one candidate-scaled budget ratio per
shape, so they flip together.

The baseline-arm row is the headline (§2.3): 56/56 under the default reference, 21/56 under tf32-off,
4/56 under the anchor. The benchmark's own reference implementation passes its own check on every row when
it is its own reference, on 21 rows when its arithmetic class is removed, and on 4 rows against the FP64
accuracy anchor. Independently, the reference fails the fp64 anchor on 52/56 rows at the gate
(`results/f24_verify.json`), which is the same fact stated from the other side.

## 3.4 The input-draw rate

On the 24 reduction rows, fresh input draws change 26 of 168 reduction arm-checks (15.48%) at a median
gate-ratio swing of 5.9x, with hand delivery improving 9/12 → 12/12 and gate identity unchanged
(`results/s59_f1_input_draw.json`, §2.6). Admission at 1e-4 on this population is therefore a rate over
input draws for boundary-adjacent arms, not a deterministic property of the arm. The rate is 15.48% of
reduction arm-checks; the 11.40% figure is the combined 34-shape population (26 of 228 checks, all 26 flips
in reductions, none in the 60 convolution checks), and the two fractions describe different populations. It is
concentrated exactly where the ratio sits within a factor of a few of the gate — which is where a
dispatcher has to decide.

## 3.5 Admission: a class decision plus a measured threshold

The candidate-admission question — will an arm pass the 1e-4 gate — is predictable from declared features at
a useful but limited accuracy. On 672 arm-checks over 56 shapes with 128 positives, a linear model on
declared features (C, K, H*W, N, bytes, reference deviation, compile flag, hand flag, precision flag,
interaction) reaches AUC 0.9859 and accuracy 96.43% out of fold, against a pooled majority baseline of
80.95% (`results/r57_candidate_admission.json`, prereg sha be88e2af). Restricted to declared features only —
no reference-deviation term, no interaction — the same model reaches AUC 0.974652 and 96.4286%
(`results/s58_review_verify.json`).

The honest reading is narrower than "execution-free admission". The 96.4286% is exactly the accuracy of a
one-line arm-class rule (pass iff the arm is torch or torch_cmp, fail iff it is a hand tile: TP 108, TN 540,
FP 4, FN 20). So the model reproduces the class rule rather than adding information about it, and the
within-class discrimination is weak: on the hand-ieee stratum AUC falls to 0.7548 (cluster-bootstrap CI
[0.537, 0.923]) and 0 of 20 positives are admitted at a 0.5 threshold. The class decision is learnable; the
within-class selection is a measurement problem, and the threshold has to be calibrated by running arms.

That is consistent with the pool's structure. Twelve nominal arms per shape alias to 3-4 distinct
candidate-scaled budget ratios (torch and torch_cmp at one value; the five IEEE tiles at 48.73; the five TF32
tiles at 106.849), so 672 arm-checks at eps=1e-1 are **172** class-cells, not 168, and the admissible
class-cells are 60/75/93/172 at eps 1e-4/1e-3/1e-2/1e-1 (`results/s60_pool_diversity.json`,
`results/s62_resolution.json`, which reproduces both counts from the committed rows; the 172 also appears as
the error-signature sum in `results/s61_round17_verify.json`, with four shapes carrying four signatures each).
The speed axis is *not* aliased — 654/672 joint (error, time) signatures are distinct, 600/672 at the recorded
12-repetition spread, 518/672 at a 5% decision resolution — so the pool is degenerate on the admission axis and
non-degenerate on the speed axis. Any "distinct behaviour" count in this paper carries its resolution for that
reason.

The 191-task map that follows is a full population, not a sample: every task in the audited set is measured
once, with one input draw per task and one fp64 accuracy anchor per task. Because it is one draw per task,
166 of the 191 rows are diagnostics with no draw band and only 25 carry a measured band (23 at 16 draws, two at eight), so the 83/191 count
is a population count under one declared procedure and one draw, not a rate. Two label definitions exist in
the record and each analysis here names the one it uses. Under the **original dominance labels** (`label_B`
in the cards) 105 tasks carry a TF32 tensor-op engine, 76 of them exceed 1e-4 (72.4%) and 29 sit within
budget, with class-alone accuracy 0.8115 against a base rate of 0.5654. Under the **completed census**,
which substitutes restricted-profile labels for the previously `OTHER` tasks, the population is 112 TF32
tensor-op engines, 16 fp32-SIMT, 36 other arithmetic, 15 no-recognised-engine, 11 FP64-labelled and 1 CUTLASS, of
which 81 exceed 1e-4 (72.3%), 31 sit within budget with $\text{frac\_over}$ exactly 0.0, and class-alone
accuracy is 158/191 = 0.8272 (`results/s146_estimand_recompute.json`).

**Both of those label columns are regex inferences over profiler names, and they do not survive a type-aware
audit** (`results/s148_label_audit.json`, `results/s148b_audited_census.json`; definitions frozen in the
s148 docstring before computation). Reading each kernel's own template dtype rather than a name substring:
of the 200 recorded rows, 74 labels change. Every one of the twelve FP64 labels is wrong — ten are float
dgrad engines relabelled FP32_SIMT (L1/72, L1/75, L1/77, L1/78, L2/50, L2/58, L2/60, L2/72, L2/89, L2/96),
one is a norm helper with a `double` scalar parameter and one a pointwise smooth-L1 kernel (L1/34, L1/96),
both no recognised engine; the single CUTLASS label is an fmha float kernel, FP32_SIMT. "No recognised engine" means no GEMM or convolution engine appears in the retained profile, not that the task computes nothing. Under audit the 191-task
census becomes 116 TF32 tensor-op, 27 fp32-SIMT, 33 no recognised engine and 15 unknown, with 82 of the 116 TF32 rows
exceeding 1e-4 (70.7%) and class-alone accuracy 0.8168; the FP64 class does not exist, and the two-class
TF32-versus-rest split is the only part of the label column that survives (the shipped TF32 label is
confirmed on 110/110 of its rows). The frozen 0.90 bar therefore fails under both label definitions, and
what the class field establishes is narrower than "which arithmetic each reference installed": it is a
profiler-name observation, type-audited, that separates a tensor-op engine from everything else on this
population. The magnitude that decides a verdict remains a per-task measurement.

The earlier draft quoted the 105-task statistics while calling them the completed population; all three
populations are now stated as what they are.

## 3.6 The tolerance frontier is descriptive

Sweeping the gate over eps ∈ {1e-4, 1e-3, 1e-2, 1e-1} on the recorded budget ratios gives admissible arm
counts 128/203/293/672 and shape-level frontier changes 10/24/30 of 56 shapes at 1e-3/1e-2/1e-1
(`results/e59c_epsilon_sweep.json`). The frontier therefore moves with the declared tolerance, which is the
narrower object this paper claims: a per-shape minimum over a fixed pool at a declared tolerance.

It is not a speed result. Of the 10/24/30 moving shapes, 8/23/29 have a strictly lower median time at the
new frontier, 2/1/1 are exact ties and none is higher — so frontier movement is an *admission* change that
happens to coincide with a cheaper arm most of the time, not a demonstration that relaxing the gate makes
kernels faster. The five IEEE arms share one candidate-scaled ratio per shape, so a shape-and-tolerance
conditioned precision-class rule reproduces every hand admission at 1e-4; "no arm-class rule can produce
that movement" is therefore too strong a claim and is withdrawn.

The frontier's movement has a direction at the strict gate, which is why the consequence is reported rather
than the curve alone. On the seven rows where both arms are decidable, the 1e-4 frontier admits the
reference-matching arm and rejects the accurate one, and at 1e-2 it admits both except where the reference is
itself outside it (`results/s126_consequence.jsonl`, `results/s127_consequence_gemm.jsonl`, §2.3). A tolerance
sweep on its own shows the frontier moving; the paired arms show which side of it the more accurate arithmetic
lands on.

## 3.7 Delivery under one stated policy

The held-out contract table (34 shapes, determinism 2/2) gives the delivery picture under one policy: hand
reduction deliveries are 9/12 admissible (0.75, the prereg's middle branch) at +0.86% (SD 1.11, SE 0.37,
n=9) against the fastest admissible arm on admissible rows, and +3.53% (SD 6.73, SE 1.37, n=24) for the
deployed policy over all 24 rows with the torch fallback executed. Conv hand deliveries are 0/4 admissible
at budget ratios 94-197, so the conv delivery claim is withdrawn (`results/s56_heldout_contract.json`).

The accounting is stated as partial and must be read that way. Policy-A regret under the crossed
decomposition is 3.49614 / 3.92334 / 3.59633 / 4.03814 pp across the four cells, with a timing effect of
+0.42720 pp and label effects of +0.11480 / +0.10019 pp (`results/s55_review_repair.json`). Reference-build
and dispatch cost are not measured, so the headline is execution regret only, and validation cost is
reported separately.

## 3.8 What a reference-conditional verdict does to a dispatcher

A dispatcher that reads only the declared shape tuple inherits the reference's uncertainty. The frozen
shape→rule selector transfers out of fold on the recorded population — 3 of 24 reduction rows red and 0 of
10 conv rows red under the corrected proxy (`results/s6_dispatcher_audit.json`) — but that transfer was
measured against a single reference realization, so its error budget contains the 21/56 delivered-arm
variation of §2.2 that the selector cannot see. The practical consequence is that a dispatcher's expected
regret is bounded only once the reference configuration is fixed; under a different reference the same rule
can deliver a different arm without any change to the candidate pool.

This is why the deliverable changed shape. The original spine hypothesis expected a *continuous* derived
coordinate (waves, bytes/thread, arithmetic intensity) to collapse the boundary. It does not: $\rho_{\max}$
compresses as a rank ordering and $	ext{frac\_over}$ does not compress at all without the engine class,
while the class itself is categorical and only 0.6042-predictable from declared features. So the atlas is a
calibration table for magnitude plus a measured per-shape cost for admission, not a band-global rule.

## 3.9 A verdict is a draw: the stability field

The population counts in §3.5 are one draw per task, and a draw is not a property of a kernel. On 23 tasks x 16
declared draws at 1e-4, against a chunked fp64 anchor under the shipped procedure, 5 tasks flip: L2/48 fails 11 of
16 (rho_ew .669-2.971), L2/77 15 of 16, L2/93 7 of 16, L2/100 3 of 16 and L2/98 1 of 16, while 11 fail on all 16
draws and 7 pass on all 16 (`results/s169_verdict_stability.json`, prereg frozen before any number). A pre-declared
screen on the draw-median rho in [0.85, 1.30] reaches 4/5 recall with 0 false positives on the 18 stable tasks and
exact direction 18/18, missing only L2/98 at median .834, 0.016 below the floor.

A two-parameter probability column, p-hat = Phi(mu/sigma) from the draw median and draw spread, is calibrated
in-sample at Brier .0324 against a baseline Brier of .2438 (base rate .5788, AUC .993, calibration bins on the diagonal) and recovers the
band's miss as a flip classifier at 5/5 recall with 0 false positives. The held-out test is what survives: fit on 8
draws and scored on the other 8 in both directions the column stays valid (Brier .0366/.0306, AUC .991/.994) but
beats a constant per-task fail rate by only .0008/.0007 Brier and its held-out AUC on the five contested tasks is
.700/.829. The .993 was how cleanly tasks separate into pass-all and fail-all, not per-draw discrimination, so the
column ships as a per-task measured rate with a Wilson interval (widths .27-.44 at n=16) and not as a predictor
(`results/s169b_flip_probability.json`, `results/s170_split_sample.json`, `results/s170b_reading.json`).

Two supporting measurements bound what a reader may infer from the rate. A fixed-shape N sweep (L2/25 conv K=144,
batch 1..128; L2/95 gemm K=8192, batch 1..1024; 8 independent draws per cell, one model instance per cell with its
weight fingerprint recorded) shows frac is a population rate at sigma/threshold .226 (gemm 2.18-2.23e-3 across a
512x N span) and an extremum count at .092 (conv 0 then 3-4 elements), so sigma/threshold is the regime coordinate
and it is measurable before a verdict is read. Block-rms CV .0157/.0182 flat in N means the error field is spatially
stationary rather than patch-structured (`results/s166_summary.json`, `s166b_reading.json`, `s166c_tail_regime.json`,
`s166d_stationary_correction.json`). Scaling the operand by 2^-0..2^-12 at fixed shape, weights, batch and engine
moves sigma/threshold 2.34-2.39 decades and leaves max/sigma invariant (4.67->4.85 conv, 7.05->7.29 gemm, 1.04x over
a 240x coordinate move; fitted slopes .007/.006), with matched-coordinate cross-family ratios .654/.632/.643 — a
per-family constant of 4.7 conv and 7.2 gemm, stable to about 4%, and the compute engine invariant 7/7
(`results/s168_summary.json`, `results/s168b_reading.json`). So the extremum's shape is set by the family and the
residual marginal, not by the tolerance a user chose; the tolerance decides how many elements cross.
