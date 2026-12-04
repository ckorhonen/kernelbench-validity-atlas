# 2 — Protocol: one reference diagnostic, one paired intervention, one admission consequence

The paper has one protocol. It is stated here in the order a reader needs to check it: how the reference is
observed (§2.1), how it is varied while everything else is held fixed (§2.2), what that does to the
benchmark's own verdict machinery (§2.3), what is certified rather than promised (§2.4), and what the
resulting configuration-to-verdict chain looks like as a single table (§2.5). The input-draw axis is
described in §2.6 because it interacts with the reference axis and must not be confused with it.

**Table 1 — the populations this paper measures, and the procedure behind each number.** No number in this
paper is quoted without the row below that produced it; where two numbers share a population but not a
procedure, both are stated.

| population | n | procedure | what it yields | stated limit |
|---|---|---|---|---|
| convolution contract shapes | 56 | paired intervention: 12 recorded arms × 3 reference realizations, candidates and inputs fixed, one draw per shape | verdict movement, per-arm labels, set membership (§2.2-2.3, §3.3) | one draw per shape; engine identity is one profiler read per shape per flag set |
| reduction shapes | 24 | input-draw axis at a fixed reference, fresh seeds | 26/168 reduction arm-check label flips (§2.6, §3.4) | a different population from the convolution intervention; not additive with it. 26/228 is the combined 34-shape figure and describes a different population |
| held-out contract shapes | 34 | per-arm contract table, one draw per arm | delivery admissibility and its time cost (§3.7) | held out from the 56-shape fits |
| audited benchmark tasks | 191 | one draw per task, one fp64 accuracy anchor, restricted-profile engine label, procedure B (matmul TF32 enabled, producer-chosen) for the 83/191 count | population counts at 1e-4 (§3.5) | population count, not a rate; 166 rows are diagnostics without a band (25 carry one: 23 at 16 draws, two at eight); the count belongs to procedure B, not to this environment's default |
| anchor-swap shapes | 26 | fresh-process replication of engine class and bit-identity | 26/26 (§4) | scope of that statement only |
| gemm tuples | 3 | 8 draws × 3 declared precision procedures P_A ('highest', matmul TF32 off), P_B ('high', matmul TF32 on), P_M ('medium', bf16) | eta²_procedure 0.9975-0.9993 against a 1.16-1.49x within-procedure draw spread (§5.5 of the detail file) | P_B and P_M reproduced each other to four decimals on 8/8 draws, so the three procedures are two arithmetic regimes, not three |
| consequence matrix | 7 | five conv/convT compositions and two matmul rows, one draw each | existence of chained movement (§2.3) | an existence claim, not a rate |

## 2.1 The reference diagnostic

The reference is measured against an fp64 anchor. For each shape the reference output is computed under the
configuration the benchmark actually uses (fp32, `cudnn.allow_tf32=True`), then under `allow_tf32=False`,
then in fp64, and the deviation $\rho_{\max}$ and $\text{frac\_over}$ are computed against the fp64 result.
On GB10 this yields a two-class surface, and the classes are not a depth law:

- A **Winograd** class: 3x3 stride-1 at C=256 with a small output extent gives $\rho_{\max}$ = 10.195 with
  0.52% of elements over budget, and the result is bit-identical under every precision flag — including
  `deterministic=True` — so the class is not dispatch-controllable by flags (`results/a6_refdistance.json`,
  `results/a7_kernelclass.json`).
- A **TF32 tensor-op** class: 3x3 stride-2, 3x3 dilation-2 and 1x1 at C=256 give $\rho_{\max}$ =
  251.69 / 231.9 / 110.9 with 77-78% of elements over budget, and `allow_tf32=False` removes 99.9% of that
  (ratios 0.0016/0.0022/0.0007), with bit-inequality confirming a real arithmetic change
  (`results/a7b_precision_policy.json`).
- Controls: im2col matmul $\rho_{\max}$ = 0.657, cudnn disabled 0.192, fp32 matmul 0.202.

The engine identity was subsequently *observed* rather than inferred, by profiling the reference call
itself (`results/s63_engine_predicate.jsonl`, §3.1). That observation also corrected an over-generalisation
this paper previously published: engine class is a dispatch decision over (C, output extent), so a shape
tuple alone does not determine it.

## 2.2 The paired reference intervention

The intervention the reviews asked for is the obvious one and it had already been run: hold shapes, inputs
and candidate outputs fixed, and vary only the reference realization. The recorded run is
`results/gate_stability.jsonl` (56 rows, prereg sha 5ff93b20, 2026-10-22T12:36:21Z). Three reference
realizations were compared — the library default, `allow_tf32=False` (an engine-class swap), and an fp64
anchor — and each candidate arm was re-scored against each of them at the benchmark's 1e-4 gate, with
timing re-read from the same recorded rows so that the only thing moving is the numerical denominator.

Two arms of the intervention are reported separately because they answer different questions:

- **Anchor swap (default → fp64).** This is the largest possible reference change on this device.
  Under the restricted policy R its delivered arm changes on 21/56 rows; under the fastest-admitted policy
  F the selection state changes on 52/56 rows (48/52 arm changes among rows valid under both references,
  4/56 losing valid delivery). Set membership changes on 52/56 rows over the full declared pool of twelve
  arms and on 48/56 over the hand-only subset, individual arm verdicts on 341 cells (torch 52, torch_cmp
  49, each of the five IEEE tiles 48, every TF32 tile 0). Regret delta has median 0.0 and maximum 66.55 pp.
- **Engine-class swap (default → tf32-off).** This changes the reference's arithmetic class while its storage dtype stays FP32: TF32 permission changes, so the mantissa path changes with it. The engine transitions this produces are reported as observations in §3.1, not as a claim that arithmetic changed and dispatch did not. Under policy R the delivered arm changes on 11/56 rows; under policy F the
  selection state changes on 35/56 rows (15/36 arm changes among rows valid under both, 20/56 losing valid
  delivery). Membership changes on 35/56 full-pool and 15/56 hand-only, and 145 arm verdicts flip. The
  full-pool count equals the rows on which a baseline arm flips, because the baseline is one of the twelve
  pool members.

The decomposition matters: 11/56 of the delivered-arm movement is attributable to the observed engine-class
transition under the `cudnn.allow_tf32` intervention, and the remaining 10/56 requires the anchor. A reader
who wants to argue that the benchmark's reference is stable has to explain both numbers, and the engine-class
number is the harder one because it involves no precision upgrade in the storage dtype: the storage stays
FP32 and what moves is TF32 permission, so arithmetic and dispatch move together. The attribution is to the
intervention and its observed transitions, not to "engine class alone" as an isolated causal factor: 19
Winograd and 2 SIMT rows are flag-inert, and 18 rows move tensor-op → Winograd without changing the delivered
arm (§3.1).

## 2.3 The admission consequence, stated in the evaluator's own terms

The intervention produces verdict movement. Whether that movement is a *delivery* change depends on the
policy used to define delivery, and the reviews found that this paper's definition and its producers'
implementation were not the same rule. Both are now stated explicitly and both are reported.

**Policy R — as implemented in the recorded producers.** `gate_from_pass` in `r41_gate_stability.py` and
`s63_engine_predicate.py` selects `imp_B32x32[ieee]` or `imp_B32x32[tf32]` only when H ≤ 14 and C ≤ 64, in a
fixed precision order, and otherwise falls back to eager torch; the fallback need not pass. The rule can
therefore ever select three of the twelve recorded arms — two hand tiles and the baseline — and never
`torch_cmp`. Its regret oracle also includes eager torch unconditionally, even on rows where torch fails the
predicate, so the comparison set is not consistently admissible.

**Policy F — fastest admitted.** The delivered arm is the minimum recorded time among the arms that pass the
predicate for that reference; where no arm passes there is no valid delivery, and the baseline is reported as
an invalid fallback rather than as a delivery.

s145 recomputes both policies from the committed records (`results/gate_stability.jsonl` pass maps and
`lab/r1_times.json`; artifacts `results/s145_delivery_policies.json`, `results/s145b_authoritative_table.json`,
prereg frozen in the script docstring before computation). The restricted recomputation reproduces the
recorded arm and gate time on 168/168 row-reference cells, so the two policies are compared on identical
records. Three quantities are reported separately, because they answer different questions:

| quantity (definition) | default reference | tf32-off reference | fp64 anchor |
|---|---|---|---|
| selection differs between R and F | 9/56 | 28/56 | 32/56 |
| R selects an arm that fails the predicate | 0/56 | 24/56 | 31/56 |
| no arm passes at all — no valid delivery exists | 0/56 | 20/56 | 4/56 |
| hand pool empty (the reviewer's 37/4) | 52/56 | 37/56 | 4/56 |
| R picks a failing fallback although a passing candidate exists | 0/56 | 4/56 | 27/56 |

The verdict-movement numbers are policy-conditional and are stated as such. The delivered-arm changes of
11/56 (engine-class swap) and 21/56 (anchor) are changes in policy R's selected arm. The R-versus-F row
(9/56, 28/56, 32/56) is a different estimand: it counts rows where the two policies disagree *at a fixed
reference*, and 28/56 and 32/56 are not reference interventions. The reference intervention under a fixed
policy is tabulated separately in `results/s147_reference_intervention.json`, whose definitions were frozen
in its docstring before computation:

| reference intervention under policy F | def→tf32-off | def→anchor | tf32-off→anchor |
|---|---:|---:|---:|
| selection state changed (incl. loss of delivery) | 35/56 | 52/56 | 34/56 |
| arm changed among rows valid under both | 15/36 | 48/52 | 16/35 |
| transitions to no valid delivery | 20/56 | 4/56 | 1/56 |
| transitions from none to valid | 0/56 | 0/56 | 17/56 |

Under policy R the same table reads 35/56, 52/56 and 19/56 selection-state changes with 24/56, 31/56 and
9/56 deliveries lost. What does not depend on the delivery policy
is the per-arm label and set-membership movement, which s145b recomputes: the anchor swap flips 341 arm
verdicts (baseline 52, compiled twin 49, each of the five IEEE tiles 48, every TF32 tile 0) and changes
set membership on 52/56 rows over the full declared pool and 48/56 over the hand-only subset; the
engine-class swap flips 145 verdicts (baseline 35, compiled twin
35, each IEEE tile 15, every TF32 tile 0) and changes membership on 35/56 full-pool and 15/56 hand-only.
The full-pool figures are the ones an earlier draft reported as 35/52 and called "delivered-status change";
they are also the correct full-pool membership counts, because the pool includes the baseline arm whose
verdict flips on exactly those rows. Both sets are defined explicitly in §1.2 and recomputed in
`results/s146_estimand_recompute.json`.

The baseline row is the headline and needs both arms named. Eager torch, which is the benchmark's own
baseline implementation and a candidate arm in the recorded pool, passes its own check on 56/56, 21/56 and
4/56 rows; the compiled arm `torch_cmp`, which is the comparator throughout this paper, passes on 52/56, 17/56
and 3/56. Neither is "the baseline" for every purpose, and the 56/21/4 figure is the eager arm.

**The direction of that movement, measured.** The table shows that verdicts move when the reference moves.
The sharper statement is that at the benchmark's 1e-4 gate they move in a direction: on seven decidable
non-low tasks — five conv/convT compositions and two 32768x32768 matmuls — the arm whose arithmetic is closer
to the FP64 accuracy anchor fails the check while the arm that shares the reference's TF32 path passes it
(`results/s126_consequence.jsonl`, `results/s127_consequence_gemm.jsonl`; 7/7 rows, 0 counterexamples, one
draw each, arms `compile_off` and `compile_B`). At 1e-2 both arms pass on those rows except the two COMP tasks
(L2/14, L2/18), whose reference is itself outside the gate. The gemm rows make the scale measurable:
71,106,047 and 15,539,411 failing elements at 1e-4, exactly zero at 1e-2. The cost side is an indication
rather than a timing claim — the accurate arm is 1.5x on L1/66 and 3.9x on L2/34, and indistinguishable on
pure matmul, measured while another tenant held the GPU at 96%.

## 2.4 What is certified rather than promised

The evaluator-exact claim in §1.3 requires that the pass labels used here are the labels the evaluator would
produce, not an approximation of them. Both margins — candidate-scaled and reference-scaled — are retained
for every cell: 56 shapes × 12 arms × 3 references = 2,016 cells
(`results/s63_engine_predicate.jsonl`). Candidate-scaled minus reference-scaled disagreement is 0 across
all 2,016 cells, so the swap labels are predicate-invariant on this population.

The scope of that certificate is exactly the population and revision it was computed on: this GB10, this
torch build, these 56 shapes, this arm pool. It is not a general claim that any tolerance formulation agrees
with any other.

## 2.5 Figure 1 — the configuration-to-verdict chain

Figure 1 is a measured chain, not a diagram of a hypothesis. Each row is a configuration that was actually
run; the engine column is a profiler observation, the deviation column is anchor-normalized, and the verdict
column is the evaluator-exact label of the baseline arm against that reference. Where a cell is a
hypothesis rather than a measurement it is marked.

| config | observed engine (profiler) | reference deviation vs fp64 anchor | baseline-arm verdict |
|---|---|---|---|
| fp32 default, 3x3 s1 C=256 small extent | WINOGRAD (measured) | $\rho_{\max}$ 10.195, frac_over 0.0052 | pass (measured) |
| fp32 default, 3x3 s2 / d2 / 1x1 C=256 | TF32_TENSOROP (measured) | $\rho_{\max}$ 251.69 / 231.9 / 110.9, frac_over 0.77-0.78 | pass (measured) |
| fp32 `allow_tf32=False`, same shapes | WINOGRAD 37 / FP32_SIMT 18 / OTHER 1 (measured) | removed 99.9% of TF32-class deviation | pass on 21/56 rows (measured) |
| fp64 anchor | FP64 (measured) | 0 by construction | pass on 4/56 rows (measured) |
| engine class from declared tuple alone | predicted at 0.6042 vs 0.5625 majority | — | hypothesis: predictor, not observation |

The last row is the only hypothesis in the figure, and it is labelled as such. The chain a reader should
take away is: configuration → engine → reference deviation → baseline verdict, with the first three columns
measured and the fourth measured, and the *prediction* of the engine from the tuple being the one weak link
(0.6042 accuracy, §3.5).

## 2.6 The input-draw axis, kept separate

The reference is one source of verdict movement; the input draw is another. They are different axes, and the
paper decomposes them only where it has measured a nested design: on three gemm tuples (below), not on the conv
population, where the honest gap named in §4 stands.

The measured input-draw effect (`results/s59_f1_input_draw.json`): re-running the selector with fresh
per-shape seeds, holding the reference fixed, changes 26 of 168 reduction arm-checks (15.48%) — 16
fail→pass, 10 pass→fail — across 11 of the 24 reduction rows; the combined 34-shape figure over both
families' 228 arm-checks is 26/228 = 11.40%, and it describes a different population, since all 26 flips sit
in reductions and none in the 60 convolution arm-checks. The reference's own max-abs value differs by a median 9.3%
and a maximum 121% (22/34 shapes above 1%); hand-passing rows go 9/12 → 12/12; and the gate arm's identity
is unchanged on all 16 rows where a gate fired. All 26 flips straddle the gate with a ratio swing of median
5.9x. The recorded run carries no seed — a producer defect, now fixed — so the flip rate is a property of
the population, not of a specific seed choice. Both fractions are disagreements between two recorded draws,
one of which carries no recorded seed, so the observation is input sensitivity, not a calibrated per-task
pass probability.

What this means for §2.3: the reference-swap numbers are computed at fixed inputs, so they isolate the
reference axis; the input-draw numbers are computed at a fixed reference, so they isolate the other axis.
Neither number may be quoted as "the" variance.

On gemm the two axes have now been separated. s133/s134 ran eight input draws × three declared procedures on three
gemm tuples (L1/14, L2/39, L2/62) with one fp64 anchor per draw: the declared procedure accounts for
$\eta^2 = 0.9975$-$0.9993$ of the deviation in log $\rho$ at $10^{-4}$, against a 1.16-1.49x
within-procedure draw spread and a 77x / 205x / 166x between-procedure ratio (`results/s133_summary.json`,
`results/s134_summary.json`). So the reference axis is a procedure axis before it is a draw axis; s137 then measured
the mapping from declarations to realizations and found it many-to-one — 12 nominal settings collapse to 2
bit-identical realizations on all six task-draws, with both booleans inert — so the reference cache key is
(task, measured realization), and the flag set, draw protocol and anchor method travel as the provenance that
produces it (§4.5k, §5.5 of the supplementary detail file). s139 repeated that grid on three conv tuples and found the same count — 2 bit-identical
clusters on 6/6 task-draws, 224x-747x apart — so the realization key holds in both families, but the
declaration→realization map is family-specific (precision on gemm, `cudnn.allow_tf32` on conv), which makes the
declaration block provenance rather than a portable key. The scope is declared: three tuples per family, one
architecture, two draws, so s122's 846x conv
draw swing stands and 5 of 25 banded rows still change gate verdicts across draws. A realization-keyed cache does not
make a verdict draw-free.

The realization key is not a verdict rule either. s141 completed the engine-class field on all 191 mapped tasks and
then tested whether the class decides the gate: of the 105 cards carrying a TF32 engine, 76 exceed 1e-4 and 29 sit
within budget with $\text{frac\_over}$ exactly 0.0, so the frozen 0.90 bar failed and the class is a prior, not a
certificate — it says which arithmetic the reference installed, while the magnitude stays a per-task measurement
(`results/s141_analysis.json`).

## 2.7 Instrument, harness, and calibration

The instrument precedes the science, so the constants a reader needs in order to judge the numbers are
stated once. On GB10 the calibration run gives 48 SMs, 24 MB L2, a copy-bandwidth peak of 259 GB/s at 16 MiB
falling to ~220 GB/s at large sizes, a single-shot launch floor of 7.5 µs and a back-to-back floor of 2.9 µs
(a two-launch delta of 2.04 µs), and run-to-run drift of 0.2% (`results/calibration.json`,
`results/e2b_floor.json`). Clock locking is unavailable on this host by permission, so the timing protocol
is interleaved A/B with L2 flush and 12 repetitions wherever the run permits it, with a reported spread; the
exceptions are stated in §4, where `r1_conv_gated.py` times arms in separate blocks. Absolute times drift
between days, and only ratios from an interleaved run are treated as drift-robust.

The elementwise triad boundary that opened the program replicated at 9.6 h with saturated bandwidth within
0.13% (torch 229.8 → 229.6 GB/s, flat 227.2 → 226.9, persistent 220.3 → 220.4), and achieved effective
bandwidth of 218-248 GB/s matches copy parity with an anchored-residual RMS of 1-2.6% at large n
(`results/e1_triad.json`, `results/e1_triad_day2.json`, `results/e1_analysis_v3.json`). That is the
instrument's validation: the bandwidth axis behaves the way a copy kernel says it should, so a boundary
measured on it is a boundary and not a harness artifact.

One harness fact that shapes every timing claim here: the benchmark times every executed candidate, not only
those that pass. An earlier draft said "timed only if they pass", which was wrong, and the difference is the
reason §3.7's accounting is stated as execution regret with validation cost separate.
