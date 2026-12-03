# Section 5 — Tolerance as a distribution axis

Every number here traces to a committed artifact; the pre-prose audit for this section is
`lab/s51_prose_audit.py` → `results/s51_prose_audit.json` (run before commit, hard-fails on a cited
number it cannot regenerate).

---

## 5.1 What the benchmark's tolerance actually admits

The benchmark scores an elementwise allclose at atol = rtol = 1e-4 against a recorded reference, with the
rtol scaled by the candidate (`eval.py` L804, `output=ref` as the first argument — verified in-repo and
re-verified by `lab/b4_direction_audit.py`, which found 0/350 corpus and 0/816 held-out label flips
between the two directions and a maximum relative budget-ratio delta of 0.59%). Two facts follow that the
published practice does not state.

**The budget is not a property of the candidate alone.** It is `1e-4 + 1e-4·|candidate|`, so an arm with
larger magnitudes is granted more absolute slack. On the LN family this is not a rounding detail: at the
official L1/40 shape, a candidate whose statistics are computed by a different reduction order fails
against a reference that is itself rounded, with failing-element budget ratios of 2.44-4.27 under the task
affine and 12.1-17.2 under a random affine (`results/b5_stage1.json`; ordinary distributions 0 failing
elements at ratio ≤ 0.077). The reference's own rounding sits 100× outside the budget on the L2/14 fold
(`results/b2_failure_corpus.jsonl`, arms A/B, 5/5 seeds), so "more accurate than the reference" and
"closer to the reference" are different properties, and only the second one passes.

**The pass boundary is a magnitude, not a margin.** `results/cf43.json` CF3 matched 60 shapes and **360
reduction arm-instances** across two measurement days and found **169 pass flips = 46.94%** under the
deployed contract. (The published 32.0% divided the same 169 flips by 528, a denominator that carried 168
cf1 rider cells: `tot` was not reset before the cf3 comparison and `tot_arm` was dead code. The corrected
denominator and the mechanism are recorded in `results/s58_review_verify.json`; the two runs differ in
population, not in flips — the flip count is unchanged.) Every flip sits at a budget ratio between 1.1e-4 and
1.8e-4 — within 80% of the bar — while the b1 factored pair, whose errors are ≤1.2e-7, never flips (0/13,
margin ≥800×). What decides a flip is the distance from the bar in units of the bar, not the family, the day,
or the arm. The cf3 comparison is a tolerance sweep over the observed profiles, not a controlled sweep of every
coordinate, so the law is scoped to those profiles. This is why §4's certificate carries a regret basis rather
than a regret number.

## 5.2 Propagation through composed graphs

The program's original intent was to propagate tolerance through composed graphs: take a per-element error
distribution measured at a kernel, compose it across a small network, and state a bound on the end-to-end
verdict. A first attempt at that was cut, by a rule frozen before the audit that would decide it
(`lab/s6_dispatcher_audit.py` docstring, committed e8c2300 pre-run).

The audit failed its own certificate-health check: under the declared pessimistic absolute-only reading,
the held-out gate-hand pass fraction is **0.0 on both families** (`results/s6_dispatcher_audit.json`;
reduction gate-hand error max 2.5e-3, conv 5.7e-2), because the held-out rows carry no `|ref|` and the
relative term cannot be applied CPU-side. The frozen rule bound and the claim was recorded as a declared
extension.

**That cut was an instrument gap, not a mechanism result**, and it is worth stating precisely what it ruled
out: it ruled out *validating a composed model from the committed CPU artifacts as they stood*. It did not
rule out composition. Two things it left unexplained pointed at the repair. First, rho is already
dimensionless — its denominator is the harness budget `atol + rtol·|R_64|` — so composition never needed
the `|ref|` column whose absence killed the audit; the claim was being tested in the wrong currency.
Second, CF3's flip mechanism (169/360 flips, all at budget ratios 1.1-1.8e-4) says the decisive quantity is
error in units of the budget, which is the shape of a dimensionless law rather than an absolute-error one.

**A9 measures that law directly** (`lab/a9_compose_prereg.md` @ 53ca881, frozen before the run; artifacts
`results/a9_compose.json`, `results/a9_analysis.json`, `ATLAS_A9.md`): six two-stage fp32 chains on GB10
with an fp64 anchor at each stage, each chain measured end to end, plus a measured input-sensitivity gain
G (budget multiples out of stage B per budget multiple into it, checked at one and ten multiples for
nonlinearity). Three rules were declared in advance — union of exceedance probability, worst-stage maximum,
and additive amplification through G. Outcome, read from the frozen rule file (`a9_analysis.rule_summary`):
the union rule **passes 4/6 and fails 2** (c5, c6); the worst-stage and additive rules pass 5/6 and fail c6,
and both clear the clean-A control. An earlier draft wrote "the union rule fails 4/6," which inverted its own
artifact.

The substance that survives is weaker than the first draft stated, and the ratio table is the reason:
ρ_end/max(ρ_A,ρ_B) is 0.981, 1.507, 1.537, 1.000, 1.971, 2.480 across c1–c6 (`results/s55_review_repair.json`
from `a9_compose.json`). **One** chain lies inside 1.0–1.5×; **five** lie within a factor of 2, which is the
bar the prereg actually declared. So the supported claim is: end-to-end budget consumption lands between 0.98×
and 2.48× the worse stage across six chains, and on five of six a factor-of-two bound holds. The
amplification term is subdominant whenever the downstream stage is the dirtier one (c1: a winograd stage at
rho 7.7 feeding a TF32 stage at rho 5353 contributes one part in ten thousand of the end-to-end number).
Bulk inadmissibility is dominated rather than compounded: where the stage fractions are large the compound
fraction is bounded by the worst stage to within 1.07×, so in these six chains a reader can carry the worse stage's frac_over
forward and be right about the 0.5 bulk threshold. That is a bounded empirical finding over six chains, not an
instruction that the worst stage always dominates; c5 below is its counterexample for the maximum statistic.

The worst-stage bound has a counterexample in my own data and it belongs here rather than in a footnote.
**c5 is two individually admissible stages — rho_A 0.0689, rho_B 0.6563 — that compose to rho_end 1.2939,
past budget.** Carrying the worse stage forward predicts admissible; the measurement says otherwise. The bulk
figure stays clean (frac_end 3.05e-5), so the failure is confined to the maximum statistic, which is exactly
the statistic the admission rule keys on. That is the sharpest limitation of the bound: it can under-predict
a tail failure when both stages are individually inside budget. The worst-stage bound is therefore a bound on
the *bulk* behaviour, not a guarantee about the tail, and it is stated that way.
The second declared exception is
deep-reduction-into-deep-reduction (matmul M1024 K8192 → matmul), where the measured end-to-end rho is
**2.34× the additive prediction and 2.47× the worst-stage prediction** — super-additive. Calling it
super-additive names the failure of this predictor; it is not a mechanism, and the paper does not claim one.

Two limits are stated rather than buried. The test does not separate "no amplification" from "additive
amplification": their predictions differ only by `G·rho_A`, which is under a factor of 1.2 of the downstream
stage on five of six chains, so both pass together. And G is a local sensitivity measured at one element of
one shape, not a Lipschitz constant; six chains are scored per-chain with no confidence interval; nothing is
claimed about three-or-more-stage graphs.

The per-element distributions remain the record of where failure mass sits and how it moves when the
reference realization changes:

- `results/b2_failure_corpus.jsonl`: 180 rows, 53 fail / 122 pass, with the failure onset in input scale
  located at ~1.78e4 (seed 45) and ~3.16e4 (seed 44) for ordinary inputs — the guard domain includes
  ordinary magnitudes, not only adversarial constructions.
- `results/e2_v3_err.json`: 1260 measurements over 3 seeds, median absolute error 2-5e-4, max 4.2e-2,
  with the tightest arm (S64_KT64) at max 4.5e-3.
- `results/r1_conv_gated.jsonl`: per-row per-arm errors at three reference realizations.

That is the same limitation sylve's posts name from the other direction — she reports that she cannot tell
which answer is closer to real arithmetic without a separate oracle — and A9 is a partial answer rather than
a resolution: it bounds composition on six chains, it does not make any single kernel's answer canonical.

## 5.3 The tolerance direction is hygiene, not a result

The published protocol and our harnesses disagreed on which side scales the rtol. Regenerating every label
under the evaluator-exact direction flipped **0/350 corpus labels and 0/816 held-out labels**, with 0 rows
in the [0.999, 1.001] band and a maximum relative budget-ratio delta of 0.59%. The B4 v1 metrics are
identical under both directions (pooled AUC .9026, 288/816 accepted, precision .9965). Recorded as a
hygiene correction — it changed the code, not a conclusion — and every harness shipped with the paper is
now evaluator-exact.

**P2 row.**
`{op_class: tolerance_axis, rule: verdicts flip at margin-to-bar ratios near 1 regardless of family;
tolerance direction is candidate-scaled per eval.py; reference rounding is not a bound; two-stage budget
consumption exceeds the worse stage by a measured factor of 1.0-2.5x, five of six chains inside a factor of
two, with two declared exceptions (a clean two-admissible-stage control composing past budget, and a
super-additive deep-reduction chain),
domain_predicate: measured on 60 shapes / 528 arm-instances (CF3), 350+816 label regenerations, and 6
two-stage chains with fp64 anchors (A9),
derived_coords: budget_ratio, margin_to_bar, frac_over, amplification_share, boundary_ref: results/cf43.json,
results/b2_direction_audit.json, results/b4_direction_audit.json, results/s6_dispatcher_audit.json,
results/a9_compose.json, results/a9_analysis.json, results/s55_review_repair.json,
variance: flip counts reported as exact integers over fixed populations; no resampling; A9 chains
determinism-verified 6/6 (bit-equal repeat runs), G linearity checked at 1x and 10x,
n_reps: 3 seeds (e2_v3_err), 2 days (CF3), 1 run per chain with determinism assertion (A9), date: 2026-10-24}`

## 5.4 The admissible frontier is tolerance-conditional (slice atlas)

The gate above is one point on a family. Recomputing admissible sets from recorded per-element budget ratios
at $\varepsilon \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$ (`results/e59c_epsilon_sweep.json`, prereg
`lab/e59_epsilon_sweep_prereg.md` frozen at `09103c0` before computation; the ratios come from
`results/e59b_budget_ratios.jsonl`, which reproduced all 672 arm-checks of `results/r1_conv_gated.jsonl`
exactly, 0 mismatches) gives a frontier that moves:

| $\varepsilon$ | admissible arms | shapes with an admissible hand arm | hand arm faster than best non-hand | frontier composition | frontier flips vs $10^{-4}$ (strict / tie / higher) |
|---|---|---|---|---|---|
| 1e-4 | 128 | 4 | 2 | torch 45 / compile 8 / hand 3 | — |
| 1e-3 | 203 | 19 | 10 | torch 37 / hand 13 / compile 6 | 10 (8 / 2 / 0) |
| 1e-2 | 293 | 32 | 24 | torch 25 / hand 21 / compile 6 / hand-tf32 4 | 24 (23 / 1 / 0) |
| 1e-1 | 672 | 56 | 27 | torch 21 / hand-tf32 28 / compile 7 | 30 (29 / 1 / 0) |

Normalised by behaviour rather than by arm name, the same record is smaller: across the 12 nominal arms per
shape there are 3-4 distinct candidate-scaled budget ratios (median 3, max 4, mean 3.07), because the five
`imp_*[ieee]` tiles share one ratio, the five `imp_*[tf32]` tiles another, and `torch`/`torch_cmp` a third
(`results/s60_pool_diversity.json`, computed from `results/e59b_budget_ratios.jsonl`). The signature there is a
**ratio-class signature** — the rounded candidate-scaled budget ratio — not a distinct output tensor; four shapes
carry four such classes rather than three (`m3m2` (1,4,256), (4,4,64), (4,4,256), (1,7,64)), so the error-axis
classes sum to **172** across the 56 shapes. Under the same convention the admissible class-cells are
**60 / 75 / 93 / 172** at $\varepsilon$ = 1e-4 / 1e-3 / 1e-2 / 1e-1 (`results/s62_resolution.json`, which
reproduces both counts from the committed rows), so the arm growth 128→203→293→672 is 60→172 class-cells, not
32→168. The arm counts stay in the table above because they are what a pool reports; the class-cell counts are
the honest denominator for any claim about how many distinct *behaviours* become admissible.

The speed axis is **not** aliased at the resolution at which the pool was measured, but the count is
resolution-dependent and must be quoted with its resolution. At exact recorded precision 654 of 672 joint
(error, median-time) signatures are distinct; collapsing pairs whose median times differ by less than the
recorded 12-repetition spread leaves **600 of 672**, and at a 5% decision resolution (the scale of the delivery
deltas this paper argues about) **518 of 672** (`results/s62_resolution.json`, prereg in the script's docstring;
class-cell counts are resolution-free because they are exact ratio classes). So selection inside an admitted
class remains a measurement problem rather than an aliased lookup, but the honest statement is "654 at exact
precision, 600 at measurement resolution, 518 at 5%" rather than a bare count. Scope: this conv pool, this arch,
this revision.

The first flip appears at $10^{-3}$. Of the 10/24/30 identity changes, 8/23/29 move to an arm with a strictly
lower recorded median and 2/1/1 are exact ties; no flip is to a slower arm. A tie is an admission change, not
a performance change — at $10^{-2}$ the shape `a2` (2, 6, 48) moves from torch to an IEEE hand arm at the same
recorded median of 0.028384 ms — and some non-tied changes have overlapping timing IQRs, so the strict column
is the count of resolved speed changes and IQR separation alone is not a significance test. At the benchmark's
own fp16/bf16 tolerance ($10^{-2}$) the fastest admissible arm changes on 24 of 56 conv shapes, 23 of them to
a strictly faster arm, and 24 shapes have a hand arm that is both admissible and faster than the best
admissible torch or compiled arm.

Pairwise class dominance moves while the 1e-4 engine-class partition stays fixed: hand-ieee beats hand-tf32 on
4 shapes at 1e-4 and 27 at 1e-2, and torch beats hand-ieee on 52 shapes at 1e-4 and 24 at 1e-2. These counts
are admission counts rather than speed comparisons: each counts shapes where the named class has an admissible
member and the other does not, or where its admissible member is faster, and the second reading applies only
where both classes are admitted. What the movement rules out is a single fixed, tolerance-independent
admission rule. It does not rule out a shape-and-tolerance-conditioned precision-class rule: the five IEEE arms
carry one candidate-scaled ratio per shape and the five TF32 arms likewise, so a rule keyed on (shape,
$\varepsilon$, precision class) reproduces every hand admission in the record, with recorded timings then
selecting among the admitted arms. That class-conditioned rule is the alternative the measurement leaves
standing, and the paper states it as such rather than as excluded.

The kill clause was written before the run: invariant frontier identity at every $\varepsilon$ would mean the
gate framing is adequate and the "tolerance is a free variable" disagreement gets withdrawn. It did not fire,
so the paper claims the slice form and states its scope plainly — conv 3x3 s1 p1 fp32 only, 56 shapes from
three declared grids, one device, one reference realization per shape, timings inherited from the r1 record
rather than re-measured. The instrument is worth one line because it failed first: rebuilding admissibility
from recorded maxima agreed on 587/672 (87.35% against a 95% bar) and over-admitted on 21 shapes, since a
max-based threshold is too generous at atol-dominated elements; that leg was discarded and the per-element
recorder replaced it.

## 5.5 The reference's budget share belongs to a declared procedure, not to the input draw

Every statement above is about the candidate side of the budget. The reference side has coordinates of its own,
and they are not the draw. A reference's budget share — the $\\rho$ and frac_over a certificate would quote — is a
property of a **declared procedure**: the flag set (`cudnn.allow_tf32`, `torch.backends.cuda.matmul.allow_tf32`,
`float32_matmul_precision`), the draw protocol that produced the reference, and the anchor method used to score it.
That is not a bookkeeping preference. s133's first run measured two arms declared as differing only in the matmul
flag and found them bit-identical, because `set_float32_matmul_precision("highest")` disables matmul tf32 regardless
of the flag; the arm definition had to be rewritten by precision setting under an amendment committed before v1, and
the v0 run was kept. A tolerance claim whose procedure is not stated is therefore under-specified in a way the
benchmark itself does not flag, since the harness at rev 423217d contains no tf32 declaration at all (§4.5k).

s133 and s134 then separated the procedure axis from the draw axis on three gemm tuples (L1/14, L2/39, L2/62), eight
draws per tuple with one fp64 anchor per draw. On log $\\rho$ at $10^{-4}$ the procedure explains
$\\eta^2 = 0.9993$ [0.9989, 0.9999], $0.99852$ [0.99806, 0.99947] and $0.99752$ [0.99623, 0.99933] of the deviation;
the between-procedure ratio is 77x / 205x / 166x against within-procedure draw spreads of 1.16x / 1.29x / 1.49x,
and the shipped tf32 procedure exceeds the gate on 8/8 draws while the fp32 arm does so on 0/8
(`results/s133_summary.json`, `results/s134_summary.json`). Combined $\\eta^2_{\\text{task}} = 0.0703$ against
$\\eta^2_{\\text{procedure within task}} = 0.9279$, so the reference cache a reader builds should be keyed by
(task, declared procedure), refined below to (task, measured realization) once the declared block is shown to map
many-to-one onto realizations, and per-candidate anchoring is unnecessary on these tuples. s135 attaches that block to
all 191 cards and ships the 27-row procedure-keyed gemm column; the share starts as the s95 band 0.25-0.75 rather
than a per-row point, and s136 (below) replaces it with a measured per-task share on the 8 rows it ran.

**The declared block is a recipe, not a key.** s137 tested the mapping the declaration standard implies on the same
three gemm tasks: 12 nominal settings per task-draw (`cudnn.allow_tf32` × `matmul.allow_tf32` × precision) collapse
to **2** bit-identical clusters with identical membership on all six task-draws, both booleans inert at every
precision, and `high` bit-identical to `medium`
(`results/s137_summary.json`, `results/s137_analysis.json`). The two realizations are an FP32_SIMT kernel (rho
0.0393-0.0560) and a TF32 tensorop kernel (rho 2.97-41.55), 75.6x-206x apart, with the repeat control bit-identical
6/6 (`results/s137b_repeat.jsonl`). s139 repeated that grid on three conv tuples (L1/66 3D asymmetric, L1/62 2D
square-input asymmetric kernel, L1/67 1D) and got the same count — 2 bit-identical clusters on 6/6 task-draws,
sizes 6/6, 224x-747x apart, FP32_SIMT 0.0065-0.021 with frac_over exactly 0 against TF32 4.609-5.506 with frac
.152-.206, both admissible at 1e-2 (`results/s139_summary.json`, `results/s139_analysis.json`) — but the partition
there is reproduced by `cudnn.allow_tf32` (6/6) and not by the precision setting (0/6), the inverse of the gemm
result. So a declared procedure determines which realization a reader gets, but many declarations land on the same
one — the cache key that survives is (task, measured realization), with the declaration block carried as provenance
rather than as the key, and the declaration→realization map is family-specific, so a flag block cannot be carried
from gemm to conv and still predict the realization.

s136 then priced what that realization costs on the benchmark's own rows: on 8 of the 27 gemm rows the reference's
budget share under the shipped procedure is 0.9888-1.0000 with the mirror share 0.0, frac_over spans 1.19e-4 to 1.0
(four decades), and the shipped procedure exceeds 1e-4 on 8/8 draws while the accurate one is admissible 8/8. The
synthetic 0.25-0.75 band does not transfer, and the reason is structural — the benchmark's candidate stand-in is a
near-exact arm, so the split is one-sided by construction. The column therefore ships a per-task share and a rate
(1.0 under the shipped procedure, 0.0 under the accurate one on every measured row), not a constant.

**The realization is a key, not a verdict.** s141 asked whether the engine class could stand in for the measured
realization on the 191 cards without a per-draw hash, and whether the realization then decides the tolerance verdict.
The class field was completed to all 191 rows by restricted-profiling the 46 dominance-blind cards under the shipped
default with a whole-model fp64 anchor (46/46 ok; 112 TF32 tensorop engines, 16 FP32_SIMT, 36 other arithmetic, 15
no-compute, 11 FP64-labelled by name pattern), but the verdict test failed the frozen bar: of the 105 TF32-engine
cards, 76 exceed 1e-4 (72.4%) and 29 sit within budget with frac_over exactly 0.0 — small-K gemm, convT and
elementwise shapes. A class-alone rule reaches 0.8115 against a base-rate rule's 0.5654, so the class is a usable
prior and not a certificate. A type-aware audit of the same labels (`results/s148_label_audit.json`,
`results/s148b_audited_census.json`) changes 74 of 200 rows, removes the FP64 class entirely — every FP64 label was a
`dgrad` name match on a float engine or a `double` scalar parameter in a pointwise kernel — and leaves 116 TF32
tensor-op, 27 FP32_SIMT, 33 no-compute and 15 unknown, with 82 of 116 TF32 rows over the gate and accuracy 0.8168.
So the class field fixes that a tensor-op engine is installed, not which arithmetic each reference installed, and the
tolerance verdict still needs the per-task measured magnitude: a reader who knows the
engine class knows what to expect, not what the gate will say.

Two limits stay attached. The decomposition is three tuples per family (gemm for the procedure/draw split, gemm and
conv for the realization count), one architecture, so it does not license a population statement; and the draw axis
is not thereby eliminated — 5 of 25 banded rows still change their gate
verdict across draws (§4.5k), and s122's conv swing reaches 846x, so the small draw term measured here is a fact
about these tuples rather than about references in general. What the decomposition does establish is the ordering:
where a procedure is declared, the draw is a perturbation on the procedure, not a co-equal axis.

**P2 row.**
`{op_class: gemm and conv (procedure axis), rule: the reference's budget share is a property of the declared procedure
(flag set, draw protocol, anchor method), not of the input draw; eta²_procedure 0.9975-0.9993 against a 1.16-1.49x
draw spread on three tuples, and because 12 declared settings collapse to 2 bit-identical realizations in both
families (gemm: FP32_SIMT 0.0393-0.0560 vs TF32 tensorop 2.97-41.55, 75.6x-206x, booleans inert; conv:
0.0065-0.021 vs 4.609-5.506, 224x-747x, cudnn.allow_tf32 keyed and precision inert; membership stable across draws
and tasks, kills unfired) the reference cache key is (task, measured realization)
with the declaration block as provenance and a family-specific declaration→realization map; the per-task share is
one-sided (0.9888-1.0000 vs 0.0) and spans four
decades in frac, so it ships per task,
domain_predicate: 3 gemm tuples (L1/14, L2/39, L2/62) x 8 input draws x 3 declared procedures + 3 gemm tasks x 2
draws x 12 nominal settings (72 cells) + 3 conv tuples (L1/66, L1/62, L1/67) x 2 draws x 12 nominal settings
(72 cells) + 8 gemm rows x 8 draws x 3 procedures, one fp64 anchor per draw, fp32,
GB10 sm_120, rev 423217d, derived_coords: [eta²_procedure, within-procedure draw spread, between-procedure ratio,
log rho at 1e-4, realization count under the declared setting grid, family-specific declaration→realization map],
boundary_ref: results/s133_summary.json,
results/s134_summary.json, results/s135_summary.json, results/s135_procedure_column.json,
results/s136_analysis.json, results/s137_summary.json, results/s137_analysis.json,
results/s139_conv_grid.jsonl, results/s139_summary.json, results/s139_analysis.json,
variance: eta² CI by 2000 draw resamples, controls K0/K1 bit-identical, repeat control 6/6, anchors self-checked
<=2e-16 where chunked, n_reps: 8 draws per tuple + 2 draws x 12 settings per task, date: 2026-11-30}`
