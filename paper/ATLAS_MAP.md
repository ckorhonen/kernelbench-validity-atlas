# ATLAS_MAP.md — the evaluator validity map on the full KernelBench population (s105/s105b/s105c)

Status: base rate + engine-class column measured on 200/200 tasks at rev 423217d, GB10. One draw per task, inputs from
each task's own generators under seed 0 (s71's convention), reference at the benchmark's default flags, fp64 anchor
element-chunked. This is a survey, not a precision measurement. **s107/s107b re-keyed 191 of those tasks under ONE
declared procedure (benchmark flags, both tf32 on); the M2 and strict-gate counts below are procedure-A statements and
are superseded by the re-keyed table at the end of this file.**

## What was measured (s105, from committed records)

s105 joined s71_full_audit (192 anchor-admissible rows) and s76_anchor_coverage (8 rows, coverage closure) and computed
the base rate BEFORE any GPU work — the 24-task pilot the 11-13 reflection committed was a re-measurement of a
population already on disk (the same class of error as the eleven "deferred" flip-table citations). Branch rules were
frozen in the script docstring and committed (b7f98c4) before the script ran.

- **M1_BASE_RATE_NARROW**: 1/103 non-conv rows above rho 0.1 at 1e-4 (0.97%), and that row is L1/76
  conv_standard_1D_dilated_strided (conv-class, unlabelled op_class in the s76 record). True non-conv count above 0.1
  is 0/95.
- **M2_BENCH_GATE_NONBINDING**: 0/200 tasks exceed at the shipped 1e-2 gate; max rho_bench 0.1194 (conv-class).
- Strict-gate exceedances: 55/200 = 25 conv + 28 conv_transpose + 1 gemm + 1 conv_standard_1D. Max rho_strict 11.94,
  max frac_strict 0.5495.

## The class-conditioned map (s105b + s105c)

s105b profiled the reference call for all 200 tasks (200/200 ok, 378 s, no timing claims) and labelled the dispatched
engine with s63's classifier verbatim; s105c joined it to s105's rows (200/200 joined, 0 misses) and repaired one
classifier defect by name (see below).

| op_class | engine_class | n | n>0.1 | n exceed 1e-4 | median rho_strict | max rho_strict |
|---|---|---|---|---|---|---|
| conv | TF32_TENSOROP | 26 | 25 | 23 | 1.947 | 3.277 |
| conv_transpose | TF32_TENSOROP | 31 | 27 | 24 | 1.660 | 3.985 |
| conv | FP32_SIMT | 16 | 0 | 0 | 0.00235 | 0.00725 |
| conv_transpose | FP32_SIMT | 10 | 0 | 0 | 0.00110 | 0.00832 |
| conv | OTHER | 8 | 2 | 2 | 0.00112 | 11.937 |
| conv_transpose | OTHER | 6 | 4 | 4 | 1.078 | 5.320 |
| gemm | TF32_TENSOROP | 46 | 0 | 1 | 0.02353 | 0.07473 |
| gemm | OTHER | 1 | 0 | 0 | 0.000149 | 0.000149 |
| elementwise | TF32_TENSOROP | 6 | 0 | 0 | 0.02376 | 0.04203 |
| elementwise | OTHER | 10 | 0 | 0 | 0.000369 | 0.00171 |
| reduction | OTHER | 12 | 0 | 0 | 0.000634 | 0.04978 |
| norm | OTHER | 2 | 0 | 0 | 0.006457 | 0.01244 |
| pool | OTHER | 5 | 0 | 0 | 0.0 | 0.00151 |
| softmax | OTHER | 2 | 0 | 0 | 0.000365 | 0.000730 |
| attention | CUTLASS | 1 | 0 | 0 | 0.00309 | 0.00309 |
| other | OTHER/FP64 | 10 | 0 | 0 | <=0.00072 | 0.00072 |

Every row exceeds zero times at the shipped gate; the whole map is non-binding at 1e-2.

## The decisive comparison

The same engine class does not carry the same budget. conv|TF32 and gemm|TF32 are both TF32 tensorop dispatches, and
their rho_strict medians differ by ~80x (1.947 vs 0.0235) with gemm's maximum (0.0747) below conv's median. So class is
necessary but not sufficient, and the extra factor is not depth alone in the naive sense — gemm's K is often larger.
The candidate mechanism was conv-specific: layout-transforming im2col/indexed-gemm paths accumulating through a
different tree than a single GEMM. **That reading is retracted by s106/s106b/s106d — the ~80x gap is a flags-crossing
join, not an op-class property** (see the section below). Under one flag regime, conv and gemm references at matched
accumulation depth and matched scale are indistinguishable.

Within conv, the class split is decisive: FP32_SIMT conv rows max out at rho 0.0072, i.e. 140x below the TF32 median.
That is the mechanism the paper already carries (s63/s72: disabling TF32 cleans the reference) now measured on the
population rather than on 56 curated tuples.

## Classifier defect found and repaired (recorded, not erased)

s63's CLASS_PATTERNS maps any kernel name containing "dgrad" to FP64. cuDNN names the conv_TRANSPOSE forward kernel
`dgrad*`, and the reference runs in fp32, so 10 conv_transpose rows came out labelled FP64. s105c relabels by name
(FP64 only if dgemm|fp64|double without dgrad; dgrad-named kernels go TF32_TENSOROP if they carry tf32/tensorop/1688,
else FP32_SIMT). Original labels are retained in the output as engine_class_s63. After the repair, conv_transpose
splits 31 TF32 / 10 FP32_SIMT / 6 OTHER, and the 10 relabelled rows are all clean at 1e-4 (max rho 0.0083) — so the
defect would have overstated the class as precision-related rather than dispatch-related.

## The class gap is a flags-crossing join (s106/s106b/s106c/s106d) — s105c's "class necessary, not sufficient" retracted

s106 built a matched ladder with all three arms at implied accumulation depth K=1728, ~2.917M outputs, unit-normal
inputs with weights scaled 1/sqrt(K) so |A|max is matched (5.17/5.11/5.18), and the benchmark's flags
(cudnn.allow_tf32=True, matmul.allow_tf32=True): G = matmul 1708x1728x1708, C1 = conv 1x1 C_in=1728 (no spatial
transform), C3 = conv 3x3 C_in=192 (s103b's tuple). Eight paired draws. Controls clean: K1 reference repeat
bit-identical 24/24, K2 fp64 anchor self-check rel 0.0, K3 every arm TF32_TENSOROP on every draw (G and C1 dispatch
cutlass_80_tensorop_s1688gemm_256x64_16x4 at align4/align1, C3 the cudnn fprop 128x64_32x3 nhwc instance).

Result: median rho_1e-4 is 13.04 (G) / 13.29 (C1) / 13.79 (C3) — ratios R1 1.02, R3 1.06, R13 1.04. Frozen branch
**BRANCH_SCALE_DEPTH_ONLY**: at matched depth and matched scale there is no conv-specific term at all.

s106b swept the scale (g in 0.0156..16, u 0.18..183, 2 draws per level, prereg frozen before its rows): ratios stay
1.03-1.13 at every level, log-log slopes 0.946/0.961/0.973 — **BRANCH_CLASS_GAP_INVARIANT**, and the slopes replicate
s91's extremum law (.965/.948) on three new arms. So the collapse is not a saturation artifact of the single point.

s106c re-expressed the map in the s91 coordinate: conv|TF32 med_u 3.41 with rho/u 0.558, gemm|TF32 med_u 40.47 with
rho/u 0.0005 — a 1147x difference in scale-normalized deviation, and only 11.9x in u. So u alone does not explain the
map's gap.

s106d tested the remaining explanation on the benchmark's own tasks (10 gemm|TF32 rows + 3 conv controls, chosen as the
cheapest by s71's recorded t_fp64_s; task generators at seed 0; each run measured against a chunked fp64 anchor in two
flag modes). **BRANCH_FLAGS_ARTIFACT**: all 10 gemm rows label FP32_SIMT (or FP64) under s71's default set_cfg(True,
False) and TF32_TENSOROP under set_cfg(True, True); median rho moves 0.039 -> 2.974, per-row ratios 11-358, 10/10 at or
above the prereg's 10x bar. The three conv controls do not move at all (rho_a == rho_b bit-for-bit on 2/3, 1.000 ratio
on the third), which is what a cudnn-only flag does when the cublas flag changes.

The mechanism is a record join, not an arithmetic property: s71's "default" configuration is cudnn TF32 on and **cublas
matmul TF32 off** (lab/s71_full_audit.py:184), while s105b labelled engines with matmul.allow_tf32=True
(lab/s105b_map_engine_class.py:98). s105c therefore compared a fp32-SIMT gemm reference's deviation against a
TF32-tensorop engine label. Under one flag regime gemm's rho is 2.97, i.e. within 1.5x of conv's 1.947.

Consequence for the map: the class column stands as an observation, but the "same class, 80x apart" statement is
withdrawn. The correct statement is that the reference's deviation is set by the arithmetic the reference actually runs
(flag regime) times the scale u — both measured here, neither requiring an op-class coordinate. The paper's §2.4 /
column note carry this, not the hypothesis.

Prereg slip recorded, not repaired: s106d's K1 tie-out clause assumed my element-wise rho and s71's global
maxabs/(atol+rtol*refmx) were the same statistic; they are not, so tie_out_rel ranges 0.03-1.71 and the clause is
uninformative. The branch does not depend on it (the ordering is identical on 13/13 rows).

## Validity domain and non-claims

Scope: GB10 sm_120, torch 2.14.1+cu130, rev 423217d, one input draw per task, benchmark-default flags, fp64 anchor
element-chunked. Not claimed: that the labels are stable across draws (s96/s99 measured a 1.4-1.5x amplitude lottery on
one tuple, so a single-draw row is a survey entry); that engine class is an op-class property (s102 showed it is a
whole-tuple dispatch decision, so the column is an observation per task); that the conv-vs-gemm gap is mechanistically
attributed (hypothesis above). The shipped-gate statement (0/200, max 0.119) is conditional on the benchmark's own
weight normalization, as s90 established (11/24 exceed at unit scale).

## Reproduce

`python3 lab/s105_map_base_rate.py` (CPU, joins committed s71/s76 records), then on spark
`python3 lab/s105b_map_engine_class.py` (GPU, 378 s), then `python3 lab/s105c_map_join.py` (CPU join + relabel).
Artifacts: results/s105_map_base_rate.{json,csv}, s105b_map_engine_class.{jsonl,json}, s105c_map_join.{json,csv}.

## s107/s107b — the map re-keyed under ONE procedure (2026-11-15)

Preregs frozen pre-run and committed before any row: lab/s107_prereg.md (33ce98a), lab/s107b_prereg.md (declared
extension). Runners lab/s107_rekey_map.py, lab/s107b_rekey_rest.py. Artifacts results/s107_rekey_map.jsonl (85/85 ok,
146.3 s), s107_summary.json, s107b_rekey_rest.jsonl (107 rows, 106 ok, 1 dtype error L1/95), s107b_summary.json.
Procedure A = s71 default (cudnn tf32 on, matmul tf32 off). Procedure B = the benchmark's own flags (both on).
Element-wise rho is the evaluator predicate's own normalized margin; the global proxy is s71's
maxabs/(atol+rtol*ref_max).

### Re-keyed map, 191 tasks, one procedure (B)

| column | n | med rho_ew 1e-4 | med frac_over | exceed ew 1e-4 | exceed ew 1e-2 | exceed global 1e-4 |
|---|---|---|---|---|---|---|
| gemm TF32 | 46 | 2.42 | 0.0019 | 28 | **2** | 21 |
| conv_transpose TF32 | 28 | 3.31 | 0.0557 | 23 | 0 | 20 |
| conv TF32 | 25 | 4.57 | 0.1508 | 23 | 0 | 23 |
| conv_transpose OTHER | 9 | 1.54 | 0.0 | 5 | 0 | 5 |
| conv OTHER | 10 | 0.0014 | 0.0 | 2 | 0 | 1 |
| elementwise TF32 | 6 | 0.63 | 0.0 | 2 | 0 | 1 |
| conv FP32_SIMT | 15 | 0.0038 | 0.0 | 0 | 0 | 0 |
| conv_transpose FP32_SIMT | 10 | 0.0011 | 0.0 | 0 | 0 | 0 |
| reduction OTHER | 12 | 0.0007 | 0.0 | 0 | 0 | 0 |
| all other classes | 30 | <=0.0065 | 0.0 | 0 | 0 | 0 |

Totals under B: 83/191 element-wise exceedances at 1e-4, 2/191 at 1e-2; global proxy 71/191 at 1e-4 and 0/191 at 1e-2
(max 0.127). Procedure A totals for comparison (s105c): 55/200 at 1e-4, 0/200 at 1e-2.

### Three findings

1. **The 80x class gap does not survive the re-key.** Under one procedure the three TF32-tensorop columns are
   2.42 / 3.31 / 4.57 (spread 1.89x), gemm lowest. Frozen P1's coded rule printed BRANCH_MAP_CLASS_GAP because it
   compared gemm against the 8-row conv|OTHER column (median 0.0015) instead of the conv|TF32 baseline the prereg
   named — a prereg coding slip, recorded not repaired. Intent-consistent reading: spread 1.89x > the 1.5x homogeneity
   bar and both gaps < 3x => **BRANCH_MAP_MIXED**: the op-class gap is gone, the columns are of one order, and class is
   not a magnitude coordinate. Magnitude is per-task and per-procedure.
2. **M2_BENCH_GATE_NONBINDING is statistic-dependent and is retracted as a universal statement.** Under B, two gemm
   tasks have elements violating the benchmark's own shipped 1e-2 allclose predicate against an exact fp64 computation:
   L2/14 `14_Gemm_Divide_Sum_Scaling` (rho_ew 16.48, frac_over 1.95%) and L2/18
   `18_Matmul_Sum_Max_AvgPool_LogSumExp_LogSumExp` (1.22, 0.098%). The global max-margin proxy reports 0/191 with max
   0.127, so the old headline holds only for that proxy. The reference fails its own gate on 2/191 tasks when it runs
   with the benchmark's flags.
3. **The strict-gate exceedance count is procedure-dependent, not a population property**: 55/200 under A becomes
   83/191 under B (element-wise), 71/191 by the global proxy. The gemm column moves 1 -> 21 (global) / 28 (element-wise);
   conv columns barely move (conv 25 -> 23 by the global proxy), which is the discriminator that makes this a procedure
   effect rather than a measurement change.

### Instrument findings

- **Repeat-consistency is kernel-class-conditional.** s107b's K1 (procedure-B repeat bit-identical on the first three
  rows) failed 2/3: L1/72 and L1/77 conv_transpose dispatch `convolveNd_dgrad_float_engine` and are NOT bit-identical
  across two calls in one process with fixed inputs and flags. s107's K1 held 3/3 and s66/s72 held 26/26, all on conv
  forward (fprop) rows. The paper's "repeat-consistent over the declared tuple" therefore needs its scope narrowed to
  the populations measured; cuDNN's dgrad engine is a named exception. Magnitude of the difference is not yet recorded
  (debt).
- Classifier slip re-introduced: s107/s107b copied s63's patterns, where `dgrad` -> FP64, which s105c had repaired for
  conv_transpose forward. Relabelled by name for this table (dgrad float engine -> FP32_SIMT; three convT tasks whose
  top-1 kernel is a softmax / layout transform / elementwise kernel stay OTHER). Relabelling, not re-measurement.
- Tie-out to s71 is non-binding (median tie_out_rel 0.10, 66% of rows > 0.05): inputs differ from s71's draw, as
  declared in the prereg. The ordering is unaffected.
- One row errored: L1/95 (op_class other) raises "expected target dtype to be Long or Byte, but got Float" under the
  fp64 anchor cast. Declared, not silently dropped: 106/107.

### Non-claims

One draw per task; one arch (GB10 sm_120); one repo rev (423217d); no timing claims. Engine labels are per-task
observations under a named procedure. The two shipped-gate failures are single-draw statements; the 16-draw band on
flagged rows remains owed (fifth deferral).

Reproduce: rsync lab/ to spark, then `~/kernelbench/.venv/bin/python s107_rekey_map.py` (146 s) and
`s107b_rekey_rest.py` (417 s); artifacts read back with sha verification.

### s108 — the two shipped-gate failures are TF32-procedure-carried, and the gate certifies agreement (2026-11-15)

Decomposition of the two tasks s107 found violating the shipped 1e-2 predicate against exact fp64. Prereg
`lab/s108_prereg.md` @ `253151a`; artifacts `results/s108_gate_decomp.jsonl` (2/2 ok), `s108_summary.json`,
`s108_screen.json`; sha read-back 3/3 MATCH. Arms per task: reference under the benchmark's flags (B), reference
with matmul tf32 off (A), torch.compile under each, chunked fp64 anchor. K1 reference repeat bit-identical 2/2,
K2 anchor 0.0.

- Ownership: **BRANCH_PROCEDURE_CARRIED** on both. Under A the reference's shipped-gate fraction is exactly 0.0
  (rho_ew 0.0603, 0.00516) against 0.0195 / 0.00098 under B (16.48 / 1.22). The failing elements do not survive the
  flag change, so the map's 2/191 statement is a statement about the reference's arithmetic procedure, not about
  its algorithm. §4.5 gains a procedure-dependence instance, not a third algorithm instance.
- **SHIPPED_CONSISTENCY** on both: compile under the same flags passes the benchmark's own check against the
  reference (vs-ref rho_ew 0.0275 / 0.0004, allclose True) while the reference is 16.48x / 1.22x the gate away from
  exact fp64. On L2/14 the compile arm's deviation from the anchor equals the reference's to every printed digit
  (rho_ew 16.4779), so the deviation belongs to the shared TF32 arithmetic.
- Mechanism: both are `gemm -> sum(dim=1)` to one scalar per row; per-row |Δ| is uncorrelated with |X|
  (Spearman 0.054 / 0.013) while rho is (−0.610 / −0.581). L2/14's scalar conditioning model predicts frac
  0.01855 vs 0.01953 measured (20/1024 rows, |X| < 94.6). L2/18 prints **MECH_NOT_CANCELLATION** under the frozen
  rule (frac_pred 0.0 vs 1/1024) because its error has a tail (d_max = 3.3x d_med): conditioning is necessary but
  not sufficient.
- K4 text screen (declared heuristic): "matmul then full-axis keepdim reduction" hits 5/250 sources, recall 2/2,
  precision 2/5 (L2/51 1.6e-4, L2/56 8.3e-5, L2/80 0). Token order is a hypothesis generator; the discriminator is
  whether the reduction's magnitude can approach the per-element error scale.

Non-claims: two tasks, one draw each, one arch, one repo rev, no timing claims; the conditioning model is a model
(scalar error scale), and it is reported as failing on L2/18 rather than fitted.


## s109/s109b — the map's type-A band and the boundary is a rate, not a label (2026-11-15)

Preregs frozen pre-run (lab/s109_prereg.md, lab/s109b_prereg.md). Artifacts results/s109_draw_band.jsonl
(128/128 ok), s109_summary.json, s109b_draw_boundary.jsonl (32/32 ok), s109b_summary.json, sha read-back 4/4.

Draw axis = a benchmark task instance (`torch.manual_seed(d)`, `get_init_inputs()`, `get_inputs()`,
`Model(*init)`), d = 0..15; procedure B throughout; evaluator-exact rho at 1e-4 against a chunked fp64
anchor. Instrument: K1 8/8 bit-identical at draw 0, K2 anchor self-check 0.0/1.4e-16, tie-out to the
s107/s107b recorded rows 0.0 on 8/8 and 0.000/0.004/0.016 on s109b's three rows.

**Away from the boundary the label is draw-stable and the band is small.** Eight flagged rows
(3 conv, 3 conv_transpose, 2 gemm, the cheapest by s71 t_fp64_s) x 16 draws: every row exceeds at
every draw (exceed rate 1.0), rho CV 3.6-7.5%, per-row max/min 1.18-1.35x. Frozen branch
BRANCH_DRAW_STABLE (max CV 0.0745 <= 0.10). The single-draw rows of this population are therefore
draw-stable at 10% CV, and the schema can carry the measured band instead of an unqualified number.

**At the boundary the label is not stable, and the map must ship a rate.** Of the whole 191-row map
exactly 3 rows lie in rho [0.85, 1.30]; the flagged one, L2/77 conv_transpose (recorded 1.147), over
16 draws gives rho 0.958-1.648 (mean 1.243, CV 14.4%), frac at 1e-4 up to 5.13%, and **exceed rate
0.9375** — 1 of 16 draws falls under the gate. Frozen branch **BRANCH_BOUNDARY_RATE**. So a
boundary-adjacent row cannot ship a pass/fail label at 1e-4; it ships a rate, and the 83/191 strict-gate
count is draw-conditional only on those 3 rows. s110 (next section) measured all 23 rows in [0.5, 2]
and replaced the ±3 guess with a measured interval: 79.3–84.6 tasks.

**dgrad repeat non-determinism has a magnitude and it is immaterial in rho units.** s107b's K1 failed on
L1/72 and L1/77 (cuDNN dgrad conv_transpose). 8 draws x 2 in-process repeats each: 0/16 bit-identical,
delta_rho_repeat 0.00087-0.00180 (mean 0.0010 / 0.0015 per row), i.e. **<=0.18% of the budget** — the
repeat noise is bit-level and ~500x below the gate margin, so it cannot flip a verdict by itself.
BRANCH_REPEAT_MAGNITUDE. s109's 8/8 identical rows confirm the non-determinism is row-specific, not a
conv_transpose class property.

**Class labels are a dominance observation with a known failure mode.** On L2/15 two of 16 draws put
`at::native::elementwise_kernel` in the profiler's top slot, so the label read OTHER while rho stayed
1.67-1.71. The label is "the dominant kernel in the call", not "the conv engine"; it must be quoted with
its top-1 name, which the row schema now requires.

Non-claims: one arch (GB10), rev 423217d, procedure B, 11 rows and 16 draws; no timing claim; the
[0.5, 2] band is scoped by the 3 rows measured in it, not by all 23; s109b did not re-measure the 1e-2
gate on L2/77 (declared).


## s110 — the 83/191 count measured as an interval, and where the draw instability actually sits

Prereg lab/s110_prereg.md (commit ed66eeb, frozen before any row; runner path fix committed separately as a
mechanical fix before any ok row). Population: every row of the re-keyed map with B_strict.rho_ew in [0.5, 2.0]
— 23 rows, 14 recorded above the gate and 9 below — 16 draws each, procedure B, chunked fp64 anchor,
evaluator-exact statistics. 368/368 cells ok in 910 s. Instrument: K1 23/23 in-process repeats bit-identical,
K2 fp64 anchor self-check 0.0, tie-out to the recorded row 23/23 at <= 3e-14. Artifacts
results/s110_band.jsonl, s110_summary.json, s110_picked.json, s110_analysis.json; sha read-back 3/3 MATCH.

**The count is a band, not a point.** Seven rows exceed at 0/16 draws and eleven at 16/16; five are mixed:
L2/98 gemm 1/16 (0.0625), L2/100 conv_transpose 3/16 (0.1875), L2/93 conv_transpose 7/16 (0.4375), L2/48 conv
11/16 (0.6875), L2/77 conv_transpose 15/16 (0.9375). The summed exceed rate is 13.3125 against 14 recorded, so
the ensemble count is 82.31 with a Wilson-summed 95% interval of 79.34-84.58; the single-draw 83 sits inside
it. The strict-gate headline ships as **82 tasks (+-3)** at 1e-4, not 83. s109b's L2/77 rate replicates exactly
(0.9375), which is the cross-tick replication a rate needs before it is quoted.

**The instability is not where the recorded number suggested.** The prereg predicted the mixed rows would be
those recorded in [0.72, 1.30]; there is one miss — L2/93 recorded 1.5417 but exceeds in only 7 of 16 draws, so
a single draw overstates its exceedance probability. The pattern that does hold is by label: of the four
OTHER-labelled rows in the band, three are mixed (L2/48, L2/93, L2/100), while the mixed TF32 rows sit at the
low rates (L2/98 0.0625, L2/77 0.9375). Type-A band by label group: TF32-labelled rows span 1.06-1.86x with CV
<= 0.194; OTHER-labelled rows span 1.19-4.44x with CV up to 0.439. L2/48 alone moves from rho 0.669 to 2.971
across 16 draws — a 4.4x swing in the reference's own deviation at a fixed task with a stable label.

**What the OTHER label means on those rows.** On all three mixed OTHER rows the top-1 kernel is stable across
all 16 draws and it is not a conv engine: L2/48's top slot is at::native::elementwise_kernel (its pointwise chain
dominates the call), L2/93 and L2/100 are cudnn::engines_precompiled::nhwcToNchwKernel layout conversions. So the
label is stable while the deviation is not, which means the variation sits in a conv engine the profiler's top
slot does not show. Hypothesis, not a measurement: where a layout or pointwise kernel dominates the call, the conv
engine underneath is selected per draw and the row's recorded deviation is a sample from a mixture. The test is to
profile the conv call in isolation (s63's design) on those three rows.

**The shipped gate stays clean.** frac(1e-2) is exactly 0.0 on all 368 cells => BRANCH_BENCH_GATE_CLEAN, and
s109b's declared 1e-2 gap on L2/77 is closed: that row is a strict-gate boundary row only.

Non-claims: one arch (GB10), rev 423217d, procedure B; per-row rates carry +-1/16 resolution and the count
interval is a sum of Wilson intervals, not a joint bootstrap over draws; 16 draws samples the task's own seed
space, not all of it; engine labels remain dominance observations; the layout-dominance mechanism is a hypothesis
and the conv-only profile has not been run.

## s112/s112b/s112c — the conv-only profile: the engine is present, per-draw stable, and invisible to a dominance label

The hypothesis s110 left open ("the conv engine may be chosen per draw and is invisible in the top slot") is now
measured, and only its second half survives. Prereg lab/s112_prereg.md frozen pre-run (commit 62709cf); the three
mixed rows of s110 — L2/48 conv, L2/93 and L2/100 conv_transpose — 16 draws each, procedure B, one forward per
draw, conv-engine-restricted profiling plus the evaluator-exact deviation joined to the same cell.

**The engine is present on every draw and does not vary.** L2/48 dispatches
`sm80_xmma_fprop_implicit_gemm_indexed_wo_smem_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize128x32x16_stage1_..._aligna4_alignc8`
on 16/16 draws (one distinct name); L2/93 and L2/100 dispatch
`sm80_xmma_dgrad_implicit_gemm_indexed_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize128x128x16_stage4_..._strided`
on 16/16, with the four `strided_dgrad_indexed::kernel_helper_stage_{0..3}` entries belonging to the same
pipeline. Engine choice therefore does NOT explain the draw swing: L2/48 moves rho 0.669 -> 2.971 (4.4x) with
one engine on every draw, which is an arithmetic-draw property, consistent with s79a's DRAW_STABLE at fixed
tuple and with s110's label-conditional band.

**Why the label failed.** The conv engine holds 9.7-23.4% of device time (L2/48 14.6-17.2%, L2/93 ~12%,
L2/100 ~23.4%); the rest is pointwise (mul/add/tanh/sigmoid/clamp/gelu) and the NCHW<->NHWC transforms. A
top-1 dominance label cannot see a 10-23% component, so the row reads OTHER — the label is an observation of
what dominates the call, with a measured blind spot, not a dispatch fact. The row schema's `top1_kernel`
requirement is what makes this visible.

**Two instrument defects, both of the pattern-label class, both recorded not repaired.**
(1) Prereg coding slip (fourth of this class): the coded CONV regex included the bare token `cudnn`, which pulls
`cudnn::engines_precompiled::nhwcToNchwKernel` into the "conv engine" set that the prereg text excluded by
construction. The coded rule consequently printed BRANCH_ENGINE_PER_DRAW (two distinct top names on L2/48, the
fprop kernel and the layout transform alternating); s112c recomputes the same committed rows with layout and
pointwise kernels excluded and gives n_distinct = 1 on all three rows, i.e. the intent-consistent branch is
BRANCH_ENGINE_STABLE. Both are reported; the coded one is not threshold-repaired.
(2) s63's FP64 classifier pattern matches `dgrad`, so the two conv_transpose rows read FP64 in the whole-model
label while dispatching a TF32 dgrad kernel. This is the same defect s105c repaired by name for the map table;
it re-enters here through the classifier rather than through the table.

Artifacts: results/s112_conv_profile.jsonl (48/48 ok), s112_summary.json, s112b_event_names.json (full event
lists for one draw per row), s112c_relabel.json; scripts lab/s112_conv_profile.py, s112b_event_names.py;
instrument K1 3/3 bit-identical, K2 0.0, wall 180 s.

Non-claims: three rows, one arch, one rev, procedure B; no timing claim (a resident process held the GPU at
96% throughout); the engine names are per-draw observations of one dispatch pipeline, not a cudnn-version
statement; the helper-stage grouping is read from names, not from counters.


## s114/s114b — the label column relabelled by measurement: every exceeding blind row carries a TF32 tensorop engine

Prereg lab/s114_prereg.md (89949d2) frozen before the run; population = the 15 s113 blind rows whose op_class is conv,
conv_transpose, gemm or reduction (the 18 elementwise/other blind rows are OTHER by construction and were not measured).
Procedure B, seed 0, chunked fp64 anchor. Two runner defects were corrected post-hoc and declared (addendum
lab/s114_prereg_addendum.md, 0b43e27): the first execution ran the anchor in float32 (so K2 passed vacuously and rho read
0.0 on the six tf32-free rows) and used loose exclusion substrings that ate the engines they were meant to keep ("nhwc"
matched the engine's own `nhwckrsc_nhwc` tile descriptor, "index" matched `implicit_gemm_indexed`). The defective run is
kept as results/s114_engine_relabel_v0.jsonl; the corrected run is s114_engine_relabel.jsonl (15/15 ok, 22.6 s, K1 3/3
bit-identical, K2 0.0) and its recomputed rho ties out to the recorded map rows at rel 0.0 on all 12 rows that have a
recorded value — the relabel reproduces the map exactly rather than re-measuring it.

Frozen rule printed BRANCH_RELABEL_COMPLETE: 13 of 15 rows carry a non-pointwise, non-layout compute kernel at >= 1% of
device time, and that kernel is the top-1 on only 2 of 15, so the engine-restricted profile is adding information the
dominance label could not have. s114b (declared post-hoc, computed from the committed event lists, no GPU) applies the
engine-family restriction: an implicit-gemm/conv/tensorop kernel is present on 13/15 rows. **All six blind rows that
exceed at 1e-4 carry a TF32 tensorop engine** — L2/48 fprop tf32 128x32x16 at 10.0% device time (rho 1.100), L2/79 fprop
tf32 8.0% (20.653), L2/74 dgrad tf32 128x128x16 at 13.5% (2.651), L2/20 dgrad tf32 8.4% (4.879), L2/93 dgrad tf32 11.8%
(1.542), L2/26 dgrad tf32 13.1% (1.662). The engine share on those rows is 8.0-13.5%, which is exactly the band in which
s112 showed a top-1 label cannot see the engine. The map's OTHER bucket therefore contributes no separate mechanism to
the exceedance count: under the engine-restricted relabel those six rows are TF32 rows whose label was a dominance
artifact. The remaining blind rows are 2/92 (FP32_SIMT `implicit_convolve_sgemm` at 10.7%, rho 0.0010), 1/91 and 1/93
(scan kernels, no tensor engine, rho 0.052/0.040) and 1/12, 1/88 (pointwise-only tasks with no engine at all).

The counterexample is 2/23: the same fprop tf32 engine at 12.3% share, rho 0.0003. So engine presence is necessary, not
sufficient — a TF32 engine under a following reduction whose conditioning keeps the relative deviation small produces no
exceedance, which is the s108 conditioning reading rather than a class law. Recorded as a hypothesis, not a branch.

Consequence for the published numbers: the exceedance count (82, Wilson 79.34-84.58) is unaffected — it was measured from
the deviation, not from the label — but the column that carries it now ships measured engine names and shares on 13 of the
33 blind rows instead of a dominance guess, and the 6 exceeding rows among them are labelled TF32-tensorop with the share
in the row.

Artifacts: results/s114_engine_relabel.jsonl, s114_summary.json, s114_engine_relabel_v0.jsonl, s114_summary_v0.json,
s114b_engine_relabel.json; scripts lab/s114_engine_relabel.py. Non-claims: one draw per row (a label measurement, not a
draw band), procedure B only, GB10 only, no timing claim; the exclusion families are hand-written name patterns and are
themselves an instrument choice — the full event lists ship in the artifact so a reader can relabel with their own lists.


## s115 — ownership of conv gate failures by arm precision (CPU only, prereg committed 2ba641b before the run)

Question: the benchmark's gate compares candidate against reference; my count compares reference against truth. Whose
error do the failing conv arm-checks carry? Frozen statistic on committed r1_conv_gated rows: q = err_vs_fp32ref /
max_abs_err (candidate-vs-truth over candidate-vs-reference); q<0.5 REFERENCE_OWNED, q>2 CANDIDATE_OWNED.

Result: K1 and K2 tie-outs green (hand 20/560 pass, tf32 0/280, ieee 20/280; 672 arm-checks, 540 failing). Frozen rule
printed **BRANCH_OWNERSHIP_MIXED**: ieee failing arms have median q = 0.0244 (175 of 260 REFERENCE_OWNED, 85 SHARED, none
candidate-owned) while tf32 failing arms have median q = 0.917 (280/280 SHARED). So 175 of 540 failing conv arm-checks —
across 35 of 56 rows — are failures in which the candidate is at least 2x closer to truth than to the reference: those
failures belong to the reference's default TF32 realization, and a true-fp32 hand kernel is failed for the reference's
error. The tf32 arms' failures are their own (q ~ 0.92 means candidate-vs-truth and candidate-vs-reference are the same
size, i.e. the reference is close to truth relative to the candidate's own tf32 error).

Reading: the map's 82-task count is an *accuracy* statement about the reference; the gate is an *agreement* statement
about candidate-versus-reference, and the two are not interchangeable. The arm-precision keying is the measured
discriminator: at matched declared precision the candidate's own error dominates, at mismatched precision the
reference's does. Artifacts results/s115_ownership.json; script lab/s115_ownership.py. Non-claims: one draw per row,
conv rows only (m3m2/w4/a2), declared precision not named engine, q is a ratio of maxima rather than a per-element
decomposition, and the frozen rule fired MIXED rather than ARM_KEYED because the tf32 median (0.917) sits just below 1.0.

## s116 — bellatrix same-arch control on the 10 published task ids (prereg frozen pre-run)

Question: do the 10 task ids published in post 11 reproduce their procedure-B deviation on a second GB10 host? Ten rows,
seed 0, chunked fp64 anchors, procedure B, same torch 2.14.1+cu130 stack.

Result: **10/10 rows reproduce.** Eight are bit-identical to the recorded spark values (L1/1 0.5633361309601264, L1/40
0.01243906899209288, L2/14 1647.7939423259418, L2/18 122.31567471646204, L2/48 1.1002360489260508, L2/77
1.147008928260685, L2/93 1.541681398755662, L2/100 0.9444898440971159 — identical to the last digit). The two that move
are the convT rows L1/72 (0.0011213 vs 0.0010985) and L1/77 (0.0019918 vs 0.0018800), both within the 0.02 absolute band
and both on the cuDNN dgrad path that s109c showed is not bit-repeatable in-process. So the map's numbers are
host-portable on this arch, and the dgrad non-determinism is a row property rather than a host artifact.

Instrument honesty: the frozen rule printed **INVALID** because its K1 clause required 3/3 bit-identical repeats and the
third row was one of those dgrad rows ([True, True, False]; K2 anchor rel 0.0). That is the sixth prereg coding slip of
this lane and it is the same mistake s107 made: re-imposing an all-or-nothing repeat bar on a row class whose
non-determinism is already measured (s109c, delta <= 0.18% of budget). Intent-consistent reading, declared not repaired:
K1's 2/3 is the known dgrad row class, not an instrument failure, so the substantive branch is
BRANCH_SAME_ARCH_REPRODUCED at 10/10. Artifacts results/s116_bellatrix.jsonl, s116_summary.json; script
lab/s116_bellatrix_control.py; host bellatrix (GB10, sm_120). Non-claims: one draw per task, procedure B only, no timing
claim (host ran a resident service at ~96% GPU util), same arch means same GPU model and same torch/CUDA stack, not
identical driver state.

## s117/s117b/s117c — whose engine owns the reference-owned failures (M2), and a retracted join

Question: s115's ownership split was keyed on *declared arm precision* and listed "declared precision not named engine"
as a non-claim. Which engine does the default reference actually dispatch on those 56 shapes, and does the reference-owned
fraction follow that engine class?

Result, in three steps. **s117** (prereg frozen pre-run) joined dispatch cells borrowed from s101b's 211x211 probe and
reported reference-owned fractions 0.464 on the "FP32_SIMT" cells against 0.269 on "TF32_TENSOROP" — the opposite sign to
its own prediction. **s117b** then profiled the s115 extents themselves (H=W=4, one draw per cell) and found the borrow
wrong in three of four cells: C_in 16 dispatches `cutlass_tensorop_s1688fprop_optimized_tf32_64x64_16x10_nhwc_align4`
(TF32 tensorop, not the probe's FP32_SIMT), and C_in 32 and 256 dispatch
`cudnn::winograd_nonfused::winogradForwardData4x4` (winograd, not TF32 tensorop); only C_in 64 matched. So the s117 branch
is superseded: engine class is a dispatch decision over (C, output extent) — the s51 correction — re-entering through a
cross-artifact join instead of through a classifier. **s117c** re-keyed by the measured classes: of 115 failing ieee
arm-checks on TF32-tensorop cells, 85 are reference-owned (0.739); of 75 on winograd cells, 40 are (0.533); difference
0.206, z = 2.91, frozen rule BRANCH_OWNERSHIP_ENGINE_KEYED at its 0.20 bar. The tf32 arms remain 0 reference-owned in both
classes.

Reading: reference-owned failure is not a TF32 artifact — it is present in both measured engine classes, and it is *higher*
where the reference runs a TF32 tensorop than where it runs winograd. The mechanism that fits is the one s108 found: a
winograd reference deviates so far from the fp32 anchor that a failing ieee arm is also far from it, which reads as SHARED,
while a TF32 tensorop reference sits close enough that the arm's agreement with the fp32 anchor dominates the ratio. So the
published 82-task count is an accuracy statement whose carrier is the reference's realization in *both* engine classes, and
s115's 175 reference-owned arm-checks are distributed across both, not concentrated in the tensorop one.

Artifacts results/s117_engine_join.json (superseded), s117b_engine_probe.json (spark, one draw per cell),
s117c_rekey.json; scripts lab/s117_engine_join.py, lab/s117b_engine_probe.py, lab/s117c_rekey.py. Non-claims: four of eleven
C cells measured and one extent each, so rows at other extents are assigned by a prediction not a profile; one draw per row;
conv 3x3 s1 fp32 only; engine class observed on the reference path only; the coded KEYED branch sits 0.006 above its bar.
**Superseded by s119** (below): keying one extent per C_in mislabels 13 of the 38 cells the rows actually use, and the
fully measured re-key gives 0.971 against 0.059 at z 32.1.

## s118 — is the shipped count interval calibrated against measured draw variation (M3)

Question: post 11 ships 82/191 with [79.339, 84.584]. Is that band consistent with the draw-level variation s110 actually
measured, or is it narrower than the data support?

Result: the shipped band is not a Wilson interval on 191 rows; it is 69 fixed exceedances plus the sum of per-row Wilson
bounds over the 23 measured rows (s110_analysis.py:29-31,71-72), and it recomputes exactly from the committed summary
(relative 0.0 on both bounds) once the per-row clamps are ported correctly. On the 368 measured cells the per-draw count of
exceeding rows ranges 12-14 (mean 13.3), variance 0.3625 against a binomial 0.7305 at the same per-row rates, giving a
design effect of 0.496: the measured draws are *under*dispersed relative to independent Bernoulli rows, because one seed
drives every row in a draw. So the shipped interval is conservative for the measured sub-population and needs no widening;
the branch is BRANCH_INTERVAL_CALIBRATED. Two declared slips are recorded: the prereg assumed a single Wilson on n=191 (the
shipped construction is a per-row sum), and the first port of the Wilson function passed (n,k) where s110_analysis takes
(k,n), which produced a 1.7% discrepancy until fixed.

Artifacts results/s118_interval_calibration.json; script lab/s118_interval_calibration.py; prereg lab/s118_prereg.md.
Non-claims: design effect measured on 23 selected rows only, so it is a lower bound on the population design effect if
selection favoured stable rows; procedure B only.

## s119 — the reference's conv pipeline measured on all 38 s115 tuples, and the ownership column re-keyed (2026-11-17)

Question: s117c's keying was one extent per C_in (H=W=4) and declared as its non-claim. Is the reference's engine class
extent-stable at fixed C_in, and does the ownership split survive when every row carries its own measured class?

Result: the class is NOT extent-stable. Profiling all 38 distinct (H, W, C, CO) tuples of the 56 s115 rows on GB10
(torch 2.14.1+cu130, cudnn tf32 on, matmul tf32 off, one seed-0 draw, profiler only) gives 23 TF32-tensorop cells, 13
winograd-pipeline cells, one cudnn direct kernel (C=5, H=3) and one fp32 SIMT (C=9, H=4). The split is at a boundary the
prereg coded KEYED: C>=32 runs a winograd pipeline at small H and TF32 tensorop at large H, and C=64 is non-monotone
(TF32 at H=4, winograd at 7-14, TF32 at 20+), so the dispatch is a heuristic table over the pair, not a threshold in H.
Re-keying the 540 failing arm-checks by each row's own tuple class ties out to s115 exactly and gives 170/175
reference-owned on TF32-tensorop cells (0.971) against 5/85 on winograd cells (0.059), difference 0.913, z 32.1:
BRANCH_OWNERSHIP_CLASS_KEYED_FULL, well past the predeclared 0.15 bar. The mechanism is the s108 one and it now has a
denominator: q is candidate error over reference error, a TF32 reference carries ~2.2e-4 relative error (A2) and pushes
every ieee candidate's failure into the reference-owned band, while an fp32 winograd reference leaves the two errors
comparable. The usable consequence is that ownership is a lookup on (C, H) at 91pp separation, and s115's aggregate 0.324
is superseded because it averaged 23 TF32 cells against 13 winograd cells.

Instrument finding, recorded because it changes the column's meaning: 14 of 38 cells have top-1 dominance != pipeline,
since a winograd pipeline's multiply stage is itself a cutlass SIMT sgemm at 0.42-0.52 of device time. At both tie-out
cells the dominance label flipped between two runs of the same cell ((4,4,32,32): WINOGRAD, then FP32_SIMT), while the
pipeline rule — winogradForwardData4x4 AND winogradForwardOutput4x4 both present — matched s117b's independent run 2/2
under refinement. Dominance-keyed classes are therefore withdrawn as the instrument of record; s117/s117b/s117c labels are
relabelled from stored raw events under the pipeline rule, so any label can be audited without a GPU rerun.

Negative cross-check: A5's 21 delivered-arm flips do not follow the pipeline class — 14/35 on TF32 rows (40%) against 7/19
on winograd rows (37%) — so the class key explains ownership and not gate stability, and A5's reference-realization
instability stands as its own effect.

Artifacts results/s119_engine_extent.json (38 profiles, full event lists), s119b_rekey_full.json, s119c_tieout.json;
scripts lab/s119_engine_extent.py, lab/s119b_rekey_full.py, lab/s119c_tieout.py; prereg lab/s119_prereg.md, committed as
b9a32c8 before the first row. Non-claims: one draw per tuple with no draw band; reference path only, candidate-arm engines
unmeasured; no timing claimed; conv 3x3 s1 p1 fp32 only; covers the 56 s115 rows, not the benchmark; the pipeline label
names the reference's dispatch choice, not which path is faster.

## s120/s121 — the boundary rows: a composed fraction ranks, and its magnitude miss is accumulation order

The 23 rows with rho_ew in [0.5,2] were the last place in this map where a point fraction was indefensible
(s109b established those rows carry a rate). s120 (prereg frozen pre-run) predicted their frac_1e-4 from TF32
input rounding on CPU with no fitted parameter: 23/23 rows, rank agreement 0.952, 8/8 zero-frac rows correct,
3 of 11 positive-frac ratios outside [0.5,2] against a 4-of-11 kill => TAIL_COMPOSES. The misses are named:
L2/95 21.0x over, L2/25 1250x under, L2/77 0.25x at n=2048.

s121 decomposed the miss by operand (weights only, inputs only, both; K1 tie-out 0.0 on 6/6) and returned
COMPONENT_UNEXPLAINED: no single operand explains any failing row. The table is the finding. On the control
L2/81, rounding weights alone crosses the gate 6 times and rounding inputs alone once, while rounding both
crosses 1,430 times and the GPU measured 1,341 — the fraction at a boundary is a tail statistic, so it is
carried by the error distribution's mass just above the gate, not by the marginals. s121b (post-hoc,
labelled) then separated rounding from accumulation order in fp64: rounding alone gives 7 crossings on
L2/81 where rounding plus CPU accumulation order gives 1,430. On L2/95 rounding alone predicts 343,678
crossings against 19,384 measured, so the GPU's effective operand perturbation is ~18x smaller than a
10-bit round of both operands; on L2/25 and L2/77 the GPU exceeds what rounding can produce at all.

What this changes for the column: frac_1e-4 is rank-composing with a stated per-row magnitude error (worst
21x) inside the TF32-tensorop domain, and the magnitude error belongs to the engine's accumulation-order
tail. Rows whose composed fraction lands inside 2x ship computed; the three named rows and every
out-of-domain row ship measured-only. The out-of-domain mechanism is confirmed at operand level: L2/26's
3861x over-prediction is entirely the activation term (V_x 0.218 vs V_w 2.2e-8), which is what a winograd
pipeline multiplying in fp32 SIMT would not apply.

Artifacts results/s120_tail_falsifier.jsonl, s120_tail_falsifier_summary.json, s121_component.jsonl,
s121_component_summary.json, s121b_accum_split.json; scripts lab/s120_tail_falsifier.py, s121_component.py,
s121b_accum_split.py; preregs lab/s120_prereg.md (e57d2f0), lab/s121_prereg.md (f08976c), both frozen before
their runs. Non-claims: one draw per row; CPU prediction vs GPU measurement; the engine that emits the GPU
tail is not identified here. Full entry ATLAS_A13.md.

## s122 — the boundary rows' magnitude misses were a seed-protocol artifact; one miss survives and its scale is measured

s122 measured the reference's own error against a chunked fp64 anchor on four boundary rows under two flag
protocols, profiled the engine across three draws, reran the map producer's draw protocol verbatim, and
evaluated s120's TF32-input model on that same draw. Artifacts: results/s122_fp64_anchor.json[l] (v0,
harness-default flags), s122b_fp64_anchor.json[l] (map protocol, cudnn+matmul tf32 on), s122c_engine_draw.json[l]
(3 draws), s122d_protocol.json[l], s122e_model_same_draw.json, s122_analysis.json; preregs s122_prereg.md and
s122b_prereg.md frozen pre-run.

The decisive result is a protocol defect, not a modelling one: s110_band.py draws under one manual_seed(d)
(inputs, then weight init), while s120/s121/s122 reseed before get_inputs, so the same "draw 0" is a different
(weights, inputs) pair. s122d reproduces all four recorded draw-0 fracs exactly (L2/95 2.3113e-3, L2/25 4.5241e-4,
L2/77 3.125e-2, L2/81 1.6009e-4, ratio 1.0 on 4/4). On that shared draw s120's model gives 4.2165e-4 on L2/25
(0.93x) and 3.125e-2 on L2/77 (1.00x) => the two published under-misses are WITHDRAWN as artifacts of scoring a
model against another draw. s121's COMPONENT_UNEXPLAINED verdict is cross-protocol for the same reason; its
superlinear joint-term observation stands as a property of its own draw.

The surviving miss is L2/95 at 20.07x over. It is reference-owned under the map protocol (s122b frac 2.2131e-3 vs
recorded 2.3113e-3, ratio 0.958) on one engine across 3/3 draws (cutlass_80_tensorop_s1688gemm 128x128x16x5,
frac swing 1.15x), with measured effective mantissa 2^-14.01 — about 8x finer than the model's 2^-11 TF32 operand
round. Since frac is a tail statistic, that scale error produces the 20x frac error. The conv rows' frac is
draw-dependent on a single engine (L2/25 846x across draws), so no engine explanation of the misses is needed.

Consequence for the column: model and measurement must share a draw. Computed values ship for the gemm rows
(0.96-1.07x of recorded); conv rows stay measured-only until the depth-indexed eps version runs on the s110
protocol; L2/95's correction is a scale term, not a mechanism change. GB10/sm_120, torch 2.14.1+cu130.


## s123 — shared-draw rescore (the prerequisite s122 named): the model composes at 10 of 11 rows, and its one miss is tail hypersensitivity, not a missing term

Prereg frozen pre-run (3f8af73). 23/23 rows built with `kb_draw.build(protocol="s110")` so prediction and recorded frac
share one (weights, inputs) pair; CPU model, GB10-measured fracs. Frozen s120 clauses: rank 0.9943, 10 of 11 positive
rows inside [0.5,2] (0.932-1.000), 8/8 zero-frac rows predicted at exactly 0.0, one miss L2/95 at 20.0729x =>
TAIL_COMPOSES_SHARED_DRAW. s120's cross-protocol 0.952 / 3-of-11 is superseded; the conv rows it left measured-only
now carry computed values (L2/25 0.932, L2/77 1.000, L2/10 1.000, L2/15 0.983, L2/35 0.957). Q2 on the shared draw:
K1 tie-out 0.0 on 6/6; frozen coding returns COMPONENT_LOCALISED via L2/77 (V_w 1.000) while L2/95 (V_w 17.0, V_x
0.0067, V_b 20.07) and L2/25 (V_w 0.0139, V_x 0.0104, V_b 0.932) remain unexplained as single operands, with L2/25's
joint term superlinear again. Q3 diagnostic: at 12 and 14 mantissa bits the model crosses the gate ZERO times on all 11
scored rows (max_ratio 0.312-0.849), so the recorded fracs ARE the 10-bit effect rather than a coarse approximation of
it, and L2/95's 2.3113e-3 sits between b=10 (4.6395e-2) and b=12 (0) — frac is a tail count, so two extra bits collapse
it by 20x. The depth-indexed eps branch as a global rescale is therefore unnecessary; the column ships same-draw with
the eps-sensitivity band stated and L2/95 named. The reflection's reconsider-if (">1/3 rows outside the clauses") did
not fire at 1/11. GB10/sm_120, torch 2.14.1+cu130.


## s124 — the computed column predicts the draw BAND, not just draw 0: 159/176 cells in band, exact gate-crossing classification on 304 cells

Prereg frozen pre-run (a8067b8). 19 in-domain boundary rows x 16 draws = 304/304 cells built with
`kb_draw.build(protocol="s110", seed=d)` on CPU, joined to the s110 band artifact so prediction and measurement share
each draw. Frozen clauses all pass: cell band 159/176 = 0.9034 (bar 0.60; 0.99375 excluding L2/95, whose 16 cells are
the only systematic misses at 18.1-23.4x, plus L2/98 draw 10 at 5.0x on a one-element difference at n=1024); cell rank
0.9806 (bar 0.80); rate prediction exact (MAE 0.0 over 19 rows, no sign disagreements, fractional rates 1/16 and 15/16
reproduced). Cell-level confusion for gate crossing: tp 176 / fp 0 / fn 0 / tn 128 — the model never misclassifies an
exceedance on these cells. The draw-0 comparator is 10/11 = 0.909, so the column does not decay off draw 0. Within-row
tracking is 0.85-1.00 on the 9 rows with >=6 nonzero draws, and the measured band's own width is reproduced rather than
averaged (frac CV up to 1.04; L2/98 3.87). L2/95 is the one row whose magnitude is ~20x over on every draw while its
exceedance call stays right: a stable row-level scale term (frac CV 0.065, the tightest in the set), not a draw artifact.
=> COLUMN_BAND_VALIDATED; the row schema now carries a rate, measured + computed cross-check, for the 19 in-domain
boundary rows. The count interval is untouched (82.3125, [79.339, 84.584], DE 0.496). GB10/sm_120, torch 2.14.1+cu130.


## s129 — reference cards: the declaration is absent in the harness and the flag axis is class-selective

Prereg frozen pre-run (b6973e4), addendum 1 (0a145a4) before v1. `lab/s129_reference_cards.py` emits 191
cards from committed rows only: `results/s129_reference_cards.jsonl` (sha256 bfe4417a…), `s129_summary.json`,
`s129_harness_flag_scan.json`. Coverage 191/191 with no missing keys and no unlabeled nulls; kinds 20 label /
5 rate / 166 diagnostic. The harness at rev 423217d contains **zero** tf32 declarations (grep hits 0), so a
count is a property of a process state the benchmark does not specify: measured defaults are cudnn tf32 True,
matmul tf32 False, precision highest, while the shipped count was produced under matmul tf32 **ON**
(`producer_chosen_not_declared`). On the 85 rows measured under both procedures the strict-gate exceedance
count moves 27 -> 54; all 27 additions are gemm (1 -> 28), with conv 8/8 and convT 31/31 bit-identical and
gemm rho ratios 7.17x-413.8x. Of the shipped 83 failing tasks, 27 fail only because that flag was on, all
gemm. Draw axis: 12/25 banded rows are draw-dominated in magnitude (0.48, under the frozen 0.50 bar =>
FLAG_DOMINATED, reconsider-if does not fire), concentrated in conv/convT (10/12); the declared gate-flip
diagnostic finds 5/25 rows whose verdict itself moves across draws (2/48, 2/77, 2/100, 2/98, 2/93). Counts
reproduce s111 (83 at 1e-4, 2 at 1e-2). Declared: v0 double-joined 2/77 (dedupe in v1, no CV moved); two
8-draw rows are `unmeasured_rate` under schema rule 1; the schema status line was corrected 11/180 -> 25/166.
GB10/sm_120, torch 2.14.1+cu130, CPU-only.
