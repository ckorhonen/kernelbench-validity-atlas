# 4 — Limitations, and what a reader should not infer

Nine limitations, each with the inference it blocks.

**One architecture.** Every number is GB10/sm_120, one fp64 build, torch 2.14.1+cu130, unlocked clocks
(clock lock denied by permission). The device reports compute capability 12.1 while the build's SASS targets
`sm_120` (`torch.cuda.get_arch_list()` contains sm_80 through sm_120 and not sm_121), so "sm_120" here names
the compiled target, not the numeric capability. The engine map is a statement about one vendor library's dispatch table
on one device. The *shape* of the argument — that a reference is a dispatch artifact whose error is
comparable to the gate — should transfer, but the specific classes and their $\rho$ values do not, and this
paper makes no cross-architecture numeric claim. H100 folklore is re-derived here, not cited.

**The reference is poorly predicted from the declared tuple, though it is stable once measured.** The
dispatch decision is not fully predictable from the declared tuple (0.6042 accuracy against a 0.5625
majority, §3.5) — that is a statement about *prediction*, not impossibility, and not about *variation*:
measured directly, the realization is repeat-consistent — the engine
class is identical across warm, cold, benchmark-mode and deterministic contexts on 26/26 rows, identical
across three fresh interpreters and a constrained-memory allocator on 26/26 cells, and bit-identical outputs
26/26 (`results/s66_foreign_warm_summary.json`, `results/s72_fresh_process_summary.json`,
`results/s72b_analysis.json`). So
every admission statement in this paper is relative to a reference realization that was declared and recorded,
not to "the reference" in the abstract. A reader should not infer that the benchmark's verdict is reproducible
across runs unless the reference configuration is pinned too. On 83 of the 191 mapped tasks the reference's own
deviation exceeds the **shipped fp32 gate at 1e-4** (27 of them realization-split, 5 draw-borderline), against
2 of 191 at the **reduced-precision gate at 1e-2** (the tolerance `eval.py` assigns to fp16/bf16), so at the
strict gate a verdict is a statement about agreement rather than accuracy (§4.5k of the supplementary detail file,
`DETAIL_SECTIONS.md`).

**The procedure is undeclared.** The harness at the measured revision contains no tf32 declaration at all (zero
hits for `allow_tf32`, `set_float32_matmul_precision` or `matmul_precision` in any `.py` file), so the reference's
arithmetic is whatever the calling process set. The shipped count was produced under a flag the benchmark does not
name, and on the 85 rows measured under both procedures the strict-gate count moves 27 -> 54, with all 27 additions
gemm and conv bit-inert (§2.4; §4.5k of the detail file). A reader should not treat the count as a property of the benchmark: it is a
property of a declared procedure, which is why every number here carries the procedure it belongs to. Closing the
gap costs 1.95x-5.12x on compute-bound gemm rows and nothing on the memory-bound row or at the reduced-precision
1e-2 gate.

**The engine class is a prior, not a verdict rule — and the label column is an inference, not an observation
of arithmetic.** In the completed restricted-profile census 81 of the 112 TF32-engine tasks exceed 1e-4 and 31
sit within budget at $\text{frac\_over}$ 0.0, with class-alone accuracy 158/191 = 0.8272, while the dominance
labels give 76 of 105, 29 within, and 0.8115 (§3.5 states both). A type-aware audit of those labels changes 74
of 200 rows and removes the FP64 class entirely, giving 116 TF32, 27 fp32-SIMT, 33 no recognised engine and 15 unknown,
82 of 116 TF32 rows over the gate and accuracy 0.8168 (`results/s148_label_audit.json`,
`results/s148b_audited_census.json`). Under every definition a reader who knows only the engine class knows
that a tensor-op engine is installed and not what the gate will say; the magnitude stays a per-task
measurement, and the class should be read as a profiler-name observation that has been type-audited.

**Only a partial variance decomposition.** Two axes are measured separately — reference realization (21/56
delivered-arm changes at fixed inputs under policy R; 52/56 selection-state changes under policy F) and input
draw (26/168 reduction arm-check flips at a fixed reference; 26/228 over the combined 34-shape population). They are decomposed
on three gemm tuples: eight draws × three declared procedures — P_A (precision 'highest', matmul TF32 off),
P_B ('high', matmul TF32 on) and P_M ('medium', bf16) — give eta²_procedure 0.9975-0.9993 against a
1.16-1.49x within-procedure draw spread (§2.6; §5.5 of the detail file), so where a procedure is declared the draw is a perturbation
on it. P_B and P_M reproduced each other to four decimals on 8/8 draws, so the decomposition separates two
arithmetic regimes rather than three. The realization count is measured on three conv tuples as well (2 clusters on 6/6 task-draws, §2.6), but no
per-task conv share has been measured, so there a
reader should not add the two rates or treat either as "the" noise level of the gate.

**Population scope.** The engine map and the admission model are 56 convolution shapes from the benchmark's
contract set; the input-draw rate is 24 reduction shapes; the held-out contract table is 34 shapes. These are
designed lattices, not samples from the benchmark's distribution. Conv conclusions do not automatically
apply to reductions and vice versa; the one place the paper crosses families it says so. The consequence
matrix of §2.3 crosses families deliberately — five conv/convT compositions and two matmul rows — and is
seven rows at one draw each, so it is a measured existence claim, not a rate.

**Determinism is repeat-consistency, not a proof.** "Deterministic" here means two repeats agree in one
process; it is not a claim that a fresh process reproduces every number on every shape. Fresh-process
replication has been measured on the 26-row anchor-swap population (engine class and bit-identity 26/26,
`results/s72_fresh_process_summary.json`), so the scope of the statement is that population, not the full
conv set. The engine observation (§3.1) is a profiler read of one call per shape per flag set, so it
establishes which engine ran, not that the same engine always runs.

**Timing.** Timing protocols here are interleaved A/B with L2 flush and 12 repetitions, and the spread is carried
with every number that depends on it (§3.5's resolution ladder exists because of it) — but not every recorded run
interleaves: `r1_conv_gated.py` times the eager, compiled and hand arms in separate 12-repetition blocks, so
ratios read from those rows carry block-level uncertainty, and the s130 cost column is the run that interleaves
arms within one design. Clocks are unlocked, so absolute times drift, and a ratio read inside one run carries much less of it without
being drift-free. Regret figures
are execution regret under the stated policy with the accounting given (§3.7), not total cost of ownership, and not
a claim about a dispatcher a reader might build differently. The cost-of-accuracy column (§4.5k of the detail file) is a ratio
measured inside the same interleaved design, so it is the most drift-robust quantity in the paper, though not a
drift-free one.

One further caveat belongs here rather than in a footnote: the auditors that certify the numbers in this
paper are *consistency* checks — they regenerate a cited value from the artifact that produced it. They are
not independent re-measurements, and a shared producer defect would be invisible to them. The GPU legs are
shipped with the artifact each produced so a reader can see which measurement a number came from.
**A stability field is a measured rate, not a prediction.** Five of 23 tasks flip across 16 declared draws at 1e-4,
so a single-draw population count (83/191 at the shipped fp32 gate) is draw-conditional on the boundary rows, and
only 25 of the 191 rows carry a measured band while 166 remain single-draw diagnostics. The probability column is
calibrated in sample at Brier .0324 and held out at .0366/.0306, but it beats a constant per-task fail rate by only
.0008/.0007 Brier, and its held-out AUC on the contested tasks is .700/.829 — over the four tasks each split
selects, which differ between splits. A reader should read the column as a per-task rate with an interval, not as a
per-draw predictor (`results/s169_verdict_stability.json`, `results/s169b_flip_probability.json`,
`results/s170_split_sample.json`, `results/s170b_reading.json`).

**The scaling and spatial observations are restricted-domain findings.** At fixed shape, weights, batch and engine,
scaling the operand over 2^0..2^-12 moves sigma/threshold by 2.34-2.39 decades and leaves the per-scale medians of
max/sigma within about 8% (convolution 4.54-4.92) and 12% (matmul 6.68-7.52) over the linear sub-ladder; the
convolution median reaches 9.95 at the saturated top of the full ladder. That supports weak scale dependence over
the stated range, not a uniform constant. The cross-family comparison rests on one convolution and one matmul task
with different output sizes, depths, weights and nonlinearities, so it establishes that the two tasks differ at a
matched coordinate rather than that the difference is a family property — the held-out convolution cell
over-predicts about 2.8x. Nearly constant block-rms CVs are compatible with a stationary error field and do not
establish it. These questions are developed in a follow-up submission; here they are recorded, not claimed
(`results/s168_summary.json`, `results/s168b_reading.json`, `results/s167_summary.json`).
