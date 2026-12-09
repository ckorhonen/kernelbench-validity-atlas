# A Benchmark Reference Has a Measured Error Structure, and Its Gate Verdict Is a Dispatch Statement

Artifact status: every number below is regenerated from the committed artifacts listed in
`paper/FOLLOWUP_PROVENANCE.md`. The audit is a hard gate: an unsupported number is a FAIL, not a rounding
note. Scope: DGX Spark GB10 (sm_120), torch 2.14.1+cu130, cuDNN 92400, driver 580.159.03; one arch, one
environment. Where a number is quoted from the October 2026 benchmark record, it is labelled as that record's
value and not as a measurement made here.

## 1. Question

The companion paper treats the reference as an independent variable: a verdict at a fixed tolerance is
conditional on which reference realization produced it. This paper asks what the reference *is*, in
quantities a reader can carry to another task, and what that implies for the benchmark's gate.

Three properties are measured, and one earlier claim is withdrawn. First, the strict-gate exceedance
population of the October record reproduces here at correct census identity: **55 of 55** tasks exceed at
1e-4, with a gate vector of 55 / 6 / 0 / 0 at 1e-4 / 1e-3 / 1e-2 / 1e-1. Second, the reference's numerical
error is a per-cell two-term profile in the operand scale, `sigma(c) = sqrt(A^2 + (B c)^2)`, and the
intercept is **family-conditional**: identified on one cell, refuted as a floor on another, and effectively
zero on two. Third, and the paper's central result, a cell's gate verdict tracks the **realized dispatch** of
the reference call rather than the task family: at matched accumulation depth, conv exceeds 8/8 and gemm 0/8,
and the two conv geometries that exceed take the same cutlass TF32 fprop engine while a conv geometry that
passes takes a magma FP32 SIMT engine.

Withdrawn: the earlier claim that realization is *environment-local* — that the October dispatch difference is
a property of the environment tuple. Under level-aware census identity the October exceedances reproduce at a
median ratio of 1.001, so the December count was an identity artifact, not a measurement change.

## 2. Protocol

**Environment.** `torch 2.14.1+cu130 / CUDA 13.0 / cuDNN 92400 / driver 580.159.03 / NVIDIA GB10 / sm 12.1`.
One arch, one venv, one driver; no cross-environment contrast survives as a claim.

**Populations.** (a) The corrected census: the 55 October strict-gate exceedance rows addressed by
`(level, pid, name)` from the identity manifest, so that level-1 and level-2 twins are distinct cells.
(b) Five mechanism cells (conv-25, conv-32, gemm-40, gemm-95, convT-77) measured under a weight-condition
ladder. (c) Two inheritance tasks (conv-55, convT-57) over eight draws with four arms. (d) The matched-depth
mechanism leg: four fresh tuples (conv K=576, conv K=288, gemm K=576, gemm K=8192), eight draws each, one
declared flag configuration. (e) The second-shape replication with fresh tuples per family. (f) The
discriminating third conv geometry at K=432.

**Estimators.** `sigma` is the RMS deviation of the reference from a chunked fp64 anchor at the same inputs,
in output units; `rms_C` is the RMS of the reference output; `rho` is the benchmark-style normalized
deviation; `frac_over` is the fraction of elements exceeding the declared tolerance. The two-term fit is a
least-squares fit of `sigma(c)` over the operand ladder and is reported with its R^2 and its `c*`. Rates are
binomial proportions with Wilson 95% intervals. Every count is regenerated from committed row-streams.

**Dispatch identification.** Engine identity is read from a **single forward call** with raw CUDA profiler
events, per-kernel launch count and device-time share, and an argmax under a pre-declared decision rule
(argmax share >= 0.30 and margin >= 1.25, else UNDECIDED). This replaces an earlier instrument that sorted a
*kernel set* by summed device time, whose order flipped between draws and which therefore could not name a
top kernel. Undecided cells are reported as undecided, not assigned to a runner-up.

**Frozen clauses and their misses.** Preregistrations were committed before each run. Where a frozen clause
was coded on the wrong normalization or the wrong direction, the miss is reported and the post-hoc reading is
labelled: the weight-condition ladder's clauses were coded on absolute `sigma` (W1 1/5, W2 0/5, W3_MIXED);
the log-space refit's P3 is degenerate on exact fits; s100's direction clause was written "increasing in
depth" against a measured strictly decreasing sequence. None of these was threshold-repaired.

## 3. Results

### 3.1 The census reproduces at correct identity

The October record marks 55 census rows as strict-gate exceedances. Re-measured at `(level, pid, name)`
identity with chunked fp64 anchors, **55 of 55** reproduce at 1e-4: the per-row ratio of today's `rho` to the
recorded value has median 1.001 and range 0.648-1.293. The gate vector at correct identity is
**55 / 6 / 0 / 0** at 1e-4 / 1e-3 / 1e-2 / 1e-1. At the benchmark's shipped 1e-2 gate the reference is clean
on every census row, which is consistent with the companion paper's 0/200 at that gate.

The December count of 27/53 was an identity artifact. Twenty-eight level-2 rows had been joined against
level-1 twins, so 25 level-1 rows and 2 repaired level-2 rows were counted where 55 distinct tasks were
present. The refereeability count at 1e-4 is therefore **55/200**, Wilson [0.218, 0.341], replacing 27/51. The
census rate over the selected population is 55/55, Wilson [0.935, 1.000]; the two intervals are different
quantities and are not interchangeable.

The statistic-operand question is measured rather than assumed: recomputing all 55 labels under both the
per-element and the aggregate denominator at four gates gives identical labels on 55/55 (tie-out to the
identity census at 2.4e-13), with the worst-element orientation ratio |R|/|X| in 0.985-1.316. Where the two
statistics do diverge in magnitude the divergence is named and extreme (L2/14: rho_pe 9.7905 against
rho_proxy 0.01603), but it does not change a gate label on this population.

Evidence: `results/s193_level_census.jsonl`, `results/s193_identity_manifest.json`,
`results/s199_orientation_census.jsonl`, `results/s199b_tieout.json`.

### 3.2 The error profile is family-conditional

Five mechanism cells were measured over the operand ladder. A log-space refit of `sigma(c)` puts the fitted
intercept 167x to 156,113x below the variance-space value recorded earlier (median 1138x), and predicts the
bottom rung within 1.0-1.1x on 14 of 15 cell-arms (the fifteenth at 1.0992): the earlier intercept was a
fitting artifact, not a physical floor.

The per-cell outcome differs and that is the result. On conv-25 a deep ladder to `2^-12` is proportional with
slope 0.977 and a spread of 1.16, with `sigma` 2.01e-8 at `2^-12` — 5.02x below the refitted intercept, whose
interval excludes zero — so a positive floor is **refuted** there and the top plateau is tanh saturation. On
gemm-95 a seven-rung deep fit identifies a floor at **2.166e-8** with the interval excluding zero. gemm-40 and
convT-77 are exactly proportional (intercept ~0). conv-32 has no deep test.

Through the arithmetic path the reference's error is proportional to the magnitude of its own output; where
a nonlinearity saturates, the magnitude stops tracking the weights and the proportional term is replaced by
an absolute plateau. The two-term profile ships as a per-cell fitted object with a measured domain, not as a
universal law with a universal floor.

Evidence: `results/s194_log_refit.json`, `results/s194b_deep_floor.json`, `results/s186_weight_condition.jsonl`.

### 3.3 Inheritance

A candidate that shares the reference's arithmetic inherits its verdict. On conv-55 one draw puts the
reference over the strict gate on 19.78% of 533.7M elements against the fp64 anchor; a near-exact arm
(alpha 8.62e-5) fails 19.78% of elements with a tail overlap of 0.99996, while torch.compile passes. The
inheritance replicates on 8 of 8 draws on both conv-55 and convT-57, and convT-57's cudnn-disabled fallback —
a second, independent near-exact realization — inherits the same 17.93% failing set at an overlap of 0.99962.
The failing set is the reference's over-budget set, not the candidate's own error.

Evidence: `results/s174_pair_coordinate.jsonl`, `results/s179_draw_inheritance.jsonl`.

### 3.4 The gate verdict is a dispatch statement

At matched accumulation depth (K=576), fresh conv exceeds 8/8 draws at rho median 4.044 and fresh gemm exceeds
0/8 at 0.737; at K=8192 gemm exceeds 0/8 at 0.383; conv at K=288 exceeds 8/8 at 3.601. Accumulation length is
therefore dropped by count, the same way the nhwc-layout stage was dropped (0 rows in every conv/gemm cell
carry a layout transform in stored top kernels).

The replication at fresh shapes reproduced the family gap (conv 8/8 at rho 3.472, gemm 0/8 at 0.729) but not
conv depth-inertness: a K=288 conv geometry exceeded 0/8 at rho 0.025, a different engine class from the
K=288 geometry that exceeded 8/8. That falsified "family is a proxy for path" and replaced it with a stronger
claim, which the repaired instrument then measured:

- The two exceeding conv cells (K=576 from both legs) decide on 3/4 and 4/4 draws respectively and dispatch
  the **same** cutlass TF32 fprop engine (`s1688fprop_optimized_tf32_64x64_32x5 nhwc_align4`).
- The passing conv cell decides 4/4 and dispatches **magma_sgemmEx FP32 SIMT**.
- A discriminating third geometry at K=432, chosen to straddle the two observed paths, decides 4/4, takes
  cutlass TF32 fprop (256x64x16x4) and exceeds 8/8.
- One read-back cell is UNDECIDED under the pre-declared margin rule; it is reported as undecided.

So the exceeding regime is the TF32 fprop path across tiles rather than one tile, and the gate verdict tracks
realized dispatch: same K, same gate, same flags, fail for one engine and pass for another. The dispatch key
is **categorical**, not continuous — the fifth such instance against the spine's continuous form.

Evidence: `results/s210_matched_k_mechanism.jsonl`, `results/s211_second_shape_replication.jsonl`, `results/s212_engine_instrument.jsonl`.

### 3.5 Held-out and within-cell structure

The cell grammar was tested out of sample: on fresh tasks, conv cells fell inside the predicted interval 8/8
and gemm 0/8, and inheritance replicated at overlap 0.99995. The gemm task dispatched FP32 SIMT rather than the
TF32 class the prediction came from, so the cell key is realized precision and not family.

Within a cell, dispatch identity does not separate rows at this population size (frozen WITHIN_SHAPE: one key
of n>=2, shape effect inside it), so the grammar is stated on (family, realized precision) with the dispatch
key as the mechanism, and no finer partition ships.

Evidence: `results/s207_heldout_cell_summary.json`, `results/s208_dispatch_key.json`, `results/s208c_within_cell.json`.

### 3.6 The dispatch key is instance-addressable

The dispatch key can be resolved to a single compute-kernel instance across cells. On the stored single-launch
census records, one instance — `cutlass_tensorop_s1688fprop_optimized_tf32_64x64_32x5_nhwc_align4` — is the
argmax compute kernel on every draw of three conv cells (7 observations: K=288 at C_in 64, K=576 at C_in 64,
and K=576 at C_in 64->32 on a 16x16 tile), with rho medians 3.601 / 4.044 / 3.472 and pairwise ratios
1.037-1.165 inside a pre-declared 1.5x band, all at gate rate 1.0. The K=432 discriminator carries a different
tile (256x64_16x4) of the same TF32 fprop path; the passing cell carries `magma_sgemmEx` FP32 SIMT plus a
winograd data transform. The kill clause did not fire, so the instance-addressable column ships.

Two scope limits are measured and stated rather than assumed. The K=288 and K=576 cells share a shape and differ
only in C_in, so their shared instance is partly trivial; the third cell is a different shape landing on the
same instance, which is the non-trivial observation. Instance identity is environment-local by the census
argument in §3.1, so the column is a within-environment address, not a cross-environment claim. The D-C3 tie-out
mismatch (raw per-draw median 7.212 against the summary-quoted 7.397) is a source mismatch recorded in the
artifact, not threshold-repaired.

Evidence: `results/s214_instance_share.json`.

## 4. What the certificate carries

Per cell the certificate carries `(A/rms_C, B, c*, realized dispatch key, gate vector, draw-rate interval)`,
with the saturated-regime flag where the two-term fit fails and the UNDECIDED marker where the dispatch margin
rule does not decide. It supports:

1. **Census.** 55/55 at 1e-4 at correct identity, gate vector 55/6/0/0, statistic-operand invariant.
2. **Profile.** A per-cell two-term fit whose intercept is family-conditional; a universal floor is withdrawn.
3. **Inheritance.** A near-exact candidate inherits the reference's failing set at >=0.99962 overlap over
   draws and across independent realizations.
4. **Dispatch.** A gate verdict tracks the realized dispatch key at matched depth, measured by single-launch
   argmax with a margin rule, with an instance-addressable column (compute-kernel symbol, tile, launch share)
   resolved across three conv cells on one instance whose rho agrees within 1.165x.

It does not support: a universal intercept, a family constant for `c*`, a continuous derived coordinate for
the gate boundary, an environment-portability claim, a cross-architecture statement, or an instance taxonomy at
a granularity finer than the kernel symbol (accumulator depth and layout are inferred from the symbol, not
independently measured).

## 5. Limitations and non-claims

One architecture, one venv, one driver. The census carries one draw per task, so the rate is quoted with its
interval. Dispatch identity is measured on one shape per family plus one discriminating geometry, so the
dispatch statement is stated over measured tuples, not over all shapes. Reseed replication on the two
inheritance tasks has been deferred since the first census and is declared here rather than excused. The
mechanism by which the October environment dispatched differently is still unidentified; it is unreachable
locally with one arch and one venv. The two-term fit is a five-point fit and the saturated cell is declared.

## 6. Reproduction

`lab/kb_probe.py` regenerates a single cell's certificate from the shipped artifacts in one command. The
CPU-only legs run from inside the supplement package and exit zero. The GPU legs are shipped with the artifact
each produced, so a reader can see what was measured here rather than re-derive it. Row-streams are shipped
gzipped where the budget requires; readers resolve plain or gzip transparently. The provenance table lists
every cited artifact with its sha256, and the audit exits nonzero on any unsupported number.