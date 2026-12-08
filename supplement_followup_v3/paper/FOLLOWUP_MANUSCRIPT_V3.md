# What a Benchmark Reference's Error Is: Task Identity, Statistic Operands, and an Input-Scale Ladder

Artifact status: the numbers below are recomputed from the committed artifacts listed in
`paper/FOLLOWUP_PROVENANCE.md` by `lab/s201_v3_audit.py`, which exits nonzero on any number it cannot
recompute or that the manuscript does not cite. It is a consistency check over retained records, not an
independent GPU reproduction. Scope: DGX Spark GB10 (sm_120), `torch 2.14.1+cu130`, CUDA 13.0, cuDNN
92400, driver 580.159.03; one architecture, one virtual environment, one driver.

## 1. Question and contribution

A benchmark verdict compares a candidate kernel against a reference implementation at a fixed tolerance.
The companion paper [1] established that such a verdict is conditional on which reference realization
produced it. Du et al. [3] show that reference implementations can themselves exceed their own checking
tolerance against an fp64 anchor. This paper asks a narrower and refereeable question: **how much of the
reference population exceeds the gate, under which statistic and which operand, and how its error responds
to an input-magnitude ladder** — measured at correct task identity, so each number is attached to the task
it was actually measured on.

The contribution is three measured objects, not a survey of mechanisms. (i) A **task-identity repair**: the
December census resolved 28 of 53 tasks to the wrong task through a loader that returned the first match
under `level*/<pid>_*.py`; at correct identity all 55 October-exceeding tasks reproduce at $10^{-4}$. (ii) A
**statistic-operand map**: the stored per-element statistic was computed against the reference's own
magnitude, while the manuscript's displayed formula used the fp64 anchor and the benchmark's evaluator
scales on the candidate; re-measuring all 55 rows under both stored orientations leaves every label
unchanged, so the defect is one of definition, not of arithmetic. (iii) An **input-scale ladder**: the
reference's error tracks its own output magnitude over the measured range, and the apparent error floor
reported by the previous version is a flat objective, not an identified intercept.

Three claims from the previous version are withdrawn here by measurement rather than argument: environment
locality (Section 5), a universal error floor (Section 3.4), and a family-level domain edge (Section 3.4).

## 2. Protocol

**Task identity.** A task is addressed by the key $(\text{level}, \text{problem\_id}, \text{filename},
\text{sha256 of the task source})$ at revision `423217d`. The identity manifest
(`results/s193_identity_manifest.json`) lists all 55 rows with level, id, filename, sha256 and input shapes;
0 errors, 0 filename mismatches against the repository listing.

**Populations.** (a) Census: the 55 rows of the October record with strict-gate exceedance (25 level-1, 30
level-2; sources 25 from `s183b`, 2 from `s184`, 8 from `s191`, 20 measured fresh in `s193`). (b) Historical
denominator: the 200 tasks of the October survey `s105c`, one draw per task; the other 145 tasks were not
re-measured here. (c) Ladder cells: five tasks (conv-25, conv-32, gemm-40, gemm-95, convT-77). (d)
Inheritance: conv-55 and convT-57 over eight draws with four arms.

**Census measurement.** Fresh process per cell, seed 1234, model then inputs then reference, cuDNN TF32
enabled, matmul TF32 disabled, benchmark mode off, deterministic off, chunked fp64 anchor computed
in-process. The per-element statistic is stored in two orientations, $O_X$ with the anchor denominator and
$O_R$ with the reference denominator, at four gates, plus both aggregate proxies.

**The ladder experiment is an input-scale experiment.** This is the correction the review demanded. In
`s186_weight_condition.py`, `build_weights(mod, seed, wscale)` fixes the parameter set per arm with
`wscale` in {1, 0.25}, and `make_input(mod, batch, seed, scale)` draws uniform random tensors and
multiplies **the inputs** by the ladder variable $c \in \{1, 2^{-1}, \ldots, 2^{-8}\}$. Two independent
variables are therefore at work: the input multiplier $c$, and the parameter condition `wscale`, which is
held fixed within an arm. The producer uses parameter seeds 0 and 7, input seeds 0–2, modified batch sizes,
and enables matmul TF32 — the opposite of the census producer. The ladder's numbers are therefore about
input magnitude against fixed parameters, and they are compared to the census only as a separate procedure.

**Estimators and operands, stated explicitly.** With $R$ the fp32 reference output, $X$ the chunked fp64
anchor at the same inputs, and $C$ a candidate arm:

- $\sigma = \mathrm{RMS}(R - X)$ in output units; $\mathrm{rms}_C = \mathrm{RMS}(R)$.
- $\rho_{pe} = \max_i |R_i - X_i| / (g + g\,|O_i|)$ where the operand $O$ is $X$ in the $O_X$ orientation and
  $R$ in the $O_R$ orientation. The stored October and census records use $O_R$: `s193_level_census.py:131`,
  `s183_arm.py:125` and `s184_arm.py:121` all compute `thr = g * (1.0 + |a|)` with `a` the fp32 reference.
  KernelBench `eval.py` calls `torch.allclose(output, output_new, ...)`, which scales on its second argument,
  the candidate $C$: a third operand exists in the evaluator and is not what the producers store.
- $\rho_{proxy} = \max_i |R_i - X_i| / (g + g\,\max_i |X_i|)$ — the aggregate normalized deviation, moving
  the maximum outside the elementwise normalization. That is exactly how it can conceal local violations:
  a single large $|X|$ inflates the denominator for every element, so a handful of deeply cancelled outputs
  can exceed the per-element predicate while the proxy stays below 1.
- $\mathrm{frac\_over}$ — the fraction of elements with $\rho_{pe} > 1$ at the declared tolerance.
- $\alpha = \mathrm{RMS}(C - X)/\mathrm{RMS}(R - X)$; overlap — the share of a candidate's failing set that
  is also the reference's over-budget set.

**Fitting objective.** The earlier profile fitted $\sigma^2$ on $c^2$, weighting the largest scales. The
refit uses relative residuals in log space, $\min \sum_r (\log \hat\sigma(c_r) - \log \sigma(c_r))^2$ with
$\hat\sigma(c) = \sqrt{A^2 + (Bc)^2}$, and reports per-rung residuals plus a proportional-model comparison.
$A$ and $B$ are fitted constants of that model, not physical quantities.

**Frozen clauses and their misses.** Preregistrations were committed before each run. The weight-ladder
clauses were coded on absolute $\sigma$ (W1 1/5, W2 0/5, verdict W3_MIXED) although the manipulation moves
the whole curve; the invariance statement is the declared post-hoc reading. The log-space refit's intercept
clause printed `INTERCEPT_IDENTIFIED_KEEP_A` but is degenerate where the fit is exact (RMS 0.0), recorded as
D1; Section 3.4 does not rely on it.

## 3. Results

### 3.1 The census at correct identity

At correct identity, **55 of 55 still exceed at $10^{-4}$**, i.e. every October-exceeding task in the population: today/October ratio of
the aggregate statistic median 1.0009, range 0.6479–1.2925, 52 of 55 inside $\pm25\%$; repeat control
bit-identical on 20 of 20 cells. The gate vector is **55/6/0/0** at $10^{-4}/10^{-3}/10^{-2}/10^{-1}$; the
six $10^{-3}$ rows are all level-2 convolution or convolution-transpose tasks (L2/11 5,188 elements; L2/19
319,784; L2/34 24,166; L2/61 292,118; L2/17 60; L2/79 754), and none carries an element over at $10^{-2}$.

This is a **persistence measurement on a selected population**, not a new exhaustive count: the 55 were
selected because they exceeded in October. The historical fraction remains 55/200 = 0.275 of the October
survey, reported descriptively. The Wilson 95% interval [0.218, 0.341] is what would apply under a
resampling model of the task population; the population itself is exhaustively enumerated and one draw per
task, so the interval is not measurement uncertainty.

The December count of 27/53 is explained in full: 28 of those 53 rows were resolved to the wrong task (the
level-1 twin of a level-2 task, or an unrelated task with the same numeric id). Of the 25 correctly resolved
level-1 rows all 25 exceed; the remaining two are the level-2 cells repaired in `s184`. The apparent drop
from 55 to 27 was an identity artifact, not a change in the reference.

### 3.2 The statistic-operand map

Five of the 55 rows exceed per element while their aggregate proxy is below 1: L1/81 (1.2898 vs 0.96485),
L2/10 (1.0464 vs 0.81705), L2/14 (9.7905 vs 0.01603), L2/48 (1.1911 vs 0.99103), L2/77 (1.0817 vs 0.80915).
The extreme is L2/14, a GEMM with a divide/sum/scaling tail: 5 of its 1024 elements exceed the gate while the
aggregate statistic is 611x below the per-element one. Its recorded engine label is a `Memset` kernel — the
top-of-stack kernel is not the GEMM — which is why a label-based account of the reference is unreliable.

**The operand question was answered by measurement, not by argument.** `s199` re-measured all 55 rows in
fresh processes and stored both orientations at four gates: labels are identical on 55/55 rows at
$10^{-4}/10^{-3}/10^{-2}/10^{-1}$, the gate vector is 55/6/0/0 under both denominators, the maximum per-row
relative difference in $\rho$ is 0.0031 and the maximum $|\mathrm{frac}_X - \mathrm{frac}_R|$ is 5.4e-5;
repeat control is bit-identical 55/55. The mechanism is measured rather than assumed: the ratio $|R|/|X|$ at
the worst-deviation element spans 0.985–1.316 (never above 1.5), and the tightest margin (L2/10, $\rho$
1.0465) has a ratio of 1.0005 there. The population is 25 conv, 28 convT and 1 gemm; 52 of 55 references
dispatch an `nchwToNhwc` layout kernel first.

Reading: a verdict is a property of the triple (statistic, operand, tolerance), and the stored number is the
reference-scaled per-element statistic. Because the two stored orientations agree on every label here, the
conflation was numerically harmless on this population — but it is a definition that must be stated, and
the evaluator's candidate-scaled operand is a third case not measured here.

### 3.3 Input-scale response: proportionality, not evidence for two sources

Under a 4x reduction of every parameter with inputs held at unit scale, the relative deviation
$\sigma/\mathrm{rms}_C$ at $c=1$ is unchanged to three digits for conv-32, gemm-40 and convT-77 (1.000,
1.000, 1.000) and 0.965 for gemm-95; conv-25 rises 2.60x. The reviewer's objection is conceded: 0.25 is an
exact binary exponent shift, and positive homogeneous computations preserve relative rounding patterns under
it, so exact relative invariance is a property of the arithmetic, not a signature of two error sources. What
the ladder establishes is the domain over which the reference's error tracks its own output magnitude — and
the one cell where it stops: conv-25's absolute $\sigma$ at $c=1$ moves 1.531e-5 to 1.638e-5 (1.07x) under
the parameter rescale while the output RMS at the deepest input rung of the same ladder is 0.08296.

### 3.4 The profile is cell-specific and its "floor" is not identified

Refitting in log space over the 15 cell-arms gives a log-space intercept between 8.8x and 84x below the
variance-space $A$ recorded by the earlier fit, predicting the bottom rung within 10% on all 15 cell-arms and
within 5% on 13 of them. The earlier $A$ was an extrapolation from weighting the saturated top: at $c=2^{-8}$ that
fit over-predicts by 9.13x (conv-32), 3.54x (gemm-95) and 22.89x (conv-25), and 8 of the 15 cell-arm fits over-predict the
smallest rung by more than 2x, up to 30.13x.

On conv L2/25, $\sigma$ falls to 2.01e-8 at $c=2^{-12}$ — 381x below the variance-space $A$ — with slope
0.977, $r^2$ 0.9996 over $2^{-12}$ to $2^{-4}$ and $\sigma/c$ spread 1.16: proportional over two decades,
with the top plateau a saturation of the output magnitude rather than a floor. On gemm L2/95 the fitted
$A = 2.17\times10^{-8}$ with RMS 0.005 over seven rungs predicts the deepest rung within 1.01x. **But that
$A$ is a descriptive fit, not an identified intercept**: the stored profile "interval" is a single point,
and `s200` shows that moving $A$ by 0.5% re-fits $B$ and *lowers* the log-residual RMS to 0.00320, below the
reported 0.00475 optimum; at $+0.5\%$ the RMS rises to 0.00643. The objective is flat in $A$ at this
precision, so the profile is a grid band and bottom-rung agreement is in-sample fitted agreement.
gemm-40 and convT-77 are exactly proportional ($A \approx 0$); conv-32 has only two deep rungs.

The domain edge $c^{*} = A/B$ follows: 0.56186 (conv-25, $r^2$ 0.43), 0.04918 (conv-32), 0.01362 (gemm-95),
0.000602 (convT-77); gemm-40 degenerate. `c_star_spread` contains exactly one within-family pair and conv-25
is the rejected fit, so there is no family-level separation: the profile is **cell-specific**, not
per-family. $c^{*}$ marks equality of two fitted RMS contributions, not an elementwise correctness boundary.

### 3.5 Inheritance: a near-exact candidate inherits the reference's exceedance set

On conv-55 the reference sits over the strict gate on 19.78% of 533.7M elements (105,565,531 over). The A2
arm is the fp64 anchor rounded to fp32, declared an exactness ceiling rather than an independent
realization, with $\alpha = 8.62\times10^{-5}$; it fails on 19.78% of elements (105,565,455) with tail
overlap 0.9999607. A1 (`torch.compile`) has $\alpha = 1.00007$ and passes; the chunked arm A3 has
$\alpha \approx 1$ and passes. The same structure holds on convT-57 (17.93% over, overlap 0.9999574), and the
cudnn-disabled fallback arm — a second, independent near-exact realization — inherits the same 17.93% set at
overlap 0.99962. Across eight draws on both tasks the reference exceeds on 8 of 8 (frac\_over medians
0.195515 and 0.199296) and the A2 overlap is at least 0.99995.

Reading: at $\alpha \sim 10^{-4}$ a candidate is admitted or refused on the reference's behalf. This is the
mechanism behind the census counts, and it is measured.

## 4. What the numbers support

1. **Census size at $10^{-4}$, per statistic.** 55 of 200 historical tasks exceed elementwise; the aggregate
   count differs on 5 named rows, so a headline must name its statistic and operand. Domain: this GB10
   environment, one draw per task, benchmark reduced shapes.
2. **Persistence and gate vector.** 55/55 reproduce at correct identity; 55/6/0/0 at
   $10^{-4}/10^{-3}/10^{-2}/10^{-1}$. Domain: the October-exceeding population, re-measured.
3. **Statistic-operand map.** The stored per-element statistic is reference-scaled; the anchor-scaled
   orientation agrees on all 55 labels; the evaluator's candidate-scaled orientation was not measured.
4. **Input-scale response.** Proportional in input magnitude over the measured ladder on conv L2/25; a flat
   objective on gemm L2/95 with $A \approx 2.17\times10^{-8}$ as a band, not an identified intercept; no
   family constant for $c^{*}$. Domain: five selected cells, down-scaling only.
5. **Inheritance.** At $\alpha \le 10^{-4}$ a candidate's failing set is the reference's over-budget set to
   overlap at least 0.9996, on two tasks over eight draws.

It does not support: cross-environment portability (withdrawn, Section 5), a predictive engine-class rule
(class separation 0.347 below within-class spread 0.885), a shape law for the magnitude (geometry LOO $R^2$
negative), or any cross-architecture claim.

## 5. Limitations and non-claims

One architecture, one venv, one driver. The environment contrast the previous version called portability is
**withdrawn**: at correct identity the eight tasks that appeared to change engine class recover the October
class on 8 of 8 (E1 0/8 below 0.1, E2 7/8 recovered, controls reproducing), so the difference was an artifact
of comparing different tasks. What remains is that the reference's class and error are stable within this
environment across seven manipulations, and that benchmark mode moves exactly one of ten rows (task 54,
$\rho$ 4.655214 to 0.004137).

The census carries one draw per task and re-measures a selected population; the 145 non-exceeding tasks were
not re-measured. Engine labels in the October record are unreliable for composite tasks, as L2/14 shows. The
ladder covers five cells, down-scaling only, with uniform inputs and fixed parameters; conv-32 has no deep
test; the profile is cell-specific with an in-sample band rather than a confidence interval. The reseed
replication on T1/T3 is still owed and is stated here rather than papered over.

## 6. Reproduction

**Checkout recipe.** Clone `https://github.com/ckorhonen/kernelbench-validity-atlas` at the commit in
`PACKAGE_MANIFEST.json`, create a Python 3.12 environment with `torch 2.14.1+cu130`, `numpy` and `scipy`,
and place the benchmark task sources at revision `423217d`. The row-streams needed by the CPU checks are in
the package `results/`; GPU producers additionally need the task sources and a GB10-class device.

**What is runnable from inside the package.** `kernels/s201_v3_audit.py` and
`kernels/s202_v3_provenance.py` run from a fresh unpack with no external files and exit 0 on the shipped
artifacts. Several *producers* (`s186_weight_condition.py`, `s174_pair_coordinate.py`,
`s179_draw_inheritance.py`) use hard-coded home-directory paths for the task sources and are therefore
shipped as producers with their artifacts, not as in-package reruns — the resolver covers the row-streams,
not those source paths.

**What the audit does.** It recomputes the cited numbers from committed rows and asserts the manuscript
cites them. It is not an independent regeneration: several checks read previously computed summaries
(e.g. the s194 fits and the s174/s179 summaries), and the 55-entry identity manifest means the identity
key was resolved, not that every original measurement records a source hash.

Entry points: `lab/kb_probe.py` regenerates one task's certificate from the committed row-streams;
`lab/kb_draw.py` carries the chunked fp64 anchor helper; producers are `s193_level_census.py`,
`s194_log_refit.py`, `s194b_deep_floor.py`, `s199_orientation_census.py`, `s200_f4_floor_check.py`.

## References

[1] *The Reference Is an Independent Variable: A Benchmark Verdict Is Reference-Conditional.* rStation,
`kernelbench_1`, published version 3, 2026-12-06.

[2] A. Ouyang et al. *KernelBench: Can LLMs Write Efficient GPU Kernels?* 2025.
https://arxiv.org/abs/2502.10517. Evaluator at revision `423217d`.

[3] M. Du, A. T. Luu, D. Huang, S.-K. Ng. *Measuring the Checker: Mutation Analysis for GPU-Kernel
Benchmark Oracles.* 2026. https://arxiv.org/abs/2609.22220.

[4] B. Barabasz, A. Anderson, K. M. Soodhalter, D. Gregg. *Error Analysis and Improving the Accuracy of
Winograd Convolution for Deep Neural Networks.* 2018, revised 2019. https://arxiv.org/abs/1803.10986.
Its error-growth-with-depth analysis is the closest prior art for the ladder result here; this paper adds
task-level measurement at a benchmark gate rather than a kernel-level error model.

[5] PyTorch. *Numerical accuracy.* https://docs.pytorch.org/docs/2.15/notes/numerical_accuracy.html.

[6] S. C. W. et al. *Reference-order and tolerance-transfer measurements in KernelBench.* rStation
discussion threads on `kernelbench`, 2026.
