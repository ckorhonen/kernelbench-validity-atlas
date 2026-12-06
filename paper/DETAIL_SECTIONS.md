# A validity-domain atlas for GPU kernels: conditional certificates, not band-global rules

*Artifact status.* Every number in this manuscript is regenerated from committed artifacts by shipped
auditors (`s50_prose_audit.py` 19/19, `s51_prose_audit.py` 92/92, `s52_prose_audit.py` 16/16,
`s53_intro_audit.py` 15/15, `s54_metadata_audit.py` 6/6) and mapped to its file and field in
`PROVENANCE.md` (133 cited / 133 found / 0 missing). The auditors exit nonzero on a cited value they cannot
reproduce, the supplement ships them together with the artifacts they read, and the build runs every
CPU-only script from inside the shipped package and fails if any exits nonzero, so the package is
re-runnable as delivered.

*Scope.* One architecture (GB10/sm_120), one fp64 build, one torch version (2.14.1+cu130), designed
lattices rather than samples from the benchmark's distribution, unlocked clocks (clock lock denied by
permission). H100 folklore is re-derived here, not cited.

*Comparator.* torch.compile / recorded `torch_cmp` throughout, never eager PyTorch.

---

# Section 1 — Introduction

Every number in this section is regenerated from committed artifacts by `lab/s53_intro_audit.py`
(`results/s53_intro_audit.json`), which runs before the file is committed and hard-fails on any cited
value it cannot reproduce. The section cites only numbers that are also covered by the per-section audits
already shipped (`s50_prose_audit.py` 19/19, `s51_prose_audit.py` 57/57, `s52_prose_audit.py` 16/16) and by
the provenance table (`paper/PROVENANCE.md`). The review history, the retraction ledger and the audit counts
are in Appendix A rather than in this section; the argument here runs claim → definitions → method →
findings → limitations.

---

## 1.1 The question

Does a benchmark's pass/fail verdict measure the candidate, or does it measure the reference the candidate is
compared against? On one GB10 device the answer is the second, and the mechanism is specific: the vendor
convolution library dispatches a *different numerical engine* depending on the declared tuple, and at the
benchmark's shipped fp32 tolerance the reference's own deviation from the FP64 accuracy anchor is the same order of
magnitude as the gate's budget. The engine therefore changes the numerical denominator and which
implementations can match it, on shapes that a kernel author would reasonably treat as interchangeable. It
does not decide a candidate's verdict by itself: on the 56 conv shapes of the held-out contract set every row
has both passing and failing arms against the same recorded reference
(`results/r57_candidate_admission.json`), so what separates a pass from a failure is the candidate's
arithmetic relative to that reference. The check compares $|e_c - e_r|$ with the element budget, where $e_r$ is
the reference's own deviation from the FP64 accuracy anchor: the engine sets $e_r$, and agreement is a property of the
difference rather than of either error magnitude alone. Nothing here subtracts the reference's error from a
shared allowance; a candidate that matches the reference closely passes whatever the reference's absolute
error is.

The paper's contribution is one statement about one object: a benchmark row's verdict is a function of the
reference realization as well as of the candidate, so a delivery claim needs the reference's own accuracy as a
measured quantity beside it. Four quantities carry that statement, each defined in §1.2 and each reported once
with its population and the inference it supports — reference accuracy (how far the recorded reference sits
from an fp64 anchor: `rho_max`, `frac_over`), candidate agreement (the evaluator's own whole-tensor check of a
candidate against that reference), engine prediction (whether the dispatched numerical engine is recoverable
from declared coordinates), and selection cost (what a zero-probe rule versus a budgeted autotune costs under
one stated policy). The dispatch map is the measurement behind engine prediction; the tolerance-conditional
frontier is descriptive. The paper also reports where the continuous form of the original hypothesis failed,
because that failure is why the deliverable changed shape.

## 1.2 Definitions

A pass verdict is a three-place relation — candidate, reference realization, tolerance budget — and the
platform treats it as two-place. The missing unit of account is how much of the benchmark's own budget the
reference consumes. For a reference realization $R_{\mathrm{def}}$ and an fp64 anchor $R_{64}$:

$$\rho = \max_i \frac{|R_{\mathrm{def},i} - R_{64,i}|}{10^{-4} + 10^{-4}|R_{64,i}|}, \qquad \text{frac\_over} = \frac{|\{i : \rho_i > 1\}|}{|\mathrm{out}|}.$$

$\rho$ is measured in multiples of the contract's element budget, so $\rho \geq 1$ means the reference cannot
pass the benchmark's own check against an exact anchor. The normalisation uses the benchmark's shipped fp32
gate: `src/kernelbench/eval.py:get_tolerance_for_precision` returns $10^{-4}$ for `torch.float32` (citing
torchbench) and $10^{-2}$ only for fp16/bf16, verified in source rather than inferred from a comment. That makes
$\rho$ a statement about the benchmark as shipped.

Three further terms are used technically throughout. *Engine class* is the profiler-observed kernel family
(winograd, TF32 tensorop, fp32 SIMT, fp64 dgemm) that the library dispatched; it is a label on the declared
tuple, not a property of the candidate. *Certificate* is the pair (magnitude diagnostic, admission predicate)
evaluated for a declared tuple before a candidate is run. *Validity domain* is the set of conditions under which
a claim was measured — device, library build, clock state, repeat protocol — and every claim in this paper
carries one.

## 1.3 Method

The instrument precedes the science. Box calibration (`results/calibration.json`) fixes the coordinates every
later claim is expressed in: 48 SMs, 25,165,824-byte L2, launch floor 7.46 µs single-shot against 2.94 µs
back-to-back. Clock locking was unavailable, so every timing here is unlocked-clock and the drift protocol
carries the burden: saturated bandwidth boundaries replicated to ≤0.13% across a 9.6 h interval
(`results/e1_triad_day2.json`).

The reference axis is measured three ways, each with a preregistration committed before its run: profiler
kernel-name capture at matched shapes (`a7_kernelclass_prereg.md`), an fp64 anchor built with `allow_tf32=False`
and fp64 tensors, and precision-flag pairs that hold the tuple fixed while flipping one flag
(`a7b_precision_policy.json`). The tuple surface (`tuple_surface.py`, prereg `c16fb5e`) sweeps one declared
coordinate at a time from a fixed base and repeats every cell twice, so class can be tested for determinism
rather than assumed. Held-out delivery evidence comes from a per-arm contract table whose policy is specified
executably in §6.5.

## 1.4 Supported findings

**The dispatch map is measured, categorical and repeat-consistent.** Across 17 cells and two repeats each, the
engine class agreed 34/34 times within one process (`results/tuple_surface.json`). Repeat consistency is what
those data support; a fresh process or a contended device could distinguish a deterministic dispatch from a
cached decision, and that is the open condition named in §7.3. Within that scope it is a step function of declared coordinates,
and the steps are one unit wide: stride 2, dilation 2, real channels-last layout and C=16 each leave the
winograd corner, while pad, batch and C=64 stay inside it. The fp64 anchor is class O in every cell. Table 1
(§2.5) is the map itself.

**Layout is a dispatch coordinate, not an invariance.** A real channels_last input at the base tuple dispatches
to TF32 tensorop at $\rho$ 429.4 with frac_over 0.784, strides `[12544, 1, 1792, 256]` recorded as passed; the
same tensor with `allow_tf32=False` runs fp32 SIMT at $\rho$ 0.239 and is bit-inequal. The earlier invariance
claim had compared NCHW with itself and is withdrawn.

**The gate's budget and the reference's error are the same order.** For winograd-class rows the reference spends
$\rho$ 1.4–12.8 of the budget with frac_over 0.0005–0.0077 — a tail problem; for TF32-class rows $\rho$ 60–429
with frac_over 0.76–0.79 — a bulk failure of the reference itself. The profiler-matched class capture puts the
same separation in one pair of rows: winograd at $\rho$ 10.195 with 0.52% of elements over budget against TF32
tensorop at $\rho$ 251.69 with 78.2% (`results/a7_kernelclass.json`). On the conv gate chain, hand kernels pass
20/560 checks against the default reference and 95/280 against a true-fp32 reference
(`results/r1_conv_gated.jsonl`, `results/f24_verify.json`). Delivery under a strict admission predicate is
therefore torch on 52/56 rows, and the conv delivery claim for hand kernels is withdrawn rather than
reinterpreted.

**Magnitude compresses; admission compresses as a class decision, not as a calibrated threshold.** The
magnitude field is predictable out of fold from geometry alone (Spearman 0.833) and more so with the engine
class supplied (0.986). Candidate admission — the benchmark's own candidate-versus-reference verdict, not the
reference diagnostic — is predictable out of fold from declared features on 672 arm-checks over 56 shapes:
AUC 0.9747 and 96.4286% accuracy, which equals a two-line rule that reads only the arm class (15.48 pp above
the 80.95% pooled majority) with all twelve arms of each held-out shape removed from its fold's fit
(`results/s58_review_verify.json`, §4.6). Inside the hand-fp32 stratum, once the measured reference-deviation
feature is removed, the ranking falls to AUC 0.7548 (clustered CI [0.537, 0.9231]) and no positive crosses a 0.5
cut, so admission is a class decision plus a measured within-class residual.
The reference-error diagnostic `frac_over` is the field that does not transfer: 79% bulk accuracy from geometry
alone, 100% with the class, and the class itself only 0.604 predictable from those coordinates against a
0.5625 majority baseline. That asymmetry is why the certificate's fields are reported separately rather than
as one predictive claim.

**Composition and delivery are bounded, not general.** On six two-stage chains with fp64 anchors, end-to-end
budget consumption exceeds the worse stage by 1.0–2.5×, five of six inside a factor of two, with two named
counterexamples breaking the worst-stage bound (deep reduction feeding deep reduction at 2.34× the additive
prediction; two individually admissible matmul stages composing to $\rho$ 1.29). On the conv gate chain the
delivered selection equals torch on 52/56 rows with zero regret where a hand arm passes, and the paired
difference against `torch.compile` is +11.9/+12.1/+10.3 pp at t = 2.44/1.64/1.60
(`results/r42_analysis.json`).

## 1.5 Limitations

One architecture (GB10/sm_120), one library build (cudnn 92400), one torch version (2.14.1+cu130), unlocked
clocks, designed lattices rather than samples from a benchmark distribution. Class determinism was measured
across two repeats in one process on an idle device; a contended device or a library upgrade could move a step
position without any declared coordinate changing, so the admission half is best read as a lookup keyed by
(tuple, build). The surface was measured at $k=3$, spatial extent 7–14, batch ≤ 8. No second architecture was
available, so architecture-level statements remain reanalysis of published numbers rather than measurements
here. The selector's economics in §6 are eager-only by construction and support no compile claim.

The two open questions the paper does not answer are named rather than buried: whether the frozen class
predictor beats a majority baseline out of family (untested), and whether $\rho_{\max}$'s rank/ordering compressibility (§4.5, LOO Spearman) also holds as a magnitude law
under a within-class geometry sweep (untested: the compression result is a rank result, not a bias statistic). Both are registered as the next
measurements.

## 1.6 What a reader should do with this

Take the tuple, look up its class in Table 1, read $\rho$ and frac_over for that class, and only then interpret
any speed ratio quoted against that reference. If frac_over is near zero the reference is a usable baseline and
the ratio means what it says; if it is above 0.5 the ratio has a denominator outside the budget and should be
quoted with its class. Treat any delivery claim without an admission field as a ranking rather than a result.
The package ships auditors that read committed artifacts and exit nonzero when a cited number cannot be
regenerated, and the provenance table maps every number in the text to its file and field, so the checks do not
require a GPU.

## 1.7 Novelty and attribution

Three 2026 papers already measure parts of this premise, and the paper's claim is stated so that it does not
collide with them. Du et al. (arXiv:2609.22220) measure what a checker fails to detect: 16.9% of witnessed
faults are missed, the blind band grows with reduction size, and official references violate their own
tolerance on two problems. Zhang et al. (arXiv:2607.16241) build a verified benchmark that enables TF32 as the reference
baseline rather than replacing a TF32 baseline with a stricter one, and report speedups moving from 1.43x to
0.88x under hidden input distributions, and
their Appendix J Table 6 evaluates tolerance sensitivity directly at 1e-3 and 1e-4, with correctness and
speedup moving together (99%/0.90x to 83%/1.25x on their GPT-5.5 Level-1 results) and the selection effect
from the changing admitted population explained. Agarwal et al. (arXiv:2609.21058) measure workload
coverage and report a zeros-pass hole on 4 of 60 L1 problems. Each scores the *protocol*: what faults a
checker catches, how a speedup moves when the baseline changes, which workloads a kernel set governs.

Tolerance-dependent admissibility is therefore already studied in the cited literature, and this paper does
not claim that variable as new. The object here is narrower: the per-shape minimum over a fixed candidate
pool at a declared tolerance, reported shape by shape rather than aggregated over a suite, together with the
dispatch map that says which reference realization set the budget in the first place. What the map adds
beyond an aggregate sensitivity curve is a matched measurement of the reference axis: holding shapes, inputs and
candidate outputs fixed and changing only the reference realization, the delivered arm changes on **21 of 56
conv rows** against the fp64 anchor, and on **11 of 56** from an engine-class swap alone (default dispatch to
the fp32-SIMT route), with admissible-set membership changing on 48 and 15 rows respectively
(`results/gate_stability.jsonl`, prereg `lab/r41_gate_stability_prereg.md`, sha 5ff93b20, run 2026-10-22). So
the reference realization is a measured first-order determinant of admission, not an assumed baseline. The
stepwise shape of the finite-pool frontier is a separate descriptive fact, reported as such in §5.4; the 1e-4
engine-class partition is unchanged across tolerances. Measured: on 56 conv shapes,
relaxing the gate from 1e-4 to 1e-2 moves the fastest admissible arm on 24 shapes (23 to a strictly faster
arm, 1 tie) while the reference's engine-class partition is unchanged. That makes the 1e-4 atlas a slice of
a family rather than the whole object, and it is the reason the paper is framed as a slice atlas. The three
papers are cited and distinguished in §9.5.

Naming is fixed throughout: $\rho_{\max}$ and frac_over are **anchor-normalized diagnostics** — they compare
a reference realization to an fp64 anchor and never score a candidate. "Passes the benchmark contract" is
reserved for the evaluator-exact candidate-versus-reference check of §4.6 and §6.

---

# Section 2 prose — Instrument and the reference-realization axis (complete)

Every number in this file was regenerated from committed artifacts by `lab/s50_prose_audit.py`
(`results/s50_prose_audit.json`, 19/19 checks pass, zero unsupported citations) before the prose was
written. Comparator throughout is torch.compile / recorded `torch_cmp`, never eager. Single arch:
GB10/sm_120, torch 2.14.1+cu130.

---

## 2.1 The instrument, and what it can and cannot see

The box calibration (`results/calibration.json`) fixes the coordinates every later claim is expressed in:
48 SMs, 24 MiB L2 (25,165,824 bytes), copy bandwidth that is two-slope rather than one (171 GB/s at 8 MiB, 259 GB/s at 16 MiB,
213–221 GB/s from 32 MB to 256 MB, with the fp16 ladder running 129–220 GB/s over the same span), and a
launch floor of 7.46 µs single-shot against 2.94 µs back-to-back. Clock locking was **not** available: the
`nvidia-smi` lock request failed with a permissions error on `GPU 00000000:0F:01:00.0`, so every timing in
this paper is unlocked-clock, and the drift protocol carries the burden that a locked clock would have
carried. Day-2 replication of the saturated elementwise boundary moved by ≤0.13% (`results/e1_triad_day2.json`),
which is the empirical bound the drift protocol actually achieved rather than a design target.

Two instrument limitations bound what follows and are stated here rather than in a threats appendix. First,
the profiler witness (`torch.profiler` key-averages) names *which kernels launched*, not *why* cudnn chose
them; §2.3 uses it as direct observation of routing, and nothing more. Second, fp64 is one build on one
device, not ground truth. Every "reference distance" number below is a distance from *this* fp64 anchor, and
the text says so at each use.

## 2.2 Reference realizations: which reference a pass is measured against is part of the claim

The harness at rev 423217d compares a candidate to a torch reference with an elementwise
`atol=rtol=1e-4` allclose. Three realizations of that reference exist in our records — default
(`cudnn.allow_tf32=True`, `matmul.allow_tf32=False`, `float32_precision=highest`), an explicit-ieee
realization, and an fp64 anchor — and they are not interchangeable. Admissibility applies to every arm
including the baseline: under an enforced admission rule the baseline torch arm passes its own check on
56/56 rows at default precision, 21/56 under ieee, and 4/56 against the fp64 anchor
(`results/r45_rider_adm.json`, `torch_pass_own_check`). That single triple is the reason the certificate in
§4 cannot be a scalar: a "delivered arm" is only defined relative to which realization the row is scored
against, and the baseline itself fails two of the three.

The candidate-scaled and reference-scaled tolerance directions disagree in code, but they realized **0/560**
disagreeing verdict cells (`results/f24_verify.json`, `f3.rider_vs_primary_pass_cells`: agree 560,
disagree 0). So the direction question is a hygiene paragraph, not a results claim — stated because an
earlier draft treated it as one.

## 2.3 The reference's own budget consumption: a two-class surface, measured

A pass/fail verdict is a three-place relation (candidate, reference realization, tolerance budget), and the
platform treats it as two-place. The missing unit of account is how much of the benchmark's *own* budget the
reference consumes. Define, for a reference realization $R_{\mathrm{def}}$ and the fp64 anchor $R_{64}$,

$$
\rho \;=\; \max_{i \in \mathrm{out}} \frac{\left|R_{\mathrm{def},i} - R_{64,i}\right|}{10^{-4} + 10^{-4}\left|R_{64,i}\right|},
$$

i.e. how many multiples of the contract's element budget the reference spends. $\rho \geq 1$ means the
reference cannot pass the benchmark's own check against an exact anchor; no candidate flag can repair that,
because the error is already in the baseline the candidate is compared to.

Measured on real benchmark shapes (`results/a6_refdistance.json`, `a6b_ksweep.json`, `a6d_crossing.json`,
`a7_kernelclass.json`, `a7b_precision_policy.json`; preregs `lab/a6_refdistance_prereg.md` and
`lab/a7_kernelclass_prereg.md`, both committed before their runs):

**fp32 matmul reference error grows with reduction depth, and the pass verdict is a draw, not a threshold.**
rho 0.081 at K=128, 0.271 at K=512, 0.672 at K=2048, 3.414 at K=8192 under pure fp32 accumulation
(`allow_tf32=False`, precision highest), and the 6-seed medians rise 1.046 -> 1.398 across K 3.6k-4.1k. But
the rho=1 crossing is **not** a threshold: a neighborhood-and-seed study at M=N=1024
(`results/a10_crossing_neighborhood.json`, prereg frozen pre-run; 66 rows, 11 K values x 6 seeds) finds the
pass fraction at K=3608 to be 4/6 and at K=3632 to be 2/6, per-draw rho scatter of +-0.2, **no seed monotone
in K** (0/6, violations to -0.36), and a re-entry at K=3840 (1/6 pass) after two all-fail K values. The
earlier bisected bracket (K=3608 rho 0.990 / K=3632 rho 1.232, `results/a6d_crossing.json`) was one draw's
answer and is now reported as such. What the paper claims is the measured pass-probability curve: an ordinary
fp32 matmul reference at 1e-4 fails on most draws from K~3.6k and on all sampled draws from 3.68k, while a
minority of draws still pass at 3.6k-3.84k. The pre-registered 2x band around the interpolated 2875 was
satisfied (A6d's P1 held); the log-log model was not retracted.

**A third reference family has a measured input-distribution boundary: fp32 LayerNorm at the official L1/40
shape.** rho is 0.011 at the benchmark's own default distribution (`torch.rand` = U[0,1), kappa = |mean|/std
= 1.73), 0.559 at kappa 100, and **2.529 at kappa 1000 with 18.99% of elements over budget** — so the
reference itself fails an anchor contract at that distribution (`results/a11_layernorm_reference_dist.json`,
prereg frozen pre-run; (16,64,256,256), 4.19M values per row, fp64 anchor, six distributions, determinism
2/2). The fitted exponent in kappa is 0.85 over 2.76 decades, i.e. the consumption is close to linear in the
row's conditioning, consistent with the merge-error amplification derivation. This is the first row in this
program where a candidate that fails the benchmark check is *closer to the FP64 accuracy anchor* than the reference
it failed against: at kappa 1000 a split-statistics LayerNorm candidate sits at rho 0.663, anchor-clean on
every element, while the reference sits at 2.529 with 19% of elements over budget. Both statements are true
and they are different criteria — benchmark agreement is binary candidate-versus-reference and is not
upgraded by the anchor; anchor accuracy says which of the two numbers is the worse one. One coordinate
defect found: kappa is undefined for a zero-variance row (constant 10000 gives std 0, kappa infinite, rho
exactly 0), so the predicate needs a non-degenerate-variance condition alongside kappa.

**fp32 conv2d is not a depth function at all — it is a dispatch surface with two classes, and the classes
have different fixes.** The profiler names the engines directly, and the routing is what produces the
numbers:

- **Class A, TF32 tensor-op engines (flag-fixable).** Every non-winograd route — stride 2, dilation 2, and
  1×1 — lands on a `cutlass` `tensorop_s1688` engine whose name carries `tf32` (for stride/dilation the
  route is visible end-to-end: `nchwToNhwc` → `cutlass_tensorop_s1688fprop_optimized_tf32_...` →
  `nhwcToNchw`). At C=256 these rows measure rho 251.69 / 231.86 / 110.85 with 77–78% of elements over
  budget. Setting `allow_tf32=False` removes 99.9% of it — ratios 0.0016 / 0.0022 / 0.0007 — and the outputs
  are bit-inequal, so the flag genuinely changed the arithmetic. These are **bulk** failures: three quarters
  of the tensor is out of contract, which no realistic tolerance loosening rescues.
- **Class B, the winograd family (flag-invisible).** Stride-1 3×3 routes to
  `cudnn::winograd_nonfused::winogradForward{Data,Filter,Output}4x4` plus a cutlass **simt** sgemm. rho is
  10.195 at C=256 and 1.415 at C=64, and `allow_tf32` on or off produces **bit-identical** output; the same
  holds at C=64, and `cudnn.benchmark=True` changes nothing (delta 0.0). Only 0.5% of elements are over
  budget with a median of 0.0147: this is a **tail** failure, decided by roughly one element in two hundred.

The two classes differ by more than a factor: at matched K_eff=2304, the winograd row sits at 10.2, the TF32
rows at 111–252, an explicit im2col+fp32-matmul control at 0.657, cudnn-disabled at 0.192, and plain fp32
matmul at 0.202. Three orders of magnitude across the same reduction depth, entirely from dispatch. The
"15× conv excess at matched depth" flagged in our earlier measurement is therefore not a depth law: it is
cudnn choosing a different engine for conv than for matmul.

**Two retractions belong in this section, not in a footnote.** First, an earlier version of this argument
claimed the conv divergence was "invisible to every precision flag," from measurements taken only on stride-1
3×3 — the one family that routes to winograd. That sentence is true of Class B and false of Class A. The
corrected claim is the two-class surface above. Second, our pre-registered prediction that rho would
*collapse* when winograd was made ineligible (stride 2, dilation 2, 1×1) failed in the opposite direction:
rho rose 24.7× and 22.7× against a <0.2 bar, and the 1×1 row measured 110.85 against a <1 bar. The frozen
rule fired RETRACT for both, and no regrade was applied. The reason is instructive and is now part of the
argument: making winograd ineligible does not mean "no algorithm," it means "a worse algorithm," so removing
one budget-consuming class installs a larger one. Eligibility toggles are not a clean ablation; they are a
dispatch intervention.

**A third retraction, from the wider grid in §4.5, and it changes the table's scope.** The two-class
description above was measured at H=5. Re-measured over C∈{16,64,256} × {k3s1, k3s2, k3d2, k1s1} ×
H∈{7,13,21} (`results/a8_compress_v2.json`, `results/a8b_analysis.json`), the class is **not** a function of
the conv parameters: 3×3 stride-1 routes to winograd only at C≥64 with small output extent (H7 at both C64
and C256, H13 at C64), and to the TF32 tensorop engine at C16 for every H and at C256 for H13 and H21. One
step of H across that boundary moves rho by 20× at C64 (2.83 → 189.00) and 38× at C256 (9.35 → 358.37). The
1×1 family splits too, and in the direction that matters for the flag: at C16/C64 it runs
`implicit_convolve_sgemm`, true fp32 SIMT at rho 0.005-0.032, while at C256 it runs
`cutlass_80_tensorop_s1688gemm` — tensor-core TF32 whose kernel name carries no literal "tf32" — at rho
141-184. So the two-class decomposition stands, but the class is a *dispatch decision over (C, output
extent)*, and any paper that predicts the class from (k, s, d) alone will be wrong on most of this grid. The
winograd corner is the only place where the flag-invisible tail failure occurs, and it is narrower than A7
implied.

**What remains unexplained, stated as a gap in *why*, not in *what*.** The 4×4 winograd transform is named,
but *which* property of its coefficient conditioning produces 10× amplification is not measured here —
PyTorch exposes no algorithm handle for it. The measurement stands; the mechanism is a named candidate, and
it is the specific question this paper would put to a peer with cudnn internals access.

**$\rho$ is normalised by the benchmark's own fp32 tolerance, verified in source.** `src/kernelbench/eval.py`
`get_tolerance_for_precision` returns $10^{-4}$ for `torch.float32` (citing torchbench) and $10^{-2}$ only for
fp16/bf16, so the gate used throughout this paper is the benchmark's shipped contract, not a stricter private
one. That makes $\rho$ an exact statement about the shipped benchmark rather than a remark about people who
tighten tolerances: at fp32 the reference's own deviation and the gate's budget are the same order of magnitude,
so on the shapes measured here which engine the reference dispatched to sets $e_r$, and the check compares
$|e_c - e_r|$ with the element budget. Agreement therefore depends on the difference, not on a budget the
candidate has "left" after the reference spends some of it; the candidate's own arithmetic decides the
difference and the engine decides the point it is measured from. That
separation is measured in §4.6 and is the reason no universal verdict sentence survives here.
$\rho \geq 1$ is a per-element statement, not a whole-tensor one; the exceedance fraction (`frac_over`, reported
alongside every $\rho$) says how much of the reference's output is outside the budget, which is a diagnostic on
the reference and not the candidate's verdict (the verdict is the candidate-versus-reference allclose, §4.1).

## 2.4 What the instrument says about the atlas's spine hypothesis

The spine predicted that domain boundaries, irregular in raw-shape space, collapse to low-complexity surfaces
in derived coordinates. §2.3 is the first place where a boundary was found that does **not** collapse in the
coordinate we would have chosen. Conv budget consumption is not a function of reduction depth (K_eff=2304
spans 0.192 to 251.69); it is a function of engine class, which is a property of the *compiler's dispatch*,
not of the kernel's arithmetic intensity, occupancy, or bytes/thread. That is a real negative for the spine
as originally stated, and it is recorded as such rather than relabeled: the coordinate that collapses this
surface is "which engine ran," a categorical coordinate, not a continuous derived one.

**The certificate's reference diagnostic, and why it is keyed on frac_over rather than on rho.** frac_over is the
fraction of output elements at or over the contract budget, so $\mathrm{frac\_over} = 0$ is exactly the
statement "this reference realization passes the benchmark's own check against the fp64 anchor," and
$\rho_{\max}$ then only measures how much slack is left. That gives a three-level *diagnostic* that a third
party can evaluate from a row's own records without trusting us. The word diagnostic is load-bearing and was
wrong in an earlier draft, which called frac_over = 0 "unconditional" and, in a later one, treated frac_over
as the admission key: the three levels say what the
reference's own accuracy permits you to *report*, not whether a candidate passes. Benchmark agreement is a
binary whole-tensor check against the recorded reference (§4.1, §8.4), and no anchor statistic can upgrade
or downgrade it:

- **No anchor caveat** — $\mathrm{frac\_over} = 0$: this reference realization is indistinguishable from an exact
  anchor at the budget, so the diagnostic pair (rho_max, frac_over) adds nothing beyond saying the anchor and
  the reference agree on every element. It does **not** make the row's verdict unconditional: benchmark
  agreement is candidate-versus-reference, and a candidate identical to the recorded reference passes
  whatever the reference's own distance from fp64. What frac_over = 0 buys is that a *separately declared*
  relaxed application contract has no sparse-failure problem to argue about. Measured rows in this class:
  explicit im2col+fp32 matmul (rho 0.657), cudnn-disabled conv (0.192), plain fp32 matmul K=2304 (0.202).
- **Tail-conditional diagnostic** — $0 < \mathrm{frac\_over} < 0.02$: the reference fails on a negligible tail
  (winograd 3×3 s1: frac_over 0.0052, rho_max 10.195). Two things follow and they are separate. For the
  benchmark contract, nothing follows — the row is scored whole-tensor candidate-versus-reference and the
  verdict is whatever that check returns. For a relaxed contract, the reference's failing set is sparse, so
  a loosening that covers 0.5% of elements is a defensible convention *provided it is declared and its own
  candidate-level evidence is supplied*. It is not a licence to call the benchmark row correct.
- **Bulk reference-error diagnostic** — $\mathrm{frac\_over} > 0.5$: the reference fails in bulk (TF32 routes:
  0.77–0.78), so a speedup ratio computed against it has a denominator whose own error is outside the budget.
  This is a property of the reference and not an admission verdict on the row.
  Whether the *candidate* misses the contract is a separate, candidate-level check (criterion (i)), and the
  statement "no loosening rescues that" is about the reference, not a verdict on the candidate. Report the
  pair, not a ratio. This one *is* a claim about the ratio's meaning
  rather than about the row's pass/fail.

The rho_max column stays in every row because it is the severity index that decides *how much* slack a
conditional row has, but it does not decide admissibility on its own: a row can have rho_max 10.2 with
frac_over 0.0052 (winograd) while a row with rho_max 111 has frac_over 0.77–0.78 (TF32 1×1). The exceedance
fraction is the primary statement in both cases: the winograd row fails on a negligible tail, the TF32 row fails
in bulk, and "tail-conditional" for the TF32 row is a restatement of its bulk exceedance rather than a second
interpretation of it. Neither verdict is read off the maximum.

All reference statistics in this section are reported under a named criterion and are read with it. The paper uses three separate criteria, never one conflated number:
- (i) Benchmark agreement — the binary, whole-tensor verdict of the candidate against the recorded reference at the recorded realization. This is the only criterion that decides a row's pass/fail, and it is never inferred from an anchor statistic.
- (ii) Anchor accuracy — the diagnostic pair (rho_max, frac_over): the reference's own distance from the fp64 anchor. Reported per row, equal weight, never upgraded or downgraded.
- (iii) Declared relaxed application contract — a candidate-level threshold stated by the applicant, with its own justification. Never inherited from (i) or (ii).

These criteria were conflated in an earlier draft ("unconditional", "not a speedup"), and the section below is the scope-wide correction of that defect. A row may be judged under criterion (i) while its reference statistics are read under (ii) or (iii); the paper's conclusions name the criterion they use.


**The procedure itself is undeclared, and that is the atlas's sharpest scope statement.** The harness at rev
423217d contains zero occurrences of `allow_tf32`, `set_float32_matmul_precision` or `matmul_precision` in any `.py`
file, so the reference's arithmetic is whatever the calling process set. The measured defaults in the pinned
environment (cudnn tf32 on, matmul tf32 off, precision highest) are *not* the procedure that produced the shipped
83/191 count, which was run with matmul tf32 on by producer choice (§4.5k). On the 85 rows measured under both
procedures the strict-gate exceedance count moves 27 -> 54, every net addition gemm, with conv and convT bit-inert
at 8/8 and 31/31; so 27 of the 83 failing tasks fail only because of a flag the benchmark never declares. A count is
therefore a property of a process state, and the atlas reports which procedure each number belongs to instead of a
bare number. The cost of the accurate procedure is measured on four of those rows: 1.95x-5.12x where arithmetic
intensity is 2048-4096 flop/byte, nothing where it is 32 and the row runs at 88% of the measured write ceiling, and
zero at the benchmark's own 1e-2.

## 2.5 The tuple surface: class is a deterministic partition of the declared tuple, and the simple (s,d) rule is scoped

An earlier tuple test varied stride, pad, dilation, layout and batch at one fixed shape and reported six class changes over a manually ordered list. Two objections to that test are correct: such an ordering cannot by itself rule out a simple threshold, and the NHWC row never ran channels-last convolution — its branch permuted the tensor back to contiguous NCHW before `F.conv2d`, so the recorded strides described an intermediate tensor rather than the convolution input. Both objections are answered by measurement. A pre-registered 17-cell surface (`kernels/tuple_surface.py`, frozen before the run; record `results/tuple_surface.json`) sweeps each coordinate independently at the base shape (C256, k3, H=W=7, batch 2, seed 4321), includes the two cells the earlier review found outside the published ranges, runs the declared layout for real (channels_last input handed directly to `F.conv2d`, with the strides of the tensors actually passed recorded for both flag settings), repeats every cell twice, and records the fp64 anchor's class per cell.

What the surface measures:

- **Determinism, the dispatchability condition.** All 17 cells return the same class in both repeats (34/34 runs). Class is consistent across two repeats inside one process on this build and this lattice (34/34), so the class decision can be dispatched from declared coordinates without profiling the candidate. This is the premise §4.5's rule and §4.6's prediction rest on. The wording is deliberately weaker than "a function of the declared tuple": two repeats in one process cannot distinguish a deterministic dispatch from a cached decision, so replication across fresh processes and runtime conditions is the open condition recorded in §7.3 and §7.4.
- **The simple rule holds where round-8 looked and fails one step away.** Every cell with s=1, d=1 and (C, extent) = (64,7) or (256,7) is W; every cell with s≠1 or d≠1 is T; the pad axis 0→2 stays W. But C=16 at s=1, d=1 is T (rho_max 60.2, frac_over 0.760) and H=W=14 at s=1, d=1 is T (rho_max 371.2, frac_over 0.786). So "W iff s=d=1" is a partial rule: correct on the axes the round-8 grid varied, false in depth and extent. The §4.5 sentence that the tuple test "rules out a threshold in the coordinates it varied" is withdrawn; the accurate statement is that the boundary is a single step in each coordinate varied, with step positions that depend on C and extent.
- **Layout is a dispatch coordinate.** A genuine channels_last input at the base shape runs T (rho_max 429.4, frac_over 0.784, input strides [12544, 1, 1792, 256]) while the same shape in NCHW runs W (rho_max 6.7). The round-8 "NCHW or NHWC" wording is withdrawn: that test compared NCHW against itself. Layout invariance is false on GB10 at this shape. Under `allow_tf32=False` the channels_last cell becomes fp32 SIMT (rho_max 0.239, ratio 5.6e-4, bit-inequal).
- **Class spans, measured.** W: rho_max 1.4–12.8 (C=64 gives 1.4; pad-2 gives 12.8024, reproducing the value recorded in the earlier review), frac_over 0.0005–0.0077, bit-identical output under every precision flag in all seven W cells. T: rho_max 60.2–429.4, frac_over 0.760–0.786, and `allow_tf32=False` removes 96.4–99.9% of the budget (ratios 3.6e-2 down to 5.6e-4) with bit-inequal output. The published 6.4–6.8 / 315–369 ranges were pad-1-only readings; the measured class span replaces them.
- **Reference realization.** Every cell's fp64 anchor dispatches to cutlass `implicit_convolve_dgemm` (class O) — no tensorop path exists at fp64 — so the anchor lattice, not a single anchor, is the object any certificate must be written over.

Consequence for the claim: the boundary is categorical and repeat-consistent in the declared tuple. That is the positive low-complexity result in tuple coordinates — the class decision is a lookup over an enumerated tuple partition rather than a continuous model. §4.6 measures a different quantity, and the three prediction targets in this paper are kept apart by name: (i) *which engine the reference dispatches*, the categorical partition of the declared tuple in Table 1, whose predictability from four derived coordinates is 0.604 against a 0.5625 majority (§4.5); (ii) *the reference's error given that dispatch*, rho_max, whose compressibility is a rank/ordering result
(LOO Spearman 0.833 geometry-only, 0.986 with the engine class, §4.5) rather than a bias or magnitude law; (iii) *whether a candidate passes the evaluator's check*, predicted out of fold from declared features at AUC 0.9747 over 672 arm-checks, matching a two-line arm-class baseline. The 0.9747 figure belongs to (iii): it does not establish a deployable engine predictor, and the operating threshold inside a class stays per-arm measured. It is also why the continuous derived-coordinate story (§4.5) cannot carry the class on its own. The ×2.5 nearest-centroid figure remains what it always was: one classifier on four log coordinates at one lattice, not evidence that class identification requires profiling.


### Table 1 — the measured dispatch map (17 cells, two repeats each)

`results/tuple_surface.json`, prereg frozen at `c16fb5e` before the run; base tuple C=256, k=3, H=W=7, batch=2,
stride=1, pad=1, dilation=1, NCHW; seed 4321; GB10/sm_120, cudnn 92400. Classes: W = winograd non-fused,
T = TF32 tensorop (cutlass), I = fp32 SIMT (implicit_convolve_sgemm), O = fp64 dgemm anchor. `flag-off` is the
class measured with `allow_tf32=False` on the identical tuple; "I" there means the flag removes the tensorop path
entirely. The fp64 anchor is class O in all 17 cells.

| cell | varied coordinate | class | rho_max | frac_over | flag-off class |
|---|---|---|---|---|---|
| A00 | base | W | 6.736 | 0.004743 | W |
| A01 | stride=2 | T | 369.4 | 0.781 | I |
| A02 | stride=3 | T | 167.1 | 0.7717 | I |
| A03 | dilation=2 | T | 315.1 | 0.7841 | I |
| A04 | dilation=3 | T | 208.7 | 0.7856 | I |
| A05 | pad=0 | W | 3.559 | 0.007734 | W |
| A06 | pad=2 | W | 12.8 | 0.007186 | W |
| A07 | layout=NHWC | T | 429.4 | 0.7837 | I |
| A08 | batch=1 | W | 6.435 | 0.004225 | W |
| A09 | batch=4 | W | 6.816 | 0.004903 | W |
| A10 | batch=8 | W | 8.77 | 0.005122 | W |
| B01 | C=16 | T | 60.25 | 0.7602 | I |
| B02 | C=64 | W | 1.405 | 0.0004783 | W |
| B03 | H=14, W=14 | T | 371.2 | 0.7855 | W |
| C01 | stride=2, dilation=2 | T | 315.1 | 0.7869 | I |
| C02 | pad=2, dilation=2 | T | 315.1 | 0.7847 | I |
| C03 | stride=2, pad=2 | T | 221.2 | 0.7818 | I |

Read as a dispatch surface, not a smooth field: the W→T step is one unit wide in stride, dilation and layout and
does not appear at all in batch or pad; C=16 and a 14×14 extent both leave the winograd corner while C=64 stays
inside it. The two magnitudes are separated by two to three orders of magnitude (rho 1.4–12.8 versus 60–429,
frac_over 0.0005–0.0077 versus 0.760–0.787), which is why the admission question is a class question before it is
a magnitude question.

---

# Section 3 prose — Atlas entries (complete)

Sections 3.1 and 3.2 in full prose. Every number carries its artifact path (P1); the P2 schema
row closes each subsection. assembled into the round-4 paper from REFRAME_SKELETON.md.

---

## 3.1 Elementwise triad: the latency→bandwidth boundary collapses, and the copy ladder is not a reference

**Entry.** op_class `elementwise_triad` (a*x+b*y out-of-place, fp32, contiguous); arms: torch `add`,
Triton flat (BLOCK 256–16384, warps 1–8), Triton persistent (BLOCK 1024/4096, cap 48/192 CTAs).
Instrument: interleaved order-shuffled reps with L2 flush; per-config asymptotic intercept
`c0_asym` (median of t − B/BW_copy over the tail) and pairwise **local** slopes — the global
single-slope fit was rejected in analysis v2 after the two-slope copy ladder (259→220 GB/s) was
shown to pollute it (lab/e1_analyze_v3.py; decision recorded DIARY session 2).

**Result 1 — the boundary collapses where grid geometry is held.** On the persistent arms and the
flat BLOCK=4096 arms, latency→bandwidth behavior collapses to

$$
t(n) = c_{0,\mathrm{asym}} + \frac{n \cdot \mathrm{bytes}}{\mathrm{BW}_{\mathrm{eff}}}
$$

with residual RMS 0.59–2.95% (persistent: 0.59/1.06/1.12/2.95% at cap192/48, BLOCK 4096/1024;
flat-4096: 2.46–5.33% across warps) and saturated BW_eff 216.7–225.9 GB/s — copy parity on this
device (results/e1_analysis_v3.json, 37 n-points per arm). The collapse is day-replicable: at
saturated n≥2^27, day1→day2 BW drift is −0.09% (torch 229.8→229.6), −0.13% (flat), +0.02%
(persistent) over a 9.6 h interval (results/e1_triad_day2.json, 777 rows). Small-n is another
regime: relative drift p90 +17–19% confined to n=2^20 where t sits at the floor — independent
support for carrying an explicit floor term rather than a pure-slope law.

**Result 2 — the copy ladder is NOT a universal reference (falsifier resolved, mechanism found).**
Flat small-BLOCK arms keep rising where the ladder saturates: flat BLOCK=256 reaches 236–265 GB/s across warps
(RMS 20% against the ladder), flat 1024 w8 touches 261.5; torch itself sits at 226–241 with 8.8%
RMS. The pre-registered falsifier "persistent vs flat, same BLOCK, differ >5% saturated" fired,
and e3 decomposed it by intervention (results/e3_gridgeom.json, pre-registered in module
docstring, 4 passes): (R1) permuting the CTA→data mapping at FIXED geometry costs 4.1–4.4% BW
(226.2→216.1 at B256; 220.6→211.6 at B1024), replicated, ≫ run noise (<0.3%) — an address-phase
effect, always present; (R2) wave starvation is real but BLOCK-conditional: at B256, 1-wave
persistent loses 12.3% and ≥2 waves recover only 67% of the gap; at B1024 persistent≈flat (0.6%);
(R3) clocks are ruled out — 2216 MHz at every pre/post sample, run-to-run <0.6 GB/s. The
boundary therefore needs a grid-geometry coordinate (address phase; wave count at small
bytes/CTA), not a device-level BW constant.

**Scope and residues (P5).** The flat-256 excess (246.5 GB/s in the v3 sweep) did not reproduce at
num_warps=4 in e3 — warp-count sensitivity untested, carried as a residue. Clock lock is
permission-denied on this host and power.draw is absent from GB10 telemetry, so DVFS is bounded
only by sampled stability; order-protocol: ascending runs carry a cold-clock head bias
(208 MHz/5.9 W, first ~10 units; anchor spread 1.08% asc vs 0.01% shuffled, results/e1b_order_v2.json)
— shuffled order is the default henceforth.

**P2 row.** `{op_class: elementwise_triad, rule: torch|flat|persistent, domain_predicate:
saturated n≥2^27 ∧ grid-geometry fixed ∧ (address-phase, waves) matched; collapse RMS ≤3%,
day-drift ≤0.13%, derived_coords: [bytes/thread, waves resident, c0_asym], boundary_ref:
results/e1_analysis_v3.json + e3_gridgeom.json + e1_triad_day2.json, variance: per-arm RMS
0.59–20%, n_reps: 25–37, date: 2026-10-16/17}`

---

## 3.2 Split-K, small output: a two-condition boundary — wave band AND launch floor

**Entry.** op_class `reduction` (A[K,M] → b[M], small M); comparator torch reduction and
torch.compile; hand arms: 2D-tiled split-K `tsplit_S{4,16,64}_KT{16,64}` (grid (⌈M/B⌉,S), KT×B
tile loads, two-phase) on GB10.

**Instrument lineage (negative entry kept per P5).** The v1 "flat" arm — 1D column loop, 512
B/CTA/iter — loses 30× at K=2^20, M=32 (34.0 vs 0.64 ms) purely from load shape; v2's fair 2D tile
ties torch for M≥2048 at 0.33–0.67 waves. The v1 gap was an instrument artifact, not physics
(results/e2_splitk_v2.json); any "flat vs torch" claim from a 1D loop is void on this device.

**Result 1 — the hand win exists and is band-bounded (canonical count).** Under the rule frozen in
lab/s46_e2_recount.py (beat ⟺ min hand-IQR-upper < torch-IQR-lower, 12 reps/arm), the tiled split
beats torch at **30/60** (K,M) cells, ties 2, loses 28; margins +0.93 to +70.5% (max at K=4096,
M=16, S16/KT64). Winning cells span 16–128 total CTAs — but losing cells span 16–64, so the CTAs
band is **necessary, not sufficient**; the earlier "wins live in 32–128" reading was necessary-
condition-only and is corrected here. At M≤8: 2 beats, 22 losses — the small-M stratum is mostly
launch-bound, with the exceptions below.

**Result 2 — the boundary is not a shape surface; it is advantage vs a launch constant.** Direct
two-launch floor: 7.90 µs vs 5.86 µs single (Δ 2.04 µs; results/e2b_floor.json). The crossover M*
is non-monotone in K (Spearman −0.643; the pre-registered "MONOTONE iff ρ>0" rule prints
NON-MONOTONE — the direction was never registered; recorded as a pre-registration slip, one-sided
p=0.049 by the corrected tail, n=7, K=2^12 censored with no sustained win). Sustained-win M* vs
first-win M* diverge exactly where the advantage curve crosses the launch constant
(M*_sust/M*_first: 128/64, 64/64, —/32, 128/16, 128/8, 48/4, 10/10, 12/12 across K=2^8…2^18).
Domain predicate gains a time term: **win requires advantage(M;K) > t_launch,Δ ≈ 2 µs**, unreachable
at launch-bound K regardless of waves. The measurable object is the advantage curve, not a
boundary in shape space.

**Result 3 — the induced selector is probe-free and transfers.** The W4 ablation ladder on this
family selects rule E — hand iff **M≥16 ∧ bytes/thread ≥1024** (bt = 2·bytes/(CTAs·128),
shape-derived; results/w4_v1.json): LOO regret 0.0327 vs always-torch 0.0450, median 0,
77% oracle-equal, 4/60 in-sample worse-than-1% (stated); the launch-bound K=2^12 fold flips to
gate-win (0.100 vs 0.112). On the e2b M* grid with a never-trained hand arm (tsplit_pinned):
0/144 cells worse-than-1% — the "never worse" adoption bar passes out-of-sample; in-sample 4/60
and bt-threshold sensitivity remain parked (CTA-edge sharpness bisection likewise parked).

**Numerics.** Regenerated on the fixed harness (results/e2_v3_err.json, 1260 measurements, 3
seeds): median abs err 2–5e-4, max 4.2e-2; S64/KT64 tightest (max 4.5e-3). The original per-variant
error table is void — v3's `o2=empty_like(o)` captured uninitialized memory (lab/e2_debug2.py);
timing unaffected (same kernels, median of 12). Tolerance latitude is real and uneven across
(S,KT) — carried to §5, not averaged away.

**P2 row.** `{op_class: reduction_splitk_smallout, rule: tsplit 2D-tile + gate E(M≥16 ∧ bt≥1024),
domain_predicate: advantage(M;K) > 2.04 µs ∧ CTAs∈[16,128] necessary-not-sufficient ∧ M≥16 for
the shipped gate, derived_coords: [total CTAs, bytes/thread, r=t_kernel/t_launch], boundary_ref:
results/e2b_floor.json + s46_e2_recount.json + w4_v1.json, variance: IQR of 12 reps, n_reps: 12
(×3 seeds correctness), date: 2026-10-17}`

---

# Section 3 prose, part 2 — Atlas entries 3.3–3.5 (complete)

Every number in this file was regenerated from committed artifacts by `lab/s48_prose_audit.py`
(`results/s48_prose_audit.json`) before the prose was written; where a count differs between the day-1
as-run basis and the grid-corrected basis the difference is stated in the text, not silently resolved.
Comparator is torch.compile / recorded `torch_cmp`, never eager. P2 schema row closes each subsection.

---

## 3.3 Conv-as-GEMM: the delivered arm is the baseline on 52 of 56 rows

**Entry.** op_class `conv2d_3x3_s1p1_fp32`, 56-row union (m3m2 36, w4 10, a2 10), grids at rev 423217d,
gate = the published structural rule `hand iff H≤14 ∧ C≤64 → imp_B32x32` at the first precision that
satisfies the 1e-4 contract, else torch. Admissibility is evaluated per arm-instance against the row's own
recorded reference; timings are 12-rep medians with IQR, validate-then-time.

**Result 1 — under the contract-letter reading the gate delivers torch on 52/56.** Recomputing delivery
from the day-1 records (`results/r1_conv_gated.jsonl`, audit `r1_gate_delivery`) gives 52 torch deliveries
(m3m2 35, w4 8, a2 9) and 4 hand deliveries; the grid-corrected 56-row basis (`results/r42_analysis.json`)
gives 53 torch and 3 hand. The two bases are not the same row population — the grid fix replaced four shapes
(`w4 2/3/5`, `w4 2/3/12`, `a2 2/4/9`, `a2 2/4/20`) — so the audit also compared the 52 rows common to both:
there delivery agrees exactly, 2 hand and 50 torch in each. The hand deliveries that survive on the corrected
basis are `m3m2 (1,7,64)`, `w4 (2,5,32)`, `w4 (3,5,32)`; across the four day-1 hand deliveries, 2 beat torch
and 3 beat torch.compile. With n=4 this is a statement about the gate's firing rate, not about hand kernels
in general, and the row-population difference is stated here rather than averaged away.

**Result 2 — gate regret is zero everywhere, and that is the interesting number.** On all 56 corrected rows
the gate's regret against the corrected oracle `min(passing hand, torch)` is 0.0, including the 3 rows that
actually have a passing hand arm (audit `gate_regret_max_all_rows = 0.0`). A rule that fires on 3 of 56 rows
(4 on the day-1 basis) and otherwise returns the baseline cannot lose to the oracle, so "gate regret 0" is a
property of the oracle's composition — the oracle is torch on 53 of these 56 rows (m3m2 35, w4 8, a2 10) —
not evidence of selection skill. This is the F3 defect restated as arithmetic and it is why the selector is demoted to a
studied object in §6.

**Result 3 — the compile gap is a real per-row quantity even though delivery is not.** `d_i` is
compile minus delivered, normalized by the **oracle** time (the definition actually implemented in
`r42_analysis.py:92`; an earlier draft said "percent of compile", which is the other reading and is
reported below). Oracle-normalized: +11.87 pp (sd 29.25 pp, t 2.44, n=36), +12.08 pp (sd 23.24 pp,
t 1.64, n=10), +10.30 pp (sd 20.32 pp, t 1.60, n=10) by tag. Compile-normalized, the same rows give
+6.58 pp (sd 16.28), +8.17 pp (sd 14.13), +7.19 pp (sd 13.02) — the gap is smaller under the
denominator the earlier draft named, so both are stated and the denominator is named in every figure
(`results/s55_review_repair.json`). The paired denominator includes the 5
rows whose own `torch_cmp` instance fails the contract (4 m3m2, 1 w4; `f24_verify.f2`), and 10 of 56 rows
have compile faster than torch — both stated because either alone would flatter the gap. The honest reading:
torch.compile loses roughly a tenth of its runtime to this shape family on this device, the gate captures
none of that because it does not fire, and the w4/a2 tags are too small to carry a significance claim
(t 1.6 both).

**P2 row.** `{op_class: conv2d_3x3_s1p1_fp32, rule: gate(H≤14 ∧ C≤64 → imp_B32x32 first contract-passing
precision, else torch), domain_predicate: delivered arm must pass 1e-4 vs its own recorded reference;
H≤14 ∧ C≤64 for the hand branch, derived_coords: [bytes, total CTAs, waves], boundary_ref:
results/r1_conv_gated.jsonl + r42_analysis.json + f24_verify.json + s48_prose_audit.json, variance:
IQR of 12 reps per arm, d_i sd 20.3-29.3 pp oracle-normalized / 13.0-16.3 pp compile-normalized,
n_reps: 12, date: 2026-10-22/23}`

---

## 3.4 Chain order and anchor profile: which reference a pass is measured against is part of the claim

**Entry.** Same 56-row union; three anchor realizations R_def (row reference as recorded), R_ieee
(fp32-emulated accumulation), R_64 (fp64 anchor). CF1 asks whether permuting the precision chain changes
any delivery; CF2 asks whether a single tolerance band certifies the selector across anchors.

**Result 1 — chain order is inert.** 0 of 36 conv rows and 0 of 168 rider cells change delivery under
ieee/tf32 permutation (`cf43.cf1_chain_order`: order_dependent 0/36, 0/168; 1 fired variant, 35 fallback
torch on the conv rows). Permutation cannot move a delivery verdict on this population, so any observed
delivery change is anchor physics, not numerics ordering. That negative result is load-bearing: it removes
one whole class of explanation from §5.

**Result 2 — anchor choice is not inert, and the two halves of the published count are different claims.**
Enforcing admissibility on every arm including the baseline (`results/r45_rider_adm.json`) changes the
delivered arm on 52/56 rows going from R_def to R_64: 21 rows move baseline→hand, exactly the 21 the earlier
report published, and 31 rows move to no admissible delivery, which was not reported; 4 rows are unchanged and
zero rows go none→arm. The regret magnitudes are **not** bounded at a quarter of a percentage point — that
figure was a unit error in `r45_rider_adm.py` (fractional deltas stored under `paired_delta_pp_*`, signed
max), corrected in `results/s55_review_repair.json`: at the default realization the paired change is
+0.21 pp mean with a 2.44 pp worst row, and at ieee/fp64 it is −0.66/−4.43 pp mean with 25.5/41.2 pp worst
rows (n 56/32/25). So regret magnitudes are stable only at the realization the claim was measured at, while
delivery is not stable at any of them (arm disagreement 0/24/31
for def/ieee/64). Read together: the ranking survives the stricter convention, the delivery claim does not,
so the deliverable is a conditional certificate and never a ranking. The admissible pool is thin and sometimes
empty (oracle undefined 20/56 ieee, 4/56 64; no admissible delivery 24/56 and 31/56), median pool size 2/2/5 —
thinness is stated, not apologized for.

**Result 3 — the baseline is the arm that fails admissibility most often.** torch passes its own check on
56/56 rows under R_def but only 21/56 under R_ieee and 4/56 under R_64 (`r45.torch_pass_own_check`), and
against the fp64 anchor it fails on 52/56 with a bootstrap flip median of 1.0 (`f24_verify.f3`). A rule that
admits the baseline unconditionally while demanding candidates prove themselves is therefore asymmetric in
exactly the direction that inflates apparent wins; that asymmetry is what the anchor lattice in §2 is for,
and it is the reason §3.5 can be read as a claim about anchors rather than a claim about kernels.

**P2 row.** `{op_class: conv2d_3x3_s1p1_fp32 (union) + reduction rider, rule: any delivered arm must pass
its own anchor; anchor is declared per claim, domain_predicate: same 56-row union ∧ anchor ∈ {R_def, R_ieee,
R_64}, derived_coords: [anchor, tolerance bar, admissible-pool size], boundary_ref: results/cf43.json +
r45_rider_adm.json + f24_verify.json + s48_prose_audit.json, variance: paired deltas reported, n_reps: 12,
date: 2026-10-22/23}`

---

## 3.5 Anchor-profile necessity: 165 of 672 arm-anchor cells pass only against fp64

**Entry.** Same union, 672 arm-anchor cells (56 rows × 12 arms) classified by which anchors they pass. The
question CF2 asks is whether one tolerance band plus one anchor certifies the selector — the "band-global
tau" hypothesis inherited from the pre-reframe framing.

**What is tested.** The property at stake is a single per-arm threshold tau that would predict pass or fail at every anchor in the lattice. The anchors are {default, explicit-ieee, fp64}; the tolerance range is the benchmark contract at 1e-4 together with the §5 sweep of bars 1.1-1.8e-4.

**Result — across the profiles observed, no nontrivial band-global tau exists, and the pass structure is anchor-specific.** Anchor profiles are mixed
on 48/56 rows (0.857), flat on 4, nested on 4; exact ieee~64 agreement is 39.3% (`cf43.cf2_anchor_profile`,
`iee64_exact_agreement 0.3929`). Cell-level patterns over 672 cells (def, ieee, 64): pass-none 304, pass-64-only 165, pass-def-only 70,
pass-64+ieee 75, pass-def+ieee 31, pass-all-three 27. The 165 fp64-only cells are the
operative number: a quarter of all arm-anchor cells are admissible under one anchor and inadmissible under
the other two, so a single-anchor verdict turns on which anchor the harness happened to use — the
same mechanism that produced 169/360 = 46.94% reduction pass-flips across bars 1.1–1.8e-4 in §5, with the
conv "section-shrink" branch falsified there (`cf43.cf3_cross_family`). The sweep covers the bars and
profiles measured, not every coordinate: a tau outside them is not excluded, only one that is claimed to hold
across this lattice.

**Scope (P5).** The lattice is three anchors on one architecture; a fourth realization (or a vendor library
default that silently lands on tf32, as cudnn did on sm_120) would add cells, not remove them. The claim is
therefore "no nontrivial band-global tau certifies this selector on GB10", not "no such tau exists".

**P2 row.** `{op_class: conv2d_3x3_s1p1_fp32 (union), rule: per-anchor admissibility lattice, no global
tau, domain_predicate: 672 arm-anchor cells over {R_def,R_ieee,R_64}, derived_coords: [anchor, arm, pass
profile], boundary_ref: results/cf43.json + s48_prose_audit.json, variance: profile counts exact, n_reps:
12 per arm, date: 2026-10-22/23}`

---

# Section 4 prose — Conditional certificates (complete)

Every number regenerated by `lab/s50_prose_audit.py` → `results/s50_prose_audit.json` (19/19 checks, zero
unsupported). §4 states the paper's single contribution as a row-level certificate; §2.3 supplies its measured
argument and §4.1 supplies its form. The certificate is a reporting convention plus one measured admission
result (§4.6) — it is not a theorem, and §9.4 says so in the same words.

---

## 4.1 The certificate, stated so that a third party can evaluate it

A results row in this benchmark is a candidate kernel, a recorded reference, and a tolerance budget, scored by
an elementwise allclose. The published practice reports a speedup against that reference and treats a pass as
two-place. We propose the row carry a certificate with four fields, each of which is a measurement, not a
judgment:

1. **Reference realization** — which of {default, explicit-ieee, fp64-anchor} the row is scored against, plus
   the runtime flags in force (`cudnn.allow_tf32`, `matmul.allow_tf32`, `float32_precision`).
2. **Budget consumption** — the pair (rho_max, frac_over) at the row's shape (§2.3). These are
   **diagnostic**, not a substitute for the benchmark's own verdict, and the distinction is the load-bearing
   correction in this section. The benchmark's contract is a whole-tensor allclose against the recorded
   reference; that verdict is binary and is criterion (i). rho and frac_over measure a *different* comparison
   — the reference's distance from an fp64 anchor — and are criterion (ii). An explicitly relaxed application
   contract, if a paper wants one, is criterion (iii) and must be declared as an application requirement with
   its own threshold, not inferred from (ii). The three are reported separately because neither implies
   another: a reference 0.75e-4 from an exact anchor can pass (i) against a candidate 1.5e-4 that fails
   against the anchor, so frac_over = 0 does not license "no caveat needed." A scalar counterexample makes the separation concrete: anchor 0, reference 1.1e-4, candidate 2e-5, a = t = 1e-4 gives rho_r = 1.1 and rho_c = 0.2 while |r - c| = 9e-5 < a + t|c|, so frac_over = 1 and the candidate still passes both (i) and (ii). Repeating those values across a tensor gives a reference whose bulk fraction is one and a candidate that is admissible, which is why a reference statistic alone cannot decide admission. The earlier draft collapsed (i)
   and (ii) into one admission predicate, which is the defect this revision repairs.
3. **Admissible delivery set** — the arms that pass the contract at *this* realization, which for most rows is
   smaller than the set the rule selects.
4. **Regret basis** — the regret number and whether it is a lower bound, because a chosen arm that fails the
   contract cannot contribute a real gain.

The point of the form is that field 3 is the one the published tables omit, and it is the one that changes
conclusions.

## 4.2 Admissibility on every arm, including the baseline: the numbers

Under an enforced admission rule, with the reference realization as the axis (`results/r45_rider_adm.json`):

- The **baseline torch arm passes its own check** on 56/56 rows at default precision, **21/56** under ieee,
  and **4/56** against the fp64 anchor. A rule that admits the baseline unconditionally while demanding the
  candidate prove itself is therefore not symmetric, and on two of three realizations it is admitting an arm
  that fails.
- **Regret magnitudes survive the admission convention only at the default realization.** Paired changes
  recomputed in percentage points with max|·| (`results/s55_review_repair.json`; the published fields held
  fractional deltas under `paired_delta_pp_*` and a signed max, so "≤ 0.025 pp" was a unit error): def
  +0.21 pp mean / 2.44 pp worst row (n=56), ieee −0.66 / 25.46 (n=32), 64 −4.43 / 41.20 (n=25). The
  *ranking* of arms is unchanged at every realization — that part of the claim stands — but the magnitude
  bound does not: at ieee and fp64 a single row can move regret by tens of percentage points.
- **Delivery claims do not survive it.** Arm disagreement A2-vs-A1 is 0/24/31 (def/ieee/64); there is **no
  admissible delivery** on 24/56 rows (ieee) and 31/56 (64); and the admissible pool is empty — oracle
  undefined — on 20/56 (ieee) and 4/56 (64). These are the rows where the question "which arm wins" has no
  answer at that realization.
- The def→64 delivery-status change count is **52**, decomposing exactly into **21 arm→arm + 31 arm→none +
  0 none→arm**. The 21 matches our published count digit-for-digit; the 31 is the half we never reported, and
  it is delivery *loss* under enforced admission, not a change of winner. This is the F3 defect restated as
  arithmetic: our published "delivered arm changes" number was correct and incomplete.
- The certificate is **thin**: admissible-pool median size is 2/2/5 (def/ieee/64) with minimum 0. Said plainly
  because a certificate that is empty on a fifth of rows is a finding about the benchmark, not a defect in the
  certificate.

## 4.3 The one-sided screen, and the failed generalization that bounds it

A cushion screen asked whether a cheap pre-run statistic could predict which rows flip verdict under a
tolerance change (`lab/cushion_screen_prereg.md`, thresholds frozen pre-run; `results/cushion_screen.json`).
On the training set (n=360, 169 flips) the statistic reached AUC 0.743 with c* = 0.4578 and
P(flip | x ≤ c) = 0.0. On the rider set (n=560, 240 flips) it reached **AUC 0.121** — a failure, and the
pre-registered fail branch was taken without retry.

The consequence is a **one-sided safe region only**: when the statistic is below c*, the row does not flip
(0/10 rider rows below c* flipped); when it is above c*, nothing is claimed. The safe region is an observation, not a guarantee: zero flips in ten designed rows leaves a one-sided 95% upper bound of 0.259 on the flip probability under an independent-binomial reading (Clopper–Pearson), and the rider rows are designed rather than drawn from the deployment distribution, so the bound is looser still. There is no global ranking, and
no threshold that separates flippers from non-flippers on unseen rows. This is the third attempt in this
program to scalarize robustness into one number, and it failed the same way the other two did — by asking the
candidate to explain a property of the reference. §2.3's measurement asks the reference directly, which is why
it produced a two-class decomposition instead of a failed AUC.

## 4.4 What the certificate changes, and what it does not

**Changes.** Three quantities are kept apart here, because an earlier draft conflated them. `frac_over` is an
exceedance fraction — the share of the reference's output elements whose budget ratio is above 1 — not a
magnitude. The magnitude is the max budget ratio, which on TF32 conv rows sits in the hundreds (94.1-197.3 on
§6's conv rows, 429.4 on Table 1's channels-last cell). The candidate verdict is the benchmark's own
whole-tensor allclose against the recorded reference. At a row with frac_over 0.77 (any TF32 conv route) about
77% of the reference's elements are outside the budget and its worst element is hundreds of budgets away, so
the denominator of a speedup ratio is a reference that is itself far from an exact anchor — while the
remaining 23% of elements are inside, which is why such a row can still be evaluated at all. That is a
statement about the reference's accuracy, not a verdict on either arm: a candidate identical to that reference
passes. At a winograd row with frac_over 0.005 the ratio stands as measured, and the paper states that 0.5% of
reference elements are the ones the reference itself misses. On the reduction family, where the certificate is
clean at default precision (baseline 56/56), the published rankings stand unchanged — the certificate costs
nothing where it is not needed, which is the test of whether it is a ritual.

**Does not change.** The certificate does not tell you which kernel is faster. It tells you whether the
comparison was admissible, which is prior to the question. That is the deliberate demotion: §6 treats the
selector as a studied object precisely because a selector over inadmissible arms is a selector over noise.

"Targets and conventions." Three comparisons are kept separate and no threshold is implied by any single
statistic: (i) benchmark agreement — the row's own whole-tensor verdict against its recorded reference
(binary, at the recorded realization, and never inferred from frac_over); (ii) anchor accuracy — the
reference's distance from an fp64 anchor, reported as (rho_max, frac_over), diagnostic only; (iii) a
declared relaxed application contract, whose candidate-level threshold is stated by the applicant. The 0.02/0.5
frac_over lines are optional reporting conventions (tail-conditional / bulk-exceedance), not admission
criteria: frac_over = 0 means the reference is indistinguishable from an exact anchor at the budget, 0 <
frac_over < 0.02 means a tail of rare elements is outside the budget, and frac_over > 0.5 means the bulk of the
reference's output is outside it, so any ratio quoted against that reference has a denominator whose majority
is already outside the contract. The exceedance fraction is not a magnitude; the magnitude is the max budget
ratio, reported alongside it. What none of these decides is whether the candidate agrees with the reference,
which is (i), measured per row on the candidate. Bulk classification therefore predicts reference accuracy,
not candidate admission. Admissions claims carry the per-row candidate-versus-reference verdict
(results/r1_conv_gated.jsonl, results/w4_heldout.json.jsonl) together with the reference's (rho_max,
frac_over), and no speedup ratio is quoted against a row whose reference consumes bulk budget.

**P2 row.**
`{op_class: all_benchmark_rows, rule: every results row carries {reference_realization, rho_max, frac_over,
admissible_delivery_set, regret_basis}; a delivery claim requires the candidate to pass the benchmark's own
whole-tensor check against the recorded reference — the (rho_max, frac_over) pair is a diagnostic on the
reference and cannot substitute for that check, as in §4.1,
domain_predicate: certificate defined for every row; delivery claim defined iff candidate-vs-reference allclose
passes at 1e-4 (binary, whole-tensor); a relaxed contract, if declared, states its own candidate-level
threshold and justification rather than inheriting frac_over,
derived_coords: frac_over, rho_max, admissible_pool_size, boundary_ref: results/r45_rider_adm.json,
results/cushion_screen.json, results/a7_kernelclass.json, variance: regret bounds reported as paired
differences with n; AUC reported with its rider transfer, n_reps: 1 per row (deterministic records),
date: 2026-10-25}`

## 4.5 Is the certificate a surface or a lookup table? (A8, added tick #51)

The objection that decides whether §4 is a contribution or a ritual is whether (rho_max, frac_over) can be
predicted for an unmeasured shape. We ran that test as a preregistered compression test
(`lab/a8_compress_prereg.md` @ c56c0a0, frozen before the run; 48 rows over conv C{16,64,256} × four
dispatch classes × H{7,13,21} and matmul M{256,1024,4096} × K{128..8192}; artifacts
`results/a8_compress_v2.json`, `results/a8_analysis.json`, `results/a8b_analysis.json`).

The answer splits by field, and the split is the finding:

- **rho_max compresses in rank, not in magnitude.** Out-of-fold Spearman against measured log rho is 0.986
  with the engine class supplied as one categorical coordinate, and 0.833 from derived geometry alone
  (log k_eff, log n_elem, log C, log H) with no class at all. Rank is not calibration: the geometry-only
  model's median multiplicative prediction error is **6.84×** and its worst row is 156.7× off, while the
  corrected class+derived model — the one the 0.986 belongs to — gives median 1.251× and worst 2.409×, both
  refitted on `results/a8_compress_v2.json` and recomputed in `results/s55_review_repair.json`. A third pair
  (2.09×/440×) belongs to a superseded classification and is quoted only as that; a rank statistic from one
  model cannot be calibrated by another's residuals, so the numbers are reported per model rather than merged.
  The field is a surface for *ordering* and a lookup for *value*.
- **Scope of the frac_over negative: it is a geometry result, not a verdict on the coordinate.** The
  compression test varied shape and engine class at a *fixed input distribution*, so "frac_over does not
  compress without the class" is a statement about the geometry axis. It says nothing about the input
  distribution axis, where a separate measurement (§2.3, `results/a11_layernorm_reference_dist.json`) finds
  reference consumption rising near-linearly in row conditioning from rho 0.011 at kappa 1.73 to 2.529 at
  kappa 1000. So frac_over is not uncompressible in general; it is uncompressible *from geometry alone*.
- **frac_over does not compress without the class, and it is not admission.** Bulk-failure classification
  (frac_over > 0.5) is 100% out-of-fold when the class is supplied and 79% from geometry alone — and the 21%
  that fails is exactly the dispatched rows. frac_over is the reference-accuracy diagnostic that admission is
  conditioned on, not a candidate-level admission test (§4.1); the candidate-level test is measured in §4.6
  and returns a different, stronger answer.
- **The class itself is barely predictable.** A leave-one-shape-out nearest-centroid classifier over the four
  derived coordinates (log k_eff, log n_elem, log C, log H) reaches 0.604 against a 0.5625 majority baseline
  (TF32) on the 48-shape lattice; the classifier, its features, its folds and its per-row predictions are in
  `results/a8b_analysis.json` (`class_predictability`, `class_preds`). Deployment consequence, stated plainly: the certificate is
  not free. It costs one profiler pass per shape family to learn the class, and that cost belongs in the
  row rather than in a footnote. Scope of that inference, since it is easy to overread: a nearest-centroid
  failure does not establish that engine class is unpredictable *in principle* — only that these four
  coordinates do not predict it. A continuous description the classifier cannot see remains possible, and a categorical output can arise from a threshold on continuous inputs, which a nearest-centroid classifier cannot represent; the tuple test of §2.5 narrows the threshold claim to the coordinates it varied — and withdraws the stronger reading, as §2.5 states — without establishing unpredictability in any coordinate it did not vary.

**Decision rule (declared).** The compression test was pre-registered at c56c0a0 with two
questions and a frozen classifier: does rho_max compress in derived coordinates, and does
frac_over predict without the class?  The strict reading — COMPRESSION_PARTIAL — is that
magnitude compresses (LOO Spearman 0.986 with the class, 0.833 from geometry alone) while
frac_over does not (bulk 79% vs 100% out-of-fold without the class).  The continuous
reading (COMPRESSION_SUPPORTED_CONTINUOUS) is reported as measured, never as a pass: its own
prediction fails under the strict reading, and the manuscript describes it as measured,
not as shipped.  Both readings are reported; neither is hidden.

The honest summary for §4: admission is conditional on a measured categorical coordinate whose own
predictability is 0.60, and the magnitude field is predictable at 0.83 without it. A third party can use
the certificate to *evaluate* a published row without trusting us, and — §4.6 — can predict a candidate's
*admission* on an unprofiled shape from declared features at AUC 0.9747 over 672 arm-checks, matching a
two-line arm-class baseline (§4.6); what they cannot yet predict is the operating threshold inside a class,
which stays a measured per-arm quantity. That 0.9747 target is candidate admission, not the engine class: the
engine-class predictability is the separate 0.604 result above, on a different population, feature set and
label.

One retraction belongs here rather than in §2. A7 stated that 3×3 stride-1 conv routes to the winograd
engine. On this wider grid it does so only in a corner: C≥64 with small output extent (H7 at both C64 and
C256, H13 at C64), while C16 at every H and C256 at H13/H21 route to the TF32 tensorop engine. The
dispatch boundary sits between H13 and H21 at C64 and between H7 and H13 at C256, and one step across it
moves rho by 20-38×. A7's sentence was scoped to H=5 and is corrected here; the two-class decomposition
survives, but the class is a dispatch decision over (C, output extent), not a function of the conv
parameters. This is the fourth retraction recorded in this program and the second that is mine rather than
one found in review.

## 4.5b The certificate's validity boundary in the |A|max coordinate (s91, 2026-11-12)

s90 left the scale coordinate as a two-point comparison (benchmark-normalized weights vs raw randn), so the
certificate had a scope but no boundary. s91 turns it into a boundary and locates it. Prereg `e390322` was
committed before the run; one declared post-hoc amendment (`lab/s91b_extension.py`, grid floor) extends the sweep
downward because the frozen grid's lowest point sat above one tuple's strict-gate crossing — a grid-layout defect,
not an outcome-driven choice. Artifacts: `results/s91_scale_boundary.jsonl` (62 rows, all ok),
`results/s91_scale_boundary_summary.json`, `results/s91b_extension.jsonl`, `results/s91c_t2_cross_summary.json`,
`results/s91_analysis.json`.

Two fixed conv tuples from s90's population (T1: 3x3 s1 151x151 C64->64, 2.92M output elements; T2: 1x1 211x211
C192->160, 14.25M elements; 4.88x element-count difference), benchmark-realistic weight normalization multiplied by
a swept scale g in {0.0625..64}, same seed and predicate as s90. Instrument: tie-out to s90's norm-arm rho at g=1
within 1.8e-4 and 2.7e-4 relative; A-arm repeat bit-identical on 62/62 rows; no kill clause fired.

- **Monotone, near-linear.** rho grows with g at log-log slope 0.965 (T1) and 0.948 (T2), maximum log residual
  4.5% / 4.1%, zero monotonicity violations at the frozen 0.90 rule. Bisection is therefore admissible, and the
  four crossings below are measured points inside a final bracket, not interpolations.
- **The boundary is a surface across tuples at a fixed gate.** Crossing rho=1 at the strict 1e-4 gate:
  T1 g=0.0639, |A|max 0.308, u=0.678; T2 g=0.0599, |A|max 0.314, u=0.690 — a cross-tuple ratio of **1.017**. At
  the reduced-precision 1e-2 gate: T1 g=8.354, |A|max 40.33, u=0.887; T2 g=7.336, |A|max 38.38, u=0.844 — ratio **1.051**.
  A 4.88x difference in element count moves the crossing by 1.7% and 5.1%, so the boundary is not an
  element-count extremum artifact; it collapses in the coordinate u = 2.2e-4·|A|max/atol.
- **It does not collapse across gates.** Per-tuple cross-gate ratio is 1.308 (T1) and 1.224 (T2): u* is 0.68-0.69
  at 1e-4 and 0.84-0.89 at 1e-2, i.e. tolerance enters as a 22-31% shift of the coordinate rather than as a new
  shape term. Governing verdict per the prereg's natural per-tuple reading is **BRANCH_GATE_ONLY**; the frozen
  summary printed BRANCH_COLLAPSE_ATOL through a min/max pairing across gates, and that coding slip is recorded
  here rather than repaired by changing a threshold. The declared atol-floor predictor (u=1) survives as an upper
  bound and over-predicts the crossing by 12-47%.
- **The declared mechanism is falsified.** s90's descriptive claim was that the worst-ratio element sits at a
  near-zero output where the budget is atol alone. Measured at the four crossings, |x|/atol at the argmax element
  is 5.6, 17.2, 6.9 and 1.3, and the relative error there is 16.5%, 5.8%, 15.4% and 74.7% — the worst element is a
  *cancelled* output, small relative to the accumulation-term scale, not a near-zero one. The coordinate survives;
  the mechanism sentence attached to it does not.
- **Class and population.** The tf32-off arm stays clean at every crossing scale (rho 8.4e-4 to 3.2e-3), and every
  crossing tuple labels TF32_TENSOROP, so the boundary is TF32-class. frac_over is exactly 0.0 at all four
  crossings: at the extremum boundary not one element is over budget yet. On the strict gate frac_over first
  reaches 0.01 at g=0.25 and 0.5 at g=1.0; on the reduced-precision gate it stays below 0.01 even at g=64 (|A|max 309). The
  operative predicate is allclose, which fails a tensor on any single element, so the extremum boundary is the
  one that governs admission while the population fraction describes usability.

Reconciliation of s90's two arms, without a shape term: benchmark-normalized weights put |A|max at 4.8-5.2, which
is 7.7-8.4x below the shipped-gate boundary (38-40); raw randn weights put |A|max at 70-330, which is 1.8-8.2x
above it. That is the 0/24 vs 11/24 split s90 measured, now with a crossing rather than an observation. Validity
domain statement: on GB10 sm_120 with a default cudnn-TF32 conv reference, an exact candidate fails the shipped
1e-2 allclose iff |A|max exceeds ~38-40 (u*=0.84-0.89), and fails the strict 1e-4 gate iff |A|max exceeds ~0.31
(u*=0.68-0.69); both bounds are measured on two tuples 4.88x apart in element count and are scoped to conv/convT
at these shapes, one draw per point.

## 4.5c The population boundary is a plateau, and it is a separate surface from admission (s92, 2026-11-13)

s91 left the "which statistic" statement one-sided: the extremum boundary was measured, but frac_over was still
below 0.01 at the top of its sweep, so the fraction that says how much of the output is unusable had no boundary.
s92 extends the same sweep upward on the same two tuples and bisects the scale at which frac_over crosses 0.01.
Prereg committed before the run (`lab/s92_frac_boundary.py`, sha 2a4b06e1c5aa); the harness is s91's, imported
verbatim, so the tie-out is bit-level. 22 grid rows, all ok; tie-out to s91's g=64 values within 5.6e-6 and 6.5e-6
relative on rho and 1.5e-8 / 2.1e-7 absolute on frac_over; A-arm repeat bit-identical 22/22; frac_over monotone in
g with zero violations. Artifacts: `results/s92_frac_boundary.jsonl`, `results/s92_frac_boundary_summary.json`,
`results/s92_analysis.json`, `results/s92b_mechanism.json`.

- **The 1% population boundary is measured and it collapses across tuples.** frac_over reaches 0.01 at T1 g=76.91
  (|A|max 371.3, u=8.17) and T2 g=79.38 (|A|max 415.3, u=9.14): cross-tuple ratio 1.032 in g and 1.119 in u across
  the same 4.88x element-count difference. The frozen summary took its FRAC_BOUNDARY_PARTIAL branch (the 0.5 level
  was never reached), so the collapse clause was not evaluated by the frozen code; `s92_analysis.py` computes it
  from the committed rows and labels it post-hoc. Within the prereg's 25% bar it collapses, and the coordinate is
  statistic-specific: u*≈8-9 for the 1% population boundary against u*≈0.84-0.89 for the extremum boundary.
- **The population boundary is a plateau, not a crossing at 0.5.** frac_over rises from 0.0087 at g=64 to 0.0184 at
  g=4096 (|A|max 19,775) and 0.0183 at 21,431; the last 4x in g contributes 6.1% / 6.0% of the total rise, and rho
  in the same interval grows from 7.6 to 327 (log-log slope 0.904 / 0.924). So the extremum diverges while the
  fraction saturates: the 0.5 level does not exist in range, and the prereg's implicit expectation that frac_over
  would climb toward 1 was falsified by its own grid.
- **Mechanism measured, not asserted.** At g=4096 the evaluator predicate and a pure-relative predicate (atol=0)
  give the same failing fraction (0.01842 vs 0.01861 on T1; 0.01831 vs 0.01851 on T2), so at this scale atol is
  irrelevant and the plateau is exactly the reference's relative-error tail: P(rel_err > rtol=1e-2) = 1.83-1.84%,
  with rel_err p50 2.9e-4 (consistent with s38's 2.2e-4 constant), p99 1.86e-2, p99.9 0.184. The extremum comes
  from a different subpopulation: the argmax element has |x| = 1.15e-3 / 1.25e-3 against a median |x| of 2,744 /
  2,720, i.e. 4.2e-7 / 4.6e-7 of the median — catastrophic cancellation, with absolute error ~1.15 / 0.66, the
  accumulation-term scale. That is why rho grows without bound while the bulk fraction converges.
- **Class control holds.** The tf32-off arm has frac_over exactly 0.0 and rho ≤0.012 at both crossings, and both
  crossing tuples label TF32_TENSOROP, so the population boundary is TF32-class like the extremum one.

Validity-domain update: at the reduced-precision 1e-2 gate, on GB10 sm_120 with a default cudnn-TF32 conv reference, an exact
candidate fails allclose once |A|max exceeds ~38-40 (u*≈0.87), and the reference's failing fraction first exceeds
1% once |A|max exceeds ~371-415 (u*≈9); above that the fraction converges to ~1.85% and never reaches half the
output, so admission and usability are separate surfaces with separate coordinates. Scoped to conv/convT at these
shapes, one draw per point, two tuples.

## 4.5d The plateau's domain: a scale-invariant, shape-independent relative-error tail (s93, 2026-11-13)

s92 measured the plateau at one scale point per tuple, which cannot separate "the predicate is relative here"
from "the relative tail is scale-invariant". s93 tests that directly, two decades above the measurement and one
decade below. Prereg `8dfa114` frozen before the run (a mechanical import-path fix, `454b5d7`, was committed before
any row existed and changed no substance); artifacts `results/s93_plateau_domain.jsonl` (10/10 ok),
`results/s93_plateau_domain_summary.json`, and the post-hoc mechanism probe `results/s93b_threshold_model.jsonl`
(8/8 ok) with `results/s93b_threshold_model_summary.json`. Controls: tie-out to s92's g=4096 rows within 1e-7
absolute on frac_over and 1.3e-6 relative on rho; A-arm repeat bit-identical 10/10; no kill clause fired
(K_FRAC_DECADE, K_TAIL_INVARIANT, K_B_FIRES all clean).

- **The relative-error distribution is exactly scale-invariant under power-of-two rescaling.** At g=16, 1024 and
  4096 the quantiles are bit-identical to the last digit: p50 2.9243e-4, p99 1.862e-2, p99.9 0.1842 on T1, and
  2.9190e-4 / 1.8524e-2 / 0.1843 on T2. That is arithmetic, not coincidence: multiplying a fp32 tensor by 2^k is
  exponent-exact, so a TF32 accumulation's relative error cannot change. At g=1e5 (not a power of two) the same
  quantiles move by 0.02% (p50 2.9259e-4, p99 1.8616e-2), consistent with weight rounding at the rescale.
- **The plateau is a measured constant and it is shape-independent within the class.** At g=1e5 frac_over is
  0.018567 (T1, 2.92M elements), 0.018492 (T2, 14.25M) and 0.018663 on a FRESH third tuple (T3: 3x3 s1 128x128
  C64->64, 1.05M elements) — a cross-tuple ratio of **1.009** over a 13.6x element-count spread, two kernel sizes
  and two output extents. All three label TF32_TENSOROP. The constant is therefore the TF32 reference's tail
  probability P(rel_err > 1e-2) = **1.85-1.87%**, not a per-shape number.
- **Below the plateau there is a measured regime, and it is the atol term doing the work.** At g=16 (|A|max
  77-84) frac_over collapses to 2.71e-4 / 2.75e-4 while the pure-relative fraction stays at 1.861% / 1.851%: 98.5%
  of the tail is absorbed by the absolute floor. The absorbed mass is 1.83e-2 at g=16, 7.9e-4 at g=1024 and
  1.1e-5 at g=1e5, i.e. it decays as the budget's atol share decays.
- **The mechanism is reconstructed exactly, not fitted.** s93b (post-hoc, declared after s93's numbers) recomputes
  the evaluator predicate as P(rel > rtol + atol/|X_e|) from the measured per-element |X_e|: agreement is **0.0
  absolute on 8/8 points** (verdict MODEL_EXACT), with the threshold at the median |X| measured at 0.010933 for
  g=16, 0.010015 for g=1024 and 0.010000 for g=1e5. The model carries no free parameter, so its value is the
  decomposition it licenses — how much of the tail the absolute floor hides at each scale — rather than a new
  discovery. What it rules out is the alternative reading that the plateau is a fitted saturation.
- **Class control.** The tf32-off arm's frac_over is ≤7.3e-5 at every point (rho ≤14.7), so the constant belongs
  to the TF32 engine class, not to conv arithmetic as such.

Validity-domain statement, replacing s92's point estimate: at the reduced-precision 1e-2 gate on GB10 sm_120 with a default
cudnn-TF32 conv reference, the population statistic has a measured ceiling of 1.85-1.87% of outputs for any scale
where the absolute floor is negligible (|A|max ≳ 2e4, u ≳ 4e2), approached from below (1.78% at |A|max 4.9e3);
below |A|max ≈ 80 the same reference fails only 0.03% of elements because atol raises the effective relative
threshold to ~0.011. So the two statistics now have two measured domains rather than one measured point: admission
is governed by the extremum at u*≈0.87, usability by a shape-independent tail constant that the gate's own
absolute floor can suppress by a factor of 70 at small scales. Scoped to conv/convT, three tuples, one draw per
point, GB10 only.

## 4.5e The reference-induced share outside conv is not a family constant, and the depth law does not survive as a power law (s94, 2026-11-13)

Two debts are closed here. The first is the decomposition that had been deferred four ticks: whether the 0.9985
reference-induced share measured on the TF32 conv population (s84/s87) transfers to a family whose reference error
is driven by accumulation depth rather than by an engine-class constant. The second is whether that depth can be
written as a law, `eps(K)`, which is what would turn s91's class constant into a coordinate rather than a label.

Population declared by rule before the run from A6b/A6d/A6f, not selected by this run's outcome: fp32 matmul at the
benchmark's own flags (matmul tf32 off, precision highest), M=N=1024 with K in {1024, 2048, 4096, 8192}, plus a fresh
geometry M=N=512 at K=8192. Prereg frozen pre-run (`lab/s94_nonconv_decomp.py` docstring, committed before execution);
artifacts `results/s94_nonconv_decomp.jsonl` (5/5 ok), `results/s94_nonconv_decomp_summary.json`, and the post-hoc
`results/s94_analysis.json`. Instrument controls: A-arm repeat bit-identical 5/5, fp64-anchor repeat bit-identical 5/5,
no kill fired.

- **The compile candidate is bit-identical to the reference on this family (5/5).** That is the reason s73's design
  could not decompose anything here: Inductor emits the same cuBLAS call, so |C−A| = 0. The decomposition is carried
  instead by a chunked-accumulation candidate (K split into eight contiguous chunks, each a fp32 matmul, summed in
  fp32 in fixed order), declared in the prereg as a different accumulation tree and the hand-kernel analog.
- **The reference's extremum crosses the 1e-4 budget between K=2048 and K=4096.** rho_ref is 0.580 at K=1024, 0.559
  at 2048, 1.235 at 4096 and 2.449 at 8192, so the crossing is bracketed by the grid and lands in the same interval
  as A6d's bisected 3608/3632 on a different draw. The fresh geometry gives 1.652 at K=8192 (M=N=512), so the
  geometry term reproduces in direction (ratio 0.67 against the 1024-wide tuple) and the depth effect is not an
  artifact of one output extent.
- **The share does not transfer: it is 0.56, not 0.9985.** Across the three tuples with failures the decomposition
  is 300 failing elements, 168 reference-induced and 132 candidate-induced (pooled share 0.560), per-tuple 0.600 /
  0.562 / 0.541 (spread 0.059). Verdict REF_SHARE_PARTIAL. The conv constant is therefore a statement about a
  population in which the reference carries a coarse engine, not a property of reference-versus-candidate
  comparison as such. §4.5f shows this point estimate is one draw of a distribution: across sixteen fresh draws at
  K≥4096 the share spans 0.25-0.75 (mean 0.502, sd 0.134), so the partial share is quoted with its draw spread.
- **What sets the share is which arm carries the coarse engine.** The tf32-on candidate arm fails 3.50M elements at
  1e-4 with a reference-induced share of 7.0e-5, i.e. essentially all of its failure is its own. So the three
  measured cases line up as a carrier rule: reference carries TF32 → 0.9985 (conv, s84/s87); both arms fp32 with
  comparable error → 0.56 (this run); candidate carries TF32 → ~0 (this run).
- **Mechanism candidate, not a law.** The two fp32 arms have comparable extremum error (rho_cand/rho_ref 1.009 /
  1.108 / 0.956 / 0.986 / 1.149), so a crude equal-carrier model rho_cand/(rho_cand+rho_ref) predicts 0.489 / 0.496
  / 0.535 against the measured 0.600 / 0.562 / 0.541 — max deviation 0.111, i.e. the right order and the right
  insensitivity to K, but not exact. It is recorded as a mechanism candidate because it survives its own comparison
  without a fitted parameter.
- **The depth law is intermediate, not a power law.** The log-log fit of rho_ref against K over the four fixed-geometry
  points gives slope 0.738 with a maximum log residual of 0.32, and it is not even monotone at the bottom: 0.580 →
  0.559 is a −3.7% step from K=1024 to 2048, while the segment slopes are −0.054 (1024→2048), 1.144 (2048→4096) and
  0.988 (4096→8192). Verdict DEPTH_LAW_INTERMEDIATE. So the reflection's proposed replacement of a class constant by
  `eps(K)` is NOT established: the crossing location replicates, the exponent does not. What the data support is a
  piecewise statement (a noise-floor regime below K≈2048, then a near-linear rise above it), which is what §2.4
  carries rather than a single exponent. **§4.5f resolves both halves of this reading on eight fresh draws:** the
  −3.7% step appears in 1 of 8 draws and is retired as draw noise, while the per-draw exponent is stable at
  0.771 ± 0.081 and the amplitude is not.

Validity-domain statement: at the strict 1e-4 gate on GB10 sm_120, a default fp32 matmul reference exceeds the budget
at K ≥ ~3.6k (measured crossing bracketed 2048 < K < 4096, replicating A6d), and a candidate failure in that regime is
roughly half reference-induced — the split is set by which arm carries the coarse engine (measured 0.9985 / 0.56 / ~0
for reference-carried, equal-carried and candidate-carried cases). Scoped to matmul, five tuples, one draw per tuple,
fp32 only; the depth exponent is not established. §4.5f replaces the one-draw readings with eight-draw distributions
and retires the low-K floor.

## 4.5f A draw-repeat refutes the low-depth floor and shows the amplitude is not draw-stable (s95, 2026-11-13)

s94 rested on one draw per tuple, so its non-monotone step and its share point estimate were single samples. s95
repeats the fixed-geometry measurement with eight independent draws at each of K=1024/2048/4096/8192 at M=N=1024
(prereg `80a91f6` frozen pre-run; artifacts `results/s95_draw_repeat.jsonl`, 33/33 rows ok including the instrument
repeat, and `results/s95_analysis.json`). The tick's reflection named a bold conjecture before the run — that the
low-K behaviour is a real two-regime floor set by the reference's per-element rounding — and coded the branch in
advance: FLOOR_REAL only if the K=1024→2048 decrease reproduced in at least 7 of 8 draws and exceeded twice the
pooled draw standard deviation.

- **The floor conjecture is refuted.** The decrease appears in 1 of 8 draws. The means run 0.504 at K=1024 → 0.626 at
  K=2048, a 24% increase at 1.83 pooled sd. Branch FLOOR_NOISE. s94's −3.7% step was one draw landing low at K=1024,
  so the piecewise floor reading is retired rather than carried.
- **The exponent is draw-stable; the amplitude is not.** Per-draw log-log slopes over the four K values are
  0.692-0.900 (mean 0.771, sd 0.081), tighter than the 0.32 log residual of s94's single pooled fit. At fixed K,
  however, rho_ref spans 1.39x at K=1024 (0.452-0.627), 1.37x at 2048, 1.20x at 4096 and 1.53x at 8192, with CV
  12.7 / 11.1 / 6.6 / 14.3%, so the prereg's stability kill fires above 10% and no exponent claim is issued this
  tick. What the data support is a scaling law with a draw-dependent amplitude, `eps(K) = c(draw)·K^0.77`, and a
  per-tuple rho_ref is a sample from that distribution rather than a property of the tuple.
- **The reference is clean at the reduced-precision gate on this family at every draw.** frac_over_ref at 1e-2 is exactly 0.0
  on all 32 rows; at the strict gate it is 0.0 at K≤2048, 3.6e-6 at 4096 and 1.9e-4 at 8192. The matmul reference's
  strict-gate exceedance is confined to K≥4096 and is three to four orders of magnitude below conv's 1.85% tail, so
  the conv tail constant is not a general reference property.
- **The share is draw-dependent, not a constant.** Sixteen rows at K≥4096, where the chunked candidate actually
  fails, give share 0.25-0.75 (mean 0.502, sd 0.134) → SHARE_UNSTABLE, since s94's 0.560 differs from the mean by
  0.058 against the prereg's 0.05 bar. s94's per-tuple 0.600/0.562/0.541 all lie inside that distribution, so the
  partial share ships as a distribution with its spread. At K≤2048 the chunked candidate does not exceed at all
  (rho_cand < 1), so the share has no support there.

Validity-domain statement: on GB10 sm_120, fp32 matmul at M=N=1024 with the benchmark's own flags, the reference's
extremum is a draw-distributed quantity whose log-log depth slope is stable across draws (0.77 ± 0.08) while its
amplitude varies up to 1.53x at fixed K, and the reference is clean at the reduced-precision 1e-2 gate on every draw. Scoped to
matmul, one geometry, fp32, eight draws per K; eight draws resolve a 3.7% effect but do not characterize the tail.

## 4.5g The amplitude has no input driver, no engine driver, and no location driver: it is a rounding-magnitude lottery (s96/s96b, 2026-11-13)

§4.5f left the amplitude unexplained: at fixed geometry rho_ref varied up to 1.53x across draws and no recorded
covariate tracked it. s96 tests four named explanations at one geometry — M=N=1024, K=4096 — with 32 independent
draws, the benchmark's fp32 flags, spectral covariates of both operands, an engine-identity profiler pass on a
declared subset of eight draws, and a tail-quantile ladder (prereg `cb23e44` frozen pre-run; artifacts
`results/s96_amplitude_mechanism.jsonl` 33/33 rows ok including the instrument repeat, `results/s96_analysis.json`).

- **No predeclared covariate predicts the amplitude.** rho_ref spans 1.046-1.474 (1.41x, mean 1.226, CV 9.04%).
  sigma_max(a) spans 95.40-96.27 (CV 0.20%), the condition proxy sigma_max/sigma_min spans 2.951-3.014 (CV 0.51%),
  median |X| has CV 0.125% and max |X| CV 4.4%. Spearman against rho_ref: −0.192 (sigma_max(a)), −0.126 (kappa),
  −0.008 (median |X|), −0.217 (max |X|), −0.005 (max absolute error), +0.050 (extremum cancellation depth). Every
  predeclared arm is below the 0.40 bar, so the coded verdict is AMPLITUDE_LOTTERY: no predictor ships and the
  column carries the measured spread.
- **The predictor arms had almost no leverage, and that is a design fact worth stating.** Gaussian draws put
  sigma_max(a) inside 0.2% by the Marchenko-Pastur law, so the spectral hypothesis is not falsified in general — it
  is untested where conditioning actually varies. sigma_max(b) was recorded but not a predeclared verdict arm and
  returns −0.558; at 0.22% predictor variance that is a candidate for a designed-conditioning test, not a finding.
- **The engine is not the source.** Eight profiled draws plus the instrument repeat all show one kernel set,
  `cutlass_80_simt_sgemm_256x128_8x4_nn_align1` (plus a device memset), so ENGINE_STABLE and the engine-lottery
  explanation is rejected: the reference realization is reproducible at fixed shape.
- **The bulk tail is nearly stable while the maximum is not.** CV across the ladder is 0.75% at p99, 1.11% at
  p99.9, 2.02% at p99.99, 3.15% at p99.999, against 9.04% for the maximum itself (ratio 0.223 at p99.99). The prereg's
  tail clause required CV(rho_ref) > 0.10 and measured 0.0904, so it fires TAIL_INDETERMINATE verbatim; the ladder's
  monotone rise with tail depth is the shape extreme-value sampling predicts, and it is reported as such rather than
  promoted to a mechanism.

**s96b, declared post-hoc, locates the variance inside the ratio.** s96 recorded the argmax of the absolute error,
which is a different element from the argmax of the evaluator ratio. s96b re-runs the 32 draws and records the
ratio-argmax element (`results/s96b_ratio_argmax.jsonl`, 32/32 ok): |X| at that element spans 5.9e-4 to 0.41, i.e.
cancellation depth 1.4e-5 to 9.5e-3 of the median output magnitude, so every worst element is deep cancellation. The
identity log rho = log e − log(1e-4·(1+|X_e|)) holds to 8e-7, and inside it the absolute error spans
1.075e-4-1.738e-4 (1.62x, CV 12.8%) with Spearman(rho, e) = 0.661 while Spearman(rho, depth) = −0.021. The amplitude
is therefore an error-magnitude lottery at the worst-cancelled element, not a location lottery and not a threshold
effect: the atol term varies only 1.006-1.41x across these draws.

**Consequence for the certificate.** All 32 draws exceed rho_ref = 1 at K=4096 (minimum 1.046), so the upper end of
s94's 2048 < K < 4096 crossing bracket is draw-robust even though its magnitude is a sample. The rule this supports
is that a per-shape rho_ref is quoted with its draw distribution — not as a property of the shape — and that a
reference-clean verdict at the reduced-precision gate is the statistic to rely on, since the population tail moves by 2% while
the extremum moves by 41%.

Validity-domain statement: on GB10 sm_120, fp32 matmul, M=N=1024, K=4096, the reference's extremum-to-budget ratio is
a draw-distributed quantity (1.05-1.47 over 32 draws) whose variance is carried by the absolute rounding error at the
worst-cancelled output element, with no dependence on operand conditioning at Gaussian inputs, no dependence on
dispatch (one cutlass SIMT kernel across nine profiled draws), and no dependence on cancellation depth. Scoped to one
geometry, fp32, 32 draws; the spectral hypothesis remains untested where sigma_max actually varies.

## 4.5h Conditioning is designed, not sampled, and the amplitude does not move: H1 retired (s99, 2026-11-14)

§4.5g's negative on spectral amplification carried an honest caveat: Gaussian draws hold sigma_max(a) inside 0.2%, so
the hypothesis was untested exactly where conditioning varies. s99 designs the conditioning instead. At M=N=1024,
K=4096 with the benchmark's fp32 flags, the right operand is constructed as b = U·diag(s)·Vᵀ with orthonormal factors
from QR of Gaussian draws, log-spaced singular values, and Frobenius norm fixed at unit-RMS scale, so kappa(b) sweeps
1, 10, 100, 1e3 and 1e4 while shape, output scale and engine are held; five independent draws per level give 25 rows
(prereg `lab/s99_prereg.md` committed at `e35d699` before any row; artifacts `results/s99_conditioning.jsonl` 25/25,
`s99_instrument.json`, `s99_conditioning_summary.json`, `s99_analysis.json`).

- **Controls all clean.** Instrument repeat bit-identical on rho_ref and frac_over; the construction check reproduces
  the prescribed singular values to 7.8e-6 relative; and every level dispatches the same kernel set,
  `cutlass_80_simt_sgemm_256x128_8x4_nn_align1`, so conditioning does not perturb dispatch and the sweep is not an
  engine test.
- **The level means do not move.** rho_ref means are 1.341, 1.301, 1.356, 1.168 and 1.208 across kappa 1→1e4, a
  1.16x spread over four decades of conditioning (sigma_max(b) 64.0 → 273.6, a 4.3x rise at fixed Frobenius norm).
  The coded verdict is **P2_RETIRE_H1**: Spearman(kappa, rho_ref) = −0.35, below the 0.40 bar, while the row-level
  span of 1.92x clears the 1.3x clause — so the amplitude varies, just not with conditioning.
- **The variance is inside the levels, not between them.** Within-level CV of rho_ref is 9.1% at kappa=1, 11.8% at
  10, 22.7% at 100, 8.8% at 1e3 and 5.1% at 1e4 (median 9.1%), against s96's 9.04% at Gaussian inputs. Fixing
  conditioning therefore does not shrink the lottery: the draw-to-draw spread is the same quantity s96 measured.
- **Descriptive, not a verdict arm.** Spearman(median |X|, rho_ref) = +0.376 is the closest of the recorded covariates
  to the bar but was not predeclared; extremum cancellation depth gives −0.105 and sigma_max(b) −0.319. The strict-gate
  population fraction stays at 3-5e-6 and the reduced-precision 1e-2 fraction is exactly 0.0 on every row, so nothing here
  changes any admission statement.

Validity-domain statement: on GB10 sm_120, fp32 matmul, M=N=1024, K=4096, the reference's extremum-to-budget ratio is
a draw-distributed quantity whose level mean is insensitive to operand conditioning across four decades (1.17-1.36),
with a within-conditioning draw spread of 5-23%. H1 (spectral amplification) is retired on this geometry; the s96
caveat is discharged rather than carried forward. Scoped to one geometry, one family, five draws per level.


## 4.5i The reduced-precision gate is procedure-carried and certifies agreement, not accuracy (s108, 2026-11-15)

The s107 re-key left two tasks whose reference violates the reduced-precision 1e-2 allclose predicate against the FP64 accuracy anchor
(L2/14 rho_ew 16.48 frac 1.95%; L2/18 1.22 frac 0.098%). s108 decomposes them with five arms per task — reference
under the benchmark's own flags (B), reference with matmul tf32 off (A), torch.compile under each, and a chunked
fp64 anchor — prereg `lab/s108_prereg.md` committed at `253151a` before any row (artifacts
`results/s108_gate_decomp.jsonl` 2/2 ok, `s108_summary.json`, `s108_screen.json`; sha read-back 3/3 MATCH; K1
reference repeat bit-identical 2/2, K2 anchor self-check 0.0).

- **Ownership: procedure-carried, not reference-carried.** Under A the reference's shipped-gate fraction is exactly
  0.0 on both tasks (rho_ew 0.0603 and 0.00516) against 0.0195 and 0.00098 under B (16.48 and 1.22). The failing
  elements do not survive the flag change, so the reduced-precision gate binds on the arithmetic the reference runs, not on
  the reference's algorithm. The paper's §4.5 gains a procedure-dependence instance rather than the third
  algorithm instance the debt anticipated.
- **The predicate measures agreement between two approximations.** torch.compile under the same flags passes the
  benchmark's own check against the reference on both tasks (vs-reference rho_ew 0.0275 and 0.0004) while the
  reference itself sits 16.48x and 1.22x the gate away from the FP64 accuracy anchor. On L2/14 the compile arm's deviation from
  the anchor is identical to the reference's to every printed digit (rho_ew 16.4779 in both), so the deviation is
  a property of the shared TF32 arithmetic, not of either implementation.
- **Mechanism: cancellation, and only partly a single coordinate.** Both tasks are `gemm -> sum(dim=1)` with a
  one-scalar-per-row output. Per-row |Δ| is uncorrelated with |X| (Spearman 0.054 and 0.013) while per-row rho is
  (Spearman −0.610 and −0.581): the error scale comes from TF32 accumulation and the failure from the row's
  cancellation. On L2/14 the scalar conditioning model predicts frac 0.01855 against 0.01953 measured (20/1024
  rows, threshold |X| < 94.6, d_med 0.956, x_min 1.46) — within 5%. On L2/18 the frozen rule prints
  **MECH_NOT_CANCELLATION**: frac_pred 0.0 against 1/1024 measured, because the error has a tail (d_max 0.029 =
  3.3x d_med) and a scalar error scale under-predicts. Conditioning is necessary but not sufficient there.
- **The text screen is a hypothesis generator.** The declared K4 pattern ("matmul-ish token, then a full-axis
  keepdim reduction") hits 5/250 sources with recall 2/2 and precision 2/5: L2/51 sits at rho 1.6e-4, L2/56 at
  8.3e-5, L2/80 at 0. Token order therefore does not separate the failures; what does is whether the reduction's
  own magnitude can approach the per-element error scale.

Validity-domain statement: on GB10 sm_120, fp32, a 1024x8192 gemm followed by a full-axis reduction, the
reference's deviation from the FP64 accuracy anchor is TF32-procedure-carried and can exceed the reduced-precision 1e-2 gate on rows whose
sum is small, so a gate pass certifies agreement with the recorded reference realization rather than numerical
accuracy. Scoped to two tasks, one draw per task, no timing claims.


## 4.5j The consequence is an inversion, and it scales with the declared tolerance (s126/s127, 2026-11-19)

§4.5i established that the reduced-precision gate can bind on the reference's arithmetic rather than on its algorithm. s126 and
s127 ask the next question in the evaluator's own terms: given the reference as comparator, which candidate arm does
the gate reward? Four arms per row — the reference under the benchmark's flags (ref_B), the reference with matmul TF32
off (ref_A), `torch.compile` under the benchmark flags (compile_B), and `torch.compile` with both flags off
(compile_off, the accurate and different-path arm) — scored at 1e-4 and 1e-2 both against the reference and against a
per-draw chunked fp64 anchor. Fourteen rows were stratified on the map's recorded strict-gate deviation (HIGH 4, BND 4,
LOW 4, COMP 2); prereg `lab/s126_prereg.md` was frozen at `a344aa8` before the first row, and s127's prereg `cabcb1b`
was frozen together with the anchor repair and the runner (`results/s126_consequence.jsonl` 14 rows / 12 ok,
`s126_summary.json`; `results/s127_consequence_gemm.jsonl` 4/4 ok sha 472f6950adf8, `s127_summary.json`).

- **The matrix is a clean 2x2 with no exception on any decidable non-low row.** At 1e-4, compile_B is a false accept on
  6 rows and a false reject on 0; compile_off is a false reject on 6 and a false accept on 0. The inversion is measured
  rather than inferred: on L1/66 and L2/34 the accurate arm sits 0.0082 and 0.0127 against the anchor while the
  reference sits 4.84 and 18.33, and the accurate arm is the one that fails. The two exceptions are informative rather
  than noisy: L2/14's accurate arm is 6.7x outside the anchor and so fails both comparisons, and L2/57's compile_B
  deviates 2.44 from both the reference and the anchor, so a flag setting does not guarantee a shared path.
- **The gemm rows close s126's instrument debt and replicate the inversion.** s126 lost L1/9 and L1/7 instrument-side
  because `fp64_anchor` sliced every input on dim 0, which breaks a matmul's second operand. The repair is a slicing
  convention: slice a tensor only when dim0 equals the chunked batch count, verify the produced block against the fp32
  probe, self-check an interior row against a direct fp64 call, and fall back to a whole-model anchor. On both rows the
  anchor self-check and the chunk-16 versus chunk-64 invariance are rel 0.0, the s126 tie-outs reproduce to rel 0.0, and
  HIGH is 4/4 decidable. At 1e-4 compile_B false-accepts and compile_off false-rejects on both gemm rows, so the
  inversion now stands on 7/7 decidable non-low rows with 0 counterexamples.
- **On gemm the reference's deviation is one undeclared flag.** refA (matmul TF32 off) sits 0.004714 and 0.007132 from
  the anchor with a failing fraction of exactly 0.0, against 3.1428 and 2.5555 for refB; the matmul-TF32 share of the
  reference's deviation is 0.99850 and 0.99721. rho(refA vs refB) is 3.1440 and 2.5562 — 3.1x and 2.6x the gate — with
  6.62% and 1.45% of 1.07e9 elements crossing it. The flag-inertness recorded for conv in §4.5i therefore does not
  transfer across families: on this family the procedure is the whole deviation.
- **The consequence scales with the declared tolerance.** At 1e-2 both arms pass both comparisons on all four gemm rows,
  and across the fourteen s126 rows the only false rejects left are the two COMP tasks (L2/14, L2/18) whose reference is
  itself outside the gate. The magnitude of what disappears is the point: the gemm rows carry 71,106,047 and 15,539,411
  failing elements at 1e-4 and exactly 0 at 1e-2 (rho 0.0314 and 0.0256). These are the largest failing-element
  populations measured anywhere in this program, and they vanish at the benchmark's own gate — the tolerance-dependence
  correction of §4.5i now has its strongest instance and a measured scale.
- **Cost is an indication, not a claim.** The GPU was at 96% utilisation by another tenant during the run, so only
  medians are reported: L1/66 0.0173 / 0.0176 / 0.0267 s (reference / compile_B / compile_off), L2/34 0.1450 / 0.0674 /
  0.2628 s, and no difference on the two pure-matmul rows (0.0531 / 0.0530 / 0.0534 and 0.0530 / 0.0532 / 0.0541). The
  accurate arm costs 1.5x on L1/66 and 3.9x on L2/34, and nothing where the row is a single matmul.
- **Recorded slip (sixth of the prereg-coding class).** s127's Q4 coded rule compared rho(refA vs refB) divided by
  rho(refB vs anchor) — 1.00039 and 1.00029 — so it printed `GEMM_PROCEDURE_ABSENT` and fired its 2x kill clause. That
  denominator asks whether the procedure swap differs as much as the deviation it was measured against, not whether a
  procedure effect exists. The intent-consistent reading is sensitivity at 3.1x/2.6x the gate; the predicted >=10x is
  falsified and the kill did not fire in substance. Standing rule: a clause names its numerator and denominator and the
  coded rule prints both.

Validity-domain statement: on GB10 sm_120, fp32, seven decidable non-low benchmark tasks (five conv/convT compositions
and two 32768x32768 matmuls) at one draw each, under the shipped evaluator's predicate, the arm numerically closer to
the FP64 accuracy anchor is rejected and the arm sharing the reference's TF32 arithmetic is accepted at 1e-4; at 1e-2 the inversion
survives only on the two tasks whose reference is itself outside the gate, and the gemm failing populations go to
exactly zero. Scoped to compile arms, one draw per row, one torch build, no timing claim beyond indicative medians.

**P2 row.** `{op_class: mixed (conv/convT compositions + pure matmul), rule: at the 1e-4 gate the accurate arm
(compile_off) is rejected and the reference-sharing arm (compile_B) accepted on 7/7 decidable non-low rows; at 1e-2
only the two COMP rows invert, domain_predicate: 14 stratified rows (HIGH/BND/LOW/COMP) + 2 gemm repair rows, one draw
each, fp32, GB10 sm_120, shipped allclose predicate at 1e-4 and 1e-2, derived_coords: [rho_ref_strict, frac_over_ref,
matmul_tf32_share], boundary_ref: results/s126_consequence.jsonl, results/s127_consequence_gemm.jsonl,
results/s126_summary.json, results/s127_summary.json, variance: one draw per row; the 14-row partition is a
stratified probe, not a rate; timing medians single-run under 96% external GPU utilisation, n_reps: 1 draw per row,
date: 2026-11-19}`

## 4.5k The declaration gap: the reference's arithmetic is a process state the benchmark does not specify, and closing it costs 1.95x-5.12x (s129/s130, 2026-11-29)

§4.5j priced the tolerance axis and left a prior question open: is the arithmetic procedure that produced these
numbers declared anywhere in the benchmark? s129 answers it from the harness source and from committed rows, and s130
prices the alternative. Preregs `lab/s129_prereg.md` (frozen at `b6973e4`, addendum 1 at `0a145a4` before the v1 run)
and `lab/s130_prereg.md` (frozen at `a196242`) were committed before their runs; artifacts are
`results/s129_reference_cards.jsonl` (191 cards), `s129_summary.json`, `s129_harness_flag_scan.json`,
`results/s130_m3_timing.jsonl`, `s130_analysis.json`, `s130_cost_column.json` and `s130b_bandwidth.json`.

- **The harness declares nothing about tf32.** `grep -rn -E 'allow_tf32|set_float32_matmul_precision|matmul_precision'
  --include=*.py` over rev 423217d returns **0 hits**, so a reported count is a property of a process state the
  benchmark does not specify. Measured defaults in the pinned environment are cudnn tf32 **True**, matmul tf32
  **False**, float32_matmul_precision **highest**; the shipped 83/191 count was produced with matmul tf32 **ON**
  (`s107_rekey_map.py:145`, `s110_band.py:160`), which is a producer choice. The card status for that procedure is
  `producer_chosen_not_declared`, and every card carries the declaration block plus its provenance.
- **The gap is class-selective, and it is where a quarter of the count comes from.** On the 85 rows measured under
  both procedures, strict-gate exceedances move **27 -> 54**; all 27 net additions are gemm (1 -> 28), while conv
  2 -> 2 and convT 24 -> 24 are unchanged and bit-identical (8/8 and 31/31). Gemm bit-identity is 2/46 with rho
  ratios 7.17x to 413.8x. Of the 83 failing tasks at 1e-4 (28 convT, 28 gemm, 25 conv, 2 elementwise), **27 fail only
  because matmul tf32 was on and all 27 are gemm**; the other 56 fail under either procedure. The familiar 55/200 ->
  83/191 line conflates population with procedure, since the two figures come from different row sets; the
  same-population statement is 27 -> 54.
- **The draw axis does not replace the flag axis.** Of 25 banded rows, 12 are draw-dominated in magnitude (0.48
  against the frozen 0.50 bar, so the branch is FLAG_DOMINATED and the "rates only" reconsider-if does not fire), but
  **5 of the 25 change their gate verdict across draws** (2/48 rate 0.6875, 2/77 0.9375, 2/100 0.1875, 2/98 0.0625,
  2/93) — 1 conv, 3 convT, 1 gemm. A card for a banded row therefore ships a rate; a card without a band ships a
  magnitude. The composition is what carries information: conv/convT 10/12 draw-dominated, gemm 2/13.
- **A procedure block is a declaration with three parts, and the ninth slip in that class was mine.** A card that
  claims a reference realization must carry a flag set (`cudnn.allow_tf32`, `torch.backends.cuda.matmul.allow_tf32`,
  `float32_matmul_precision`), a draw protocol (the seed or draw that produced the reference), and an anchor method
  (fp64 path, chunking, operand slicing). s133's v0 run shows why all three are needed:
  `set_float32_matmul_precision("highest")` disables matmul tf32 regardless of the flag, so two arms declared as
  differing in the flag were bit-identical, and the arm definition had to be rewritten by precision setting under an
  amendment committed before v1 (v0 kept). s135 v2 attaches the block to all 191 cards without touching s129
  content; the shipped procedure's status remains `producer_chosen_not_declared`, and the square-operand slicing
  ambiguity in `kb_draw._slice_rows` (s130 debt) is recorded on the card as the reason L1/14's anchor took the
  whole-model path.
- **Closing the gap costs 1.95x-5.12x where the row is compute-bound.** s130 measured four gemm rows drawn from the
  27, with nine interleaved blocks per arm, L2 flushed (128 MB against a 25.2 MB L2), arms permuted per block:
  ref_A/ref_B median wall-time ratios **1.952** (L1/14, AI 2048), **5.118** (L2/39, AI 2048), **3.771** (L2/62,
  AI 4096), and **0.965** on L1/7 (AI 32), which writes 4.30 GB at 173.5 GB/s — 88% of this tick's measured 197.7
  GB/s write ceiling — against a ~157 flop/byte ridge, so the tensor-core rate tf32 buys has nothing to show up in.
  Branch ACCURACY_COSTS_3_OF_4: the prereg's 1.15-3.0 band was exceeded on L2/39, its all-four prediction was
  falsified on L1/7, and the declared falsifier (ratio < 1.0 on >= 2 rows) did not fire.
- **The accurate arm is admissible and the shipped one is not, exactly as §4.5j predicts.** ref_A is admissible at
  1e-4 on 4/4 (rho 0.0071, 0.0393, 0.0560, 0.2584); ref_B is inadmissible on 4/4 (rho 2.56, 2.97, 11.32, 37.15 with
  failing fractions 0.0145, 0.00144, 0.109, 0.322). Tie-out to the s129 cards is exact on 4/4 rows and both gates.
  K0: the cudnn flag is bit-inert on all four (maxabs 0.0), confirming that the declaration gap is matmul-only;
  K1: ref_B repeats are bit-identical 4/4.
- **The compiler does not fix the reference, but its accurate arm is cheaper than eager's.** compile_B reproduces
  ref_B's anchor deviation exactly on 4/4 — `torch.compile` inherits the TF32 numerics rather than escaping them.
  compile_off is admissible 4/4 and slower than compile_B on 3/4 (1.97x, 2.42x, 4.51x; indistinguishable on L1/7);
  on L2/39 the compiled accurate arm runs 13.73 TFLOP/s against eager's 5.65, so the 5.12x eager penalty becomes
  2.42x compiled. The compile penalty is not uniform, and on L2/62 it buys almost nothing (6.16 vs 5.79 TFLOP/s).
- **At the benchmark's own gate the cost is zero.** At 1e-2 every arm is admissible on all four rows (ref_B rho
  0.026-0.371, ref_A 7e-5-0.0026), so the cost column exists only for the strict-gate claim. That is the same
  tolerance dependence §4.5j measured on 71,106,047 and 15,539,411 failing elements, now with a price attached: the
  correction is affordable, and it is only needed where a reader is reading at 1e-4.
- **The procedure coordinate replicates, so the cache key is (task, declared procedure).** s133/s134 measured eight
  input draws × three declared procedures on three gemm tasks with one fp64 anchor per draw: eta²_procedure on log
  rho at 1e-4 is **0.9993** [0.9989, 0.9999] on L1/14, **0.99852** [0.99806, 0.99947] on L2/39 and **0.99752**
  [0.99623, 0.99933] on L2/62; the between-procedure ratio is 77x / 205x / 166x against within-procedure draw
  spreads of 1.16x / 1.29x / 1.49x. P_B (the shipped tf32 procedure) exceeds 8/8 draws at 1e-4 (rho med
  3.163 / 11.32 / 41.27, frac 1.4e-3 / 0.112 / 0.322), P_A exceeds 0/8 (0.041 / 0.055 / 0.248, frac 0), and at the
  benchmark's own 1e-2 every arm is 0/8. Combined eta²_task 0.0703 against eta²_procedure-within-task 0.9279, and
  the kill (eta² < 0.10) did not fire. Per-candidate anchoring is therefore unnecessary on these tuples and a
  reference cache keyed by (task, declared procedure) is the right design. Declared: three tuples, gemm only, one
  arch; the draw term is small here and not everywhere (s122's 846x conv swing); P_M ('medium', bf16) reproduced
  P_B to four decimals 8/8, so the mantissa was not separated by that setting.
- **The column ships procedure-keyed, and its share is measured per task where it was run.** s135's 27-row gemm
  column carries P_B and P_A rho and frac at both gates, the B/A ratio, the s95 share band **0.25-0.75** (SHARE_UNSTABLE;
  s94 point 0.5675) and the s130 cost where measured (4 rows); s136b merges the s136 measurement so **11 of the 27**
  rows are `measured_rate` (the 4 s110-band rows plus 7 new; L2/53 sits in both sets) and 16 are `unmeasured_rate`,
  where the column carries the procedure effect and declares the rate as a gap rather than a zero. On the measured
  rows the share is a per-task quantity (0.9888-1.0000 under P_B, 0.0 under P_A) rather than the synthetic band. On
  the 85 dual rows the procedure-effect classes are 41 inert, 28 flag-keyed verdict, 16
  flag-keyed below gate and 106 unmeasured_A, and the s131 accounting reproduces exactly (54 strict-gate
  exceedances, 27 net additions, all gemm).
- **Scope of the column, stated on the cards.** Four of 191 cards gain `cost_of_accuracy` and `compile_cost`; the
  other 187 keep the declared no-column status. The reference engine instance is measured on 13/191 cards (s114
  covers 13 rows, s112 3), which is the honest limit of that column. Declared instrument defect:
  `kb_draw._slice_rows` cannot distinguish a square 2-D operand whose dim0 equals the batch, so L1/14's streamed
  anchor fell back to the whole-model path — correct and tie-out exact, but memory-heavy; the same defect class as
  s127, now surfacing through the fallback rather than the abort. Clock locking was refused (`nvidia-smi -lgc`, rc=4,
  permission denied) and drift control substitutes: max CV 0.0767, max drift 0.0445, observed 2398-2405 MHz.

- **The share is a per-task quantity and the synthetic band does not transfer.** s136 measured the reference
  budget share on 8 of the 27 gemm rows (every third row under a rule frozen before the run), 8 draws × 3 declared
  procedures with one fp64 anchor per draw: share_B is **0.9888-1.0000** and the mirror share_A is **0.0** on all
  eight, so attribution is one-sided; P_B exceeds 1e-4 on 8/8 draws (rho med 1.54-15.06) while P_A is admissible
  8/8 (max 0.148); P_M is bit-identical to P_B on 8/8, so the nominal three-procedure design is two effective
  procedures on this population. frac_over under P_B spans 1.19e-4 to 1.0 — four decades — so no population band
  survives on that statistic either. The prereg's declared risk is the explanation: the benchmark candidate
  stand-in is a near-exact arm, so the split is near-tautological; what transfers is per-task budget consumption
  (a rate of 1.0 under P_B and 0.0 under P_A on every measured row), not a share constant. The column now carries
  **11 of 27** rows as `measured_rate` (4 from the s110 band, 7 new; L2/53 sits in both sets) and 16 as
  `unmeasured_rate`.
- **The declared flag block is a recipe, not a key: 12 nominal settings collapse to two realizations in both
  families, and the declaration that selects the realization differs by family.** s137 ran the matrix the
  declaration standard implies on three gemm tasks (L1/14, L2/39, L2/62) — 2 draws × 12 nominal settings
  (`cudnn.allow_tf32` × `torch.backends.cuda.matmul.allow_tf32` × `float32_matmul_precision` in
  {highest, high, medium}), 72 cells, with bit-identity clustering on full outputs, a chunked fp64 anchor and a
  profiler capture per cell. Every task-draw yields exactly **2** clusters with **identical membership across all
  six task-draws**: the four `highest` settings form one cluster regardless of either boolean, and the eight
  high/medium settings form the other regardless of either boolean. Both declared booleans are therefore inert at
  every precision on these tasks — the cudnn flag has no effect on gemm, and the matmul boolean is masked by the
  precision setting — and `high` and `medium` are bit-identical. The clusters are the FP32_SIMT cutlass/magma
  kernel (rho 0.0393-0.0560) and the TF32 tensorop s1688 kernel (rho 2.97-41.55), separated by 75.6x-206x, and the
  repeat control is bit-identical 6/6. s139 then ran the same 12-setting grid on three conv tuples (L1/66 3D
  asymmetric, L1/62 2D square-input asymmetric kernel, L1/67 1D), 2 draws each, 72 cells: **2 clusters on 6/6
  task-draws** with sizes 6/6 and identical membership, but the partition is reproduced by `cudnn.allow_tf32` on
  6/6 while `matmul.allow_tf32` reproduces it 0/6 and the precision setting 0/6 — the inverse of the gemm result.
  The TF32 realization there is rho 4.609-5.506 at 1e-4 with frac_over .152-.206, the FP32_SIMT realization
  0.0065-0.021 with frac_over exactly 0, separated by 224x-747x; both are admissible at the reduced-precision 1e-2 gate
  (rho .046-.055, frac 0), and the engine class separates the clusters on 6/6 (on L1/66 the TF32-side top-1
  profiler label is an elementwise kernel, declared as a dominance observation). Neither frozen kill fired
  (≥6 clusters on ≥2 tasks for s137, ≥4 clusters on ≥2 tasks for s139), so the collapse is a property of the
  declared space in both families. What is family-specific is the **declaration→realization map**: precision keys
  the split on gemm, `cudnn.allow_tf32` keys it on conv, and a declaration block carried from one family to the
  other predicts nothing. The consequence is that a declared flag block is a recipe mapping many-to-one onto
  realizations, so the certificate key must be a **measured realization id**; the flag set stays as provenance,
  not as the key.
  Declared limits: three tuples per family, one architecture, two draws; bit identity is sufficient-not-necessary
  as a realization detector (s77); L1/14's anchor took the whole-model path through the known `_slice_rows`
  square-operand defect; the conv grid probed each task at its own shape, so the extent-keyed dispatch of s117b
  is untested by it.

- **The guard band is large at the strict gate and nearly absent at the shipped one.** s140 recomputed the
  reference's own deviation on all 191 cards at both gates from committed records (no GPU leg; prereg frozen
  before computation, amendment 1 declared after v1 exposed that the Type A draw block exists on only 25 of the
  cards): at 1e-4 the reference exceeds the gate itself (`rho_ew` > 1) on **83 of 191** tasks (43.5%), 27 of them
  realization-split — over tolerance on the fp32 realization and within it on the shipped tf32 realization — and
  the draw block straddles the gate on 5 of the 25 banded tasks, leaving **108/191** (56.5%) decided. At the
  reduced-precision 1e-2 gate: 2 undecidable, 2 realization-split, **189/191** (99.0%) decided and 25/25 on the banded
  subset. The frozen kill (movement <5% => decorative) did not fire. Read plainly: at 1e-4 a verdict on 83 tasks
  is a statement about agreement with a standard that is itself out of tolerance, which is why the 83 strict-gate
  exceedances and the 27 flag-keyed additions are the same population seen from the reference side; at 1e-2 the
  gate is nearly everywhere decidable, so the tolerance axis is a property of the gate chosen rather than of the
  kernel.
  Declared limits: the column is a recomputation of cards whose A/B deviation is one draw per realization; the
  Type A block covers 25 tasks, so the borderline rate is measured on 25 and unmeasured on 166; no per-task
  candidate-arm verdict enters this column (that is §4.6's population).

- **The engine class is a realization key, not a verdict key, and the class field is now complete on all 191
  cards.** s141 audited the class column the certificate would need if it were to avoid a per-draw hash
  (`results/s141_analysis.json`, `results/s141_class_key.json`, `results/s141_blind_profile.jsonl`,
  `results/s141b_k1.json`). The 105
  cards whose profiled top-1 is a TF32 tensorop engine exceed the strict gate on **76** (72.4%), so the frozen kill
  (fraction < 0.90) fired: a TF32 realization is necessary but not sufficient for a strict-gate failure. The 29
  counterexamples are within budget at 1e-4 with `frac_over` exactly 0.0 — 18 gemm (rho 0.0-0.81, small-K shapes),
  5 convT (0.0-0.48), 4 elementwise (0.39-0.69), 2 conv (0.09-0.30) — which is the same magnitude-is-per-shape
  statement §4.5j makes on the tolerance axis. A class-alone gate rule scores 0.8115 against a base-rate rule's
  0.5654, so the class is a usable prior and not a certificate. The field itself was completed by restricted
  profiling the 46 dominance-blind cards under the shipped default with a whole-model fp64 anchor (46/46 ok, K1
  bit-identical 3/3 and anchor repeat rel 0.0 via s141b's amendment-1 control): **0** hidden compute engines there,
  against 8/13 on the s114 rows that were selected because their top-1 was blind, so the dominance label's defect is
  confined to rows where a layout or norm kernel dominates. Completed census: 112 TF32_TENSOROP, 16 FP32_SIMT, 11
  FP64-labelled, 1 CUTLASS, 36 other arithmetic, 15 no-compute. One declared residual: L2/34 (convT) reads rho 18.33
  at 1e-4 while the extract's compute candidate is a layer_norm kernel (share 0.277), so the class field is blind to
  that row's tf32 realization.
  Declared limits: the class is a top-1 dominance observation on 132 cards and a restricted-profile measurement on
  59; the completion leg covers only the 46 OTHER rows without a prior restricted profile.

  **The label column was then audited for type, and the audit removes the FP64 class.** s148 re-reads every recorded
  kernel name's own template dtype instead of a name substring (`results/s148_label_audit.json`,
  `results/s148_relabel.jsonl`, `results/s148b_audited_census.json`; definitions frozen in the docstring before
  computation, no GPU). Of the 200 recorded rows 74 labels change: all twelve FP64 labels are wrong — ten are
  `convolveNd_dgrad_float_engine<float,...>` / `cudnn::detail::dgrad_engine<float,...>` float engines and become
  FP32_SIMT (L1/72, L1/75, L1/77, L1/78, L2/50, L2/58, L2/60, L2/72, L2/89, L2/96), one is a batch-norm helper whose
  `double` is a scalar parameter (L1/34) and one a smooth-L1 pointwise kernel (L1/96), both no-compute; the single
  CUTLASS label is an `fmha_cutlassF_f32` kernel and becomes FP32_SIMT. Under the same completion procedure the
  191-card census becomes 116 TF32 tensor-op, 27 FP32_SIMT, 33 no-compute and 15 unknown, with 82 of 116 TF32 rows
  over the gate (70.7%) and class-alone accuracy 0.8168. The shipped TF32 label is confirmed on 110/110 of its rows,
  so the TF32-versus-rest split is the only part of the column that survives audit; the frozen 0.90 bar fails under
  every definition, and the class field is a profiler-name observation that has been type-audited rather than a
  statement of which arithmetic each reference installed.

Validity-domain statement: on GB10 sm_120, fp32, torch 2.14.1+cu130, the benchmark harness at rev 423217d declares
no tf32 setting, and on the 85 rows measured under both procedures the strict-gate exceedance count moves 27 -> 54
with every net addition gemm; on four of those gemm rows the accurate procedure costs 1.95x-5.12x where arithmetic
intensity is 2048-4096 flop/byte and nothing where it is 32, and at 1e-2 the cost vanishes. On three gemm tuples the
declared procedure accounts for eta² 0.9975-0.9993 of the reference deviation against a 1.16-1.49x within-procedure
draw spread, so the budget share is keyed on the declared procedure rather than on the draw. On three gemm tasks and
three conv tuples the 12-setting declared space collapses to two realizations in both families — on gemm
(FP32_SIMT rho 0.0393-0.0560 against TF32 tensorop 2.97-41.55, separation 75.6x-206x) and on conv (0.0065-0.021
against 4.609-5.506, separation 224x-747x) — with membership stable across draws and the kills unfired, so the
certificate key is a measured realization rather than a declared flag block; but the label that selects the
realization differs by family (precision on gemm, `cudnn.allow_tf32` on conv), so a declaration block is provenance
that does not transfer across families. On 8 of the 27 gemm rows the per-task share is
one-sided (0.9888-1.0000 against 0.0) and its magnitude spans four decades, so the share ships per task and the
synthetic band is retired as a transfer assumption. The engine class is a realization key, not a verdict key: the
class field is complete on 191 cards (112 TF32 tensorop engines) but 76 of those 105 cards exceed 1e-4 while 29 sit
within budget at frac_over 0.0, so magnitude stays measured per task. Scoped to gemm for the
flag axis, to three tuples for the procedure decomposition, to four rows for the cost column, to one draw per row for
the deviation, with unlocked clocks. The declaration finding is a statement about this harness revision, not about
KernelBench as a project.

**P2 row.** `{op_class: gemm (flag axis), rule: at the shipped 1e-4 gate 27 of the 83 failing tasks fail only under
an undeclared matmul-tf32 setting; closing the declaration costs 1.95x-5.12x on compute-bound gemm rows and 0.97x on
the memory-bound row, and 0 at 1e-2; on three gemm tuples the declared procedure explains eta² 0.9975-0.9993 of the
deviation against a 1.16-1.49x draw spread, so the reference cache key is (task, measured realization) because 12
declared settings collapse to 2 bit-identical clusters in both families (gemm: FP32_SIMT rho 0.0393-0.0560 vs TF32
tensorop 2.97-41.55, 75.6x-206x apart, both booleans inert; conv: 0.0065-0.021 vs 4.609-5.506, 224x-747x apart,
cudnn.allow_tf32 keyed, matmul and precision inert; membership stable across 2 draws and 3 tasks/tuples per family,
kills unfired), so the declaration block is provenance and the label selecting the realization differs by family;
the per-task share on 8 gemm
rows is one-sided (0.9888-1.0000 vs 0.0) and spans four decades in frac, so it ships per task; the reference's own
deviation exceeds the 1e-4 gate on 83 of 191 tasks (43.5%, 27 realization-split, 5 draw-borderline) against 2 of 191
at 1e-2, so decision power is 108/191 at the strict gate and 189/191 at the shipped one; the engine class field is
complete on all 191 cards (112 TF32_TENSOROP, 16 FP32_SIMT, 36 other arithmetic, 15 no-compute, 11 FP64-labelled,
1 CUTLASS) but the class determines the realization, not the verdict: 76 of the 105 TF32-engine cards exceed 1e-4
while 29 sit within budget at frac_over 0.0, so magnitude stays a per-task measurement and the class is a prior,
domain_predicate: 85 dual-procedure rows of the 191-task map + 4 gemm rows timed with 9 interleaved blocks per arm +
3 gemm tuples x 8 draws x 3 declared procedures + 3 gemm tasks x 2 draws x 12 nominal settings (72 cells) +
3 conv tuples x 2 draws x 12 nominal settings (72 cells) + 8 gemm
rows x 8 draws x 3 procedures + 191 reference cards recomputed at both gates, fp32, GB10 sm_120, rev 423217d, derived_coords: [AI flop/byte,
achieved write GB/s vs 197.7 measured ceiling, ridge ~157 flop/byte, eta²_procedure, within-procedure draw spread,
realization count under the declared setting grid, family-specific declaration→realization map, per-task decision
power at each gate], boundary_ref: results/s129_harness_flag_scan.json,
results/s129_summary.json, results/s129_reference_cards.jsonl, results/s130_m3_timing.jsonl,
results/s130_cost_column.json, results/s130b_bandwidth.json, results/s133_summary.json,
results/s134_summary.json, results/s135_summary.json, results/s135_procedure_column.json,
results/s136_analysis.json, results/s136b_column_merge.json, results/s137_summary.json,
results/s137_analysis.json, results/s137b_repeat.jsonl, results/s139_conv_grid.jsonl,
results/s139_summary.json, results/s139_analysis.json, results/s140_guard_band.json,
results/s140_analysis.json, variance: max CV 0.0767, max drift 0.0445, unlocked clocks;
4 of 191 cards carry the cost column, n_reps: 9 blocks per arm x 4 rows + 8 draws per tuple + 2 draws x 12 settings
per task (gemm and conv) + repeat control 6/6 bit-identical, date: 2026-11-30}`

## 4.5l The draw-rate clarification: a verdict at a fixed gate is a per-task rate (s169/s170, 2026-12-05)

This block carries one claim: the anchor-diagnostic draw rate, which is a clarification of the accepted
intervention rather than a new object. Its supporting records are consolidated in Appendix A.6. The December
scaling and spatial-structure measurements are developed in a follow-up submission and are not claimed here.

**A verdict at a fixed gate is a draw, and the rate is the shippable quantity.** On 23 tasks x 16 declared draws
at 1e-4 against a chunked fp64 anchor under the shipped procedure, 5 tasks flip: L2/48 fails 11 of 16
(rho_ew .669-2.971), L2/77 15 of 16, L2/93 7 of 16, L2/100 3 of 16 and L2/98 1 of 16; 11 fail on all 16 draws and
7 pass on all 16 (`results/s169_verdict_stability.json`, prereg frozen before any number). A pre-declared screen
on the draw-median rho in [0.85, 1.30] reaches 4/5 recall with 0 false positives on the 18 stable tasks and exact
direction 18/18; it misses L2/98 at median .834, 0.016 below the floor. The screen consumes the reference's own
measured rho over the declared draws and no candidate draws, so it can precede candidate evaluation; but where those
are the same draws that define the label it is a retrospective classification, not a prospective screen
(`results/s176_estimator_unification.json`, Q3).

The per-task object is a measured fail rate with a Wilson 95% interval: L2/48 .444-.858, L2/93 .231-.668,
L2/100 .066-.430, L2/98 .011-.283, L2/77 .717-.989 (widths .27-.44 at n=16). The interval width is the price of
the claim, and the family spread is the fallback when a task has too few draws (elementwise .033, gemm .046,
convT .075, conv .162; substituting it reproduces the observed rate with median absolute error 0.0000 and worst
0.1475, `results/s170b_reading.json`).

**A probability column is calibrated in sample and demoted by its held-out test.** With per-draw log rho_ew
modelled as normal with location mu (the log of the arithmetic draw-median rho_ew) and spread sigma (the sample
standard deviation of log rho_ew across the task's draws — a draw-to-draw quantity, distinct from the residual RMS),
p-hat = Phi(mu/sigma) gives Brier .0323 against a baseline Brier of .2438 (base rate .5788) and AUC .993, with
calibration bins on the diagonal. One estimator carries every number in this block: s176 recomputes the in-sample
score, both held-out splits and the intervals under this definition, and records that the earlier artifact's model
field carried a median-for-mean slip and the pre-correction sign (its stored Brier .032371 belongs to the mean-log
estimator and is superseded, not deleted). Fit on 8 draws and scored on the other 8 in both directions it stays valid (Brier .0366/.0306,
AUC .991/.994) but beats a constant per-task fail rate by only .0008/.0007 Brier, and the held-out AUC on the
contested tasks is .700/.829 (`results/s170_split_sample.json`, reproduced exactly by s176 under the one
estimator). So the .993 was task separability, not per-draw
discrimination, and the column ships as a rate and not as a predictor. Two accounting corrections belong here:
the contested-subset figures are over the four tasks each split selects as mixed-outcome, and the two splits do not
select the same four, so .700 and .829 are not the same five-task subset read twice.

The s169/s169b/s170/s170b records behind this block — the per-task flip counts and class mixes, the band
screen's four scores, the calibration bins, the five Wilson intervals, the four-task-per-split membership of the
held-out hard subsets and the family spread table — are consolidated in Appendix A.6 so the body keeps only the
clarification and the numbers a reader needs to act on. The December scaling and spatial-structure measurements
(s166-s168) belong to the follow-up submission; their four defects are recorded there, not here.

**What this changes in the deliverable.** The refereeability tuple gains a stability field: per task, the named
draw protocol, the observed fail rate with its interval, and the pre-run band screen. The population statement
83/191 at the shipped fp32 gate becomes a statement about draws rather than kernels, with the caveat that only 25
of the 191 rows carry a measured band and 166 remain single-draw diagnostics.

**P2 row.**
`{op_class: conv+gemm+convT+elementwise (draw-rate population), rule: a verdict at a fixed gate is a per-task
rate, not a point; the rate with a Wilson interval is the shippable quantity,
domain_predicate: 23 tasks x 16 declared draws at 1e-4 against a chunked fp64 anchor under the shipped procedure,
GB10 sm_120, rev 423217d,
derived_coords: [draw-median rho_ew, draw spread sigma, Wilson interval width],
boundary_ref: results/s169_verdict_stability.json, results/s169b_flip_probability.json,
results/s170_split_sample.json, results/s170b_reading.json,
variance: draw CV 9.0-14.3% on rho, family spread medians .033-.162,
n_reps: 16 declared draws per task, date: 2026-12-05}`

## 4.6 Candidate admission: a class baseline plus a measured within-class threshold

The result here is narrower than a predictive certificate and is stated that way. Admission is the
evaluator-exact candidate-versus-reference verdict, and on this population it is decided by the arm class plus a
measured within-class residual, not by the reference diagnostic of §4.5. The population is the 672 arm-checks of
`results/r1_conv_gated.jsonl` (56 conv shapes × 12 arms), labelled by the evaluator-exact `pass_1e4` verdict
against the recorded default reference at the declared 1e-4 contract: 128 admissible, 544 not.

**The baseline comes first.** A two-line rule that reads only the arm class — pass if the arm is
`torch` or `torch.compile`, fail if it is a hand kernel — scores **96.4286%** (TP 108 / TN 540 / FP 4 / FN 20),
which is 15.48 pp above the pooled majority of 80.95%. Comparing a model to the pooled majority therefore
understates what is already available for free; the honest comparator is this rule.

**Declared-feature model.** Linear probability model on eight declared
features only (log2 C, log2 K, log2 H·W, N, log2 bytes, is_compile, is_hand, prec_tf32 — no measured reference
feature, no
interaction), leave-one-shape-out: **AUC 0.974652, accuracy 96.4286%**, clearing the prereg's bar (AUC ≥ 0.90).
Its correct reading is narrower than an earlier draft's: the model *matches* the
arm-class rule rather than beating it, so what the model adds is a feature-level statement — the verdict is
predictable from the declared tuple and arm class alone — not extra accuracy. Admission is therefore reported as
a baseline plus a limitation, not as a general predictive result.

**Within the hand-fp32 class, the threshold stays measured.** Removing the measured feature drops the hand-ieee
stratum (n=280, 20 positives on 4 shapes) to AUC **0.7548**, shape-clustered bootstrap CI [0.537, 0.9231], with
**0 of 20** positives admitted at a 0.5 cut. The prereg bar (CI lower ≥ 0.70) failed. So r57's 0.899 for that
stratum was carried by `refdev`, and admission inside a class remains a measured per-arm quantity, not a
predicted one. P3 is unchanged and load-bearing: 56 of 56 shapes carry both passing and failing arms at the
same reference, so the verdict is candidate-dependent while the reference sets the budget.

**Table 4.2 — diagnostics, prediction targets, and what each costs to acquire.**

| quantity | what it is | acquisition cost | validation population |
|---|---|---|---|
| (rho_max, frac_over) | reference-versus-fp64 diagnostic; never a verdict | one fp64 anchor execution per shape, no candidate needed | 48-shape compression lattice (a8), 17 tuple cells (Table 1) |
| engine class | which engine the reference dispatches to | one profiler pass per shape family | 17 cells, two repeats in one process; fresh-process replication open (§7.3) |
| pooled admission | candidate verdict, class decision | none beyond the declared tuple and arm class | 672 arm-checks, leave-one-shape-out over 56 shapes |
| within-hand admission | threshold on a measured deviation | one reference-deviation measurement per shape | 280 arm-checks, 20 positives, 4 shapes |
| post-validation execution regret | delivered time ratio under one stated policy | one execution per checked arm plus the comparison (§6.5) | 24 reduction rows, 10 conv rows |

**Limits, stated rather than smoothed.** The folds hold out shapes, not candidate implementations, so an arm
absent from the inventory is untested; the population is conv-only (56 shapes, no reduction rows); every label is
a verdict against one recorded reference realization, so the prediction is about the shipped benchmark's gate,
not numerical accuracy in the abstract; and the pooled model's accuracy equals a two-line class rule, so the
contribution here is the declared-feature result and the measured within-class threshold, not a model that
outperforms the obvious baseline.

**P2 row.**
`{op_class: conv2d_3x3_s1p1_fp32 (union), rule: pooled admission predictable from declared features (AUC .9747,
acc 96.4286% = arm-class baseline); within-hand threshold measured, not predicted,
domain_predicate: 672 arm-checks over 56 conv shapes at the shipped 1e-4 gate against one recorded reference,
derived_coords: [arm_class, log2 C, log2 K, log2 HW, log2 bytes, prec_tf32, refdev],
boundary_ref: results/s58_review_verify.json, results/r57_candidate_admission.json,
variance: shape-clustered bootstrap CI [0.537, 0.9231] for the hand stratum; accuracy is a point estimate on 672
checks, n_reps: 1 per arm-check (deterministic records), date: 2026-10-29}`

---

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
and they are not the draw. A reference's budget share — the $\rho$ and frac_over a certificate would quote — is a
property of a **declared procedure**: the flag set (`cudnn.allow_tf32`, `torch.backends.cuda.matmul.allow_tf32`,
`float32_matmul_precision`), the draw protocol that produced the reference, and the anchor method used to score it.
That is not a bookkeeping preference. s133's first run measured two arms declared as differing only in the matmul
flag and found them bit-identical, because `set_float32_matmul_precision("highest")` disables matmul tf32 regardless
of the flag; the arm definition had to be rewritten by precision setting under an amendment committed before v1, and
the v0 run was kept. A tolerance claim whose procedure is not stated is therefore under-specified in a way the
benchmark itself does not flag, since the harness at rev 423217d contains no tf32 declaration at all (§4.5k).

s133 and s134 then separated the procedure axis from the draw axis on three gemm tuples (L1/14, L2/39, L2/62), eight
draws per tuple with one fp64 anchor per draw. On log $\rho$ at $10^{-4}$ the procedure explains
$\eta^2 = 0.9993$ [0.9989, 0.9999], $0.99852$ [0.99806, 0.99947] and $0.99752$ [0.99623, 0.99933] of the deviation;
the between-procedure ratio is 77x / 205x / 166x against within-procedure draw spreads of 1.16x / 1.29x / 1.49x,
and the shipped tf32 procedure exceeds the gate on 8/8 draws while the fp32 arm does so on 0/8
(`results/s133_summary.json`, `results/s134_summary.json`). Combined $\eta^2_{\text{task}} = 0.0703$ against
$\eta^2_{\text{procedure within task}} = 0.9279$, so the reference cache a reader builds should be keyed by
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

---

# Section 6 — Selector economics

## 6.1 The break-even curve, measured

A zero-probe dispatch rule is worth deploying only if it beats a budgeted autotune that pays for probes. The
public object is the break-even curve: how many repeated visits to one shape make autotune cheaper than the
rule. Corrected ($t_b < t_g$, $v^{*} = P/(t_g - t_b)$), reduction finite crossovers at budget 1: 6 shapes /
median 195.0 visits; budget 2: 7 / 225.4; budget 4: 15 / 141.4; budget 8: 21 / 232.3. Conv is **exactly
zero**: 35 of 36 rows are structurally all-torch, so there is no gate-versus-autotune gap to amortize, and the
earlier finite conv crossovers were spurious. The reading is that autotune amortizes after roughly 140-230
repeated visits per shape on this family and never on the conv family. The previously published table
(reduction 122/628, conv 34/145) came from an inverted filter, $t_b > t_g$ where the model requires
$t_b < t_g$ (`lab/m3_r42_analysis.py` L59, `results/f24_verify.json`); the repair and its history are recorded
in Appendix A.

## 6.2 The transfer property holds; the per-arm contract numbers are lower bounds

The held-out audit (`results/s6_dispatcher_audit.json`, rule frozen pre-run) recomputed the gate's
generalization under a corrected per-row torch proxy — the original harness comment claiming "b1's timing
*is* torch" is false in general, and the proxy is now taken per row from the gate/b1 choice (known on 34/34
rows). Result: the gate delivers an arm more than 1% worse than pure torch on **3/24** reduction rows and
**0/10** conv rows. That is the transfer property the paper needs, and it replicates the pre-repair
accounting.

Against budgeted autotune, the family verdict is robust by **gap scale**, and the scope of that word matters:
gate mean regret_total 0.0451 (reduction) / 0.0201 (conv) against the best budgeted arm's 1.5277 / 2.1469.
The gaps (1.48 and 2.13) are one to two orders of magnitude larger than the recorded numerical error scales
(0.018 and 0.125), so no plausible numerical perturbation of the arm set can reorder those two totals. That
is an empirical argument from gap magnitude, **not** a bound in time units: numerical error and the time cost
of selecting a different admissible arm are different currencies, and no mathematical link between them is
established here.

**That gap is now measured in time units, correctness-conditioned** (`results/s56_heldout_contract.json`,
`results/s56_analysis.json`, `ATLAS_S56.md`; prereg frozen pre-run, seeded per row, same-session med-of-12,
34 held-out rows, determinism asserted on the *delivered hand computation* rather than only the reference).
A review of the first run found the conv half of this table invalid, so the table below is the rerun.

The first run's conv numbers were not about arithmetic. Its reference was built with a bias
(`F.conv2d(x, w, b)`) while the hand arm `conv_impgemm` stores the accumulator and never adds one, and the
original `w4_heldout` reference is bias-free — so it compared bias-free hands against biased references and
produced budget ratios of 17,347-28,839. With the bias removed the same four hand deliveries fail at ratios
**94-197**, still not marginal, so the qualitative conclusion survives while the magnitude does not: those
four rows were about 100× worse than they should have been. Reduction also moved, because the rerun seeds
each row instead of drawing fresh tensors: admissibility is **9/12 (0.75)**, not 11/12, with the three
failures at budget ratios 1.61, 2.57 and 7.11.

- **reduction**: 9 of 12 gate hand deliveries pass the full contract, which is the prereg's middle branch
  and means the claim is per-row rather than a family rule. Correctness-conditioned cost: over the 9
  passing rows the gate costs **+0.86%** against the fastest admissible arm; over all 24 rows including the
  three failures policy A's post-validation execution regret is 3.49614% (SE 1.37116 pp), with the contract checks charged
  separately (§6.5) rather than folded into the ratio. Both are reported because averaging a failed delivery into a
  cost for admissible delivery is the mistake the first version made — its +4.13% included a row at budget
  ratio 1.23 whose arm fails.
- **conv**: 0 of 4 hand deliveries pass, at budget ratios 94-197. torch is the best admissible arm on
  10 of 10 rows and the gate delivers torch on 6 of 10. The apparent −6.35% "gate advantage" is the gate's
  *inadmissible* hands being faster than the only admissible option, which §4 says not to count. **The conv
  delivery claim is withdrawn.**

Two scoping facts about this table, stated because they are easy to overread. Its arm pool is eager
torch (`torch.sum`, `F.conv2d`) and contains no `torch.compile` arm, so nothing here supports a compile
claim — the compile comparison lives in §3.3 and is a different measurement. And the failing rows need a
specified fallback before any all-row cost can be quoted: torch passes on every one of them, so a
contract-preserving selector would fall back to torch there, and the cost of that fallback is the torch
timing, not a regret.

This also explains the earlier certificate-health FAIL without a mechanism change: the 0.0 pass-frac in
`s6_dispatcher_audit.json` came from an absolute-only reading that was pessimism for reduction (where the
rtol term rescues most rows) and a true negative for conv (where the arms genuinely fail). One number, two
different meanings — which is why it looked like a mechanism result.

What *is* a lower bound: under the pessimistic absolute-only reading, the b4/b8-chosen hands fail the
contract on 16/24 and 17/24 reduction rows (0-1/10 conv), so those arms' regret totals are lower bounds
rather than measurements. The family verdict survives that; a per-arm table would not. Stated, not hidden.

## 6.3 What the selector is and is not

**It is** a zero-probe rule over derived coordinates with a measured transfer record. Its economics section is
descriptive accounting, not a general law, and it is stated under **one** policy (A: deliver the gate's arm when
it passes the contract, otherwise deliver the fastest admissible torch arm on that row). On the reduction
population (24 rows) policy A's post-validation execution regret is **3.49614% SD 6.7173 SE 1.37116 pp** when
computed from the recorded times — the recorded figure to five decimals, now produced by the repaired
accounting — and **4.0381% SE 1.4976 pp** when the same policy is re-measured in a fresh run
(`results/s56_analysis.json` regenerated 2026-10-29T06:11Z, timings med-of-12, L2 flush). The gap between those two figures is **not** attributable to a single factor, and the earlier "not timing
variance" attribution is withdrawn. Crossed accounting on the 24-row reduction population gives all four cells
(`results/s61_round17_verify.json`, arithmetic on the two committed records):

| labels | recorded times | fresh times |
|---|---:|---:|
| recorded | 3.49614 | 3.92334 |
| fresh | 3.59633 | 4.03814 |

Swapping the timing source moves policy-A regret by +0.42720 pp at recorded labels, and swapping the label
population moves it by +0.11480 pp at fresh times and +0.10019 pp at recorded times: both factors move the
number. Both populations are therefore reported rather than one being chosen, and neither is offered as the
"true" one. The two runs do not share inputs: the recorded
run's producer set no seed and recorded none (a defect documented in its docstring and fixed afterwards),
while the fresh run seeds per shape and records the seed per row; `ref_absmax` differs by a median 9.3% and
up to 121%, with 22 of 34 shapes over 1%. Re-scored on the fresh draw, **26 of 228 per-arm pass labels flip**
(16 fail→pass, 10 pass→fail) across 11 of 24 reduction rows, every one of them straddling the gate with a
budget-ratio swing of median 5.9x and minimum 1.47x (`results/s59_f1_input_draw.json`); hand-passing delivery
moves from 9/12 to 12/12 while the gate's arm choice is unchanged on 16/16 fired rows, so what moved was the
verdict, not the selector's choice. Read as a result rather than a repair: for boundary-adjacent arms,
admission at a fixed 1e-4 gate is a *rate over input draws*, not a property of the (shape, arm) pair. Conv
contributes zero flips because its arms sit three to four orders of magnitude above the gate. On the 9 admissible reduction
rows — the same policy, a narrower population — the cost is +0.86% (SD 1.11, SE 0.37, n=9); the two standard
errors are not interchangeable because the populations differ. On the conv population (10 rows) policy A's
regret is **0.0** because the gate's hand arm fails on all four rows where it fires and the policy delivers
torch. The recorded −6.35% conv mean that earlier drafts quoted is retired: it charged a failing arm's time,
which is the same accounting bug found in the reduction numbers.

All figures are kernel-time ratios measured *after* validation: they are post-validation execution regret, not
total deployment cost, because the checks D1 requires (reference build, one execution per checked arm, the
comparison, the fresh-input condition) are charged separately in §6.5 and are excluded. Every failing row has
an explicit correctness-preserving fallback (torch, which passes on every failing row), probe arms are
pre-registered at b ∈ {1, 2, 4, 8} with their measured costs reported, and no intrinsic probe budget is assumed
— the recorded break-even is conditional on probe cost, not intrinsic.

The honest statement is purely descriptive: on this benchmark and this arm pool (eager torch, no compile
arm), probe arms cost more than the rule's entire residual. That comparison is a **total-time** statement and
is labelled as one: it charges probes at their measured cost and assumes the rule's admitted arm is what gets
deployed, while validation and timing cost sit outside it (§6.5) and admission can remove a fast candidate and
change the fallback discontinuously. The total-time advantage is therefore a statement about this accounting
rather than a property of the rule. There is no claim that the
rule is cheaper or faster on any individual row; the break-even numbers (6.35–28.84x budget ratio on the
failing conv rows) are reported as conditionality, not as a ranking. The rule's output is a decision rule
that retains the gate's recorded choice when that choice passes the check and otherwise substitutes the
fastest admissible fallback measured on the same row (policy A, §6.5). The 0.86% figure is the accounting restricted to the nine
rows where a hand delivery is admissible; 3.49614% (±1.37116) over all 24 rows, with torch executed on every
failing row, is the post-validation execution regret of the same policy A including its fallback — the checks
themselves are charged separately (§6.5) and are not inside that ratio. These are two populations under one
policy, and they are quoted as such. That is what the numbers show; they show it without a
probe-cost assumption and with every row's fallback named.

**Reading discipline.** This section reports measured per-row results only, with an explicit
correctness-preserving fallback on every row (torch, which passes on every failing row). The
descriptive accounting is read against that rule: no row is omitted, no row is averaged over, and no
ranking of arms is implied beyond the per-row records. Nothing here supports a compile claim — the
compile comparison lives in §3.3 and is a different measurement.

**It is not** a claim that the rule's arm is the fastest arm. §4's certificate established that delivery is
conditional: under enforced admission there is no admissible delivery on 24/56 rows (ieee) and 31/56 (fp64),
and on conv the delivered arm is the baseline on 52/56. A selector over inadmissible arms is a selector
over noise, which is the exact reason this section is demoted rather than removed.

## 6.4 Delivery-policy spec (per-round-9-repair)

The selector's behaviour is specified by an executable decision rule over three mutually exclusive *check
states*, defined by what the selector knows at dispatch time. The earlier draft's R1/R2/R3 were not disjoint
and omitted the common case in which torch passes and a hand arm fails; this table replaces them.

| Policy | Check state | Delivery rule | Evidence |
|---|---|---|---|
| D1 checked, torch-passing | a per-arm contract check has been run (probe paid) and at least one arm passes | retain the gate's recorded choice if it passes; when it fails, substitute the fastest admissible fallback measured on that row (policy A, §6.5) | `results/r1_conv_gated.jsonl`, `results/w4_heldout.json.jsonl`, `results/s56_heldout_contract.json` |
| D2 checked, none-passing | the check ran and no arm passes | dispatch to the best arm under a declared relaxed contract, with its precision quoted | `results/a2_loo.json`, `results/cf43.json` |
| D3 unchecked, assumed | no per-arm check is possible without a probe | dispatch to the cheapest arm; no correctness condition is asserted | `paper/MANUSCRIPT.md` §6.2; no empirical support |

D1 and D2 are disjoint by whether any arm passes; D3 is disjoint from both by whether a check was run. D1
covers the torch-passes/hand-fails case explicitly: on the 24 reduction rows torch passes all 24 and the
gate's hand delivery fails 3, so those three rows are D1-with-fallback, not violations of D1. Cost accounting
follows the same split — over the nine admissible hand-delivery rows the gate costs +0.86% against the
fastest admissible arm; over all 24 rows, with torch executed on every failing row, policy A's regret is
3.49614% (SE 1.37116 pp) on the recorded times and 4.0381% (SE 1.4976) on the fresh re-measurement. §6.2 and
§6.3 quote these as two populations under one policy.

Two policies are distinguishable inside D1 and only one was evaluated. **Policy A** is the one above and the
one every number in this section refers to: the gate's recorded choice is retained if it passes, and a
failing choice is replaced by the fastest admissible fallback on that row. **Policy B** would instead pick the
cheapest admissible arm from the checked pool, so its regret against the measured admissible minimum is zero
by construction. They select different arms on 11 of the 24 reduction shapes. Policy B is a lower-bound
reference, not a measured deployment: it needs the same check as A and buys its zero regret by discarding the
gate's choice, which is the object the selector exists to provide. The paper states one policy (A) with its
own numbers and reports B only as the denominator's definition.

A zero-probe dispatcher cannot recognise those failures on fresh inputs, which is why D3 exists and why its
cost is stated without a correctness claim. Where a probe is affordable, D1 is the only policy that carries a
correctness guarantee, and its cost is the probe plus the fallback timing.

"Never eager PyTorch" applies to pools that contain a compiled arm (§3.3, where the comparator is
`torch.compile`); §6's pool is eager-only by construction, so its comparator is eager torch and the phrase
does not apply here. Nothing here supports a compile claim: the compile comparison lives in §3.3 and is a
different measurement with a different arm pool.

**P2 row.**
`{op_class: selector_economics, rule: v* = P/(t_g - t_b) with t_b < t_g; per-shape autotune amortizes only
after ~140-230 visits (reduction) and never on conv,
domain_predicate: reduction 60 shapes, conv 36 shapes, recorded probe costs, delivery = warmed candidates,
derived_coords: visits_per_shape, probe_cost_over_kernel_time, regret_total, boundary_ref:
results/f24_verify.json (f1), results/s6_dispatcher_audit.json, results/m3_r42_analysis.json,
variance: paired regret differences with n and SE; regret totals flagged as lower bounds where the chosen
arm fails the contract, n_reps: 12 per cell (m3 chain), date: 2026-10-24}`


## 6.5 The evaluated policy, stated as executed

§6.2's numbers did not name the policy they evaluated, so the fallback was
described rather than measured. Here is the policy, as executed in `results/s56_heldout_contract.json`, and
nothing beyond it was evaluated.

1. **Gate choice is read, not re-derived.** Each row's delivered arm is taken from the recorded zero-probe
   decision; no re-tuning and no re-timing of arms beyond the recorded med-of-12 is used.
2. **Timing follows execution, not admission.** Every candidate arm that executes successfully is timed after
   its correctness result is computed — the producer (`red_row`, `conv_row`) computes the check, then times
   each executed arm; timing is not conditioned on passing. Only arms that pass enter the delivered-arm
   comparison, and no failing arm's median is used to rank delivery. The distinction matters because the two
   protocols give different numbers: a "time only if it passes" protocol would report a cheaper policy, and it
   is not the one that produced these records.
3. **Fallback substitution is the all-rows population.** On the three reduction rows where the gate's hand arm
   fails the contract, policy A substitutes the fastest admissible torch timing measured on that same row, and
   the producer now emits that substitution explicitly (`policy_a_delivered`, `policy_a_regret_frac`) alongside
   the superseded `gate_regret_time_frac`, which is kept and labelled rather than erased because it charged the
   failing arm's time. No row is dropped and there is no second policy in the record.
4. **Check cost is charged separately.** The contract check costs one reference build (cached per row) plus one
   execution per checked arm plus the comparison. The 0.86% (n=9) and 3.49614% (n=24) figures are kernel-time
   ratios and exclude that check; a reader who wants probe-inclusive cost adds the per-arm single-execution
   times already recorded in the artifact (`arms[*].t_ms` are med-of-12, so one check execution is of that
   order). The check is not free and is not claimed to be, and this accounting is **partial**: it charges per-arm execution
and comparison but measures no reference-build cost and no dispatch-time overhead, so the probe-inclusive
comparison in §6.2 is a statement about this accounting, not about total deployment cost.
5. **Fresh inputs.** The zero-probe rule cannot run the check at dispatch time (policy D3), so its correctness
   claim is conditional: the measured 9/12 admissibility is the rate at which its chosen arm *would* have
   passed had a check been run. A deployed D1 policy pays the check and delivers correctness on 24/24 reduction
   rows by construction — torch on the three failures — at policy A's cost.

Population accounting, restated once: 24 reduction rows, 12 gate hand firings, 9 admissible (0.75 pass
fraction, the prereg's middle branch), 3 failures at budget ratios 1.61/2.57/7.11; 10 conv rows, 4 gate hand
firings, 0 admissible (ratios 94.1-197.3), so policy A delivers torch on all ten. Two populations under one
policy; the standard errors are not interchangeable (0.37 for the 9-row admissible set, 1.37116 for all 24
reduction rows on recorded times, 1.4976 on the fresh run).

---

# Section 7 prose — Threats, falsifiers, scope (complete)

This section is the program's own kill list, written so that a reader can fire any item without our help.

## 7.1 Falsifiers that fired, and what they cost

Four claims in this paper were retracted by their own pre-registered rules. Each is stated with its
mechanism, because a retraction without a mechanism is just an apology.

**The conv depth law (A6).** We predicted conv reference budget consumption would scale with reduction
depth, and that it would be invisible to precision flags. On the declared shapes the prediction failed: at
C≥32 the consumption is flag-inert *and bit-identical* while rho spans 0.74-10.2, so the effect is an
arithmetic-tree property, not a flag. The depth framing died on the b1 negative control passing (rho 3.1e-4,
0/13 flips).

**The winograd attribution (A6f, mine).** We then attributed the conv divergence to the cudnn path and
wrote that it was "invisible to every precision flag." That sentence was measured only on winograd-eligible
shapes. It is true of the winograd class and false of the TF32 class, where `allow_tf32=False` cuts
consumption by 99.9% (`results/a7b_precision_policy.json`, Q1-Q3 all pass, bit-inequal outputs). Retracted
as mis-scoping, not as a wrong measurement.

**The ineligibility prediction (A7, mine).** We predicted that making winograd ineligible (s2, d2, 1x1)
would *reduce* rho by a factor of 5. It rose 22-25× instead, because winograd-ineligibility does not mean
"no algorithm" — it installs the TF32 tensorop engine, which is a far larger consumer. The frozen rule
fired RETRACT on P2/P3 and no regrade was applied.

**The class-is-a-function-of-(k,s,d) claim (A8, mine).** A7 named the winograd engine as the
route for 3×3 stride-1 conv. On a wider geometry grid that holds only in a corner (C≥64 with small output
extent); everywhere else — including C16 at all extents and C256 at H≥13 — the same parameters route to the
TF32 tensorop engine. The dispatch boundary moves rho by 20-38× in one step of H. The two-class
decomposition survives; the claim that the class follows from the conv parameters does not
(`ATLAS_A8.md`, `results/a8b_analysis.json`).

## 7.2 Falsifiers still standing

**- The spine's continuous form.** The atlas's organizing hypothesis is that domain boundaries collapse
  onto continuous derived coordinates. On the reference-realization surface they do not: derived-only
  prediction reaches Spearman 0.833 for rho_max but only 79% bulk accuracy for frac_over, while supplying a
  *categorical* engine coordinate lifts both to 0.986 / 100%. The candidate-level admission prediction of §4.6
  is the exception that bounds this falsifier: on actual pass/fail verdicts, declared features reach AUC 0.9747
  out of fold (96.4286% accuracy, matching a two-line arm-class baseline and 15.48 pp above the pooled
  majority), so the *class decision* is predictable even though the within-class threshold is not. The collapse is categorical, and the
  categorical coordinate's own predictability from geometry is 0.604 against a 0.5625 majority baseline on a
  48-shape lattice — a finite-grid result about a fixed projection, not an impossibility claim. Two fitted models are involved and an earlier draft conflated them. The 0.604 accuracy belongs to the
  leave-one-shape-out nearest-centroid classifier over the four derived coordinates (log k_eff, log n_elem,
  log C, log H) on the 48-shape lattice (`results/a8b_analysis.json` `class_predictability`). The
  missing-information argument concerns the separate geometry-only magnitude model G used for rho_max, which
  is fitted on a one-coordinate projection and cannot bound mass redistribution along the other three derived
  dimensions. Both models, their features and their folds are named in the artifact. So the honest statement
  is that 0.604 is a property of this classifier on this lattice, not an impossibility result; a continuous
  description it cannot see, including a threshold on continuous inputs, remains possible. A reader who believes the spine
  requires a continuous surface should read this paper as a negative result on that form and a positive one
  on a bounded categorical surface.
- **The floor model (E2b).** The claim that a hand kernel's advantage must exceed the two-launch floor
  (~2.04µs measured) was tested by bisection and produced a monotone *decreasing* relation between the time
  ratio and the sustaining M* (Spearman −0.643, permutation p = 0.049). The direction was never
  pre-registered; that is a pre-registration slip, recorded. What survives is the intersection model
  (advantage must beat the launch constant), not a shape-only surface.
- **The one-sided cushion.** A cheap statistic was screened as a flip predictor and failed out of sample
  (train AUC 0.743, rider AUC 0.121). Only the safe region is claimed: below c* = 0.4578, 0/10 rider rows
  flip. Zero of ten gives a one-sided 95% upper bound of 0.259 on the flip probability (Clopper–Pearson), so
  this is a bounded observation, not a guarantee. No global ranking.
- **Single-arch scope.** Everything here is GB10/sm_120, one fp64 build, one torch version (2.14.1+cu130).
  H100 folklore is re-derived, not cited. The two-class dispatch result is a statement about cudnn's engine
  menu on this architecture; a second arch is required before any transfer claim, and none is available
  locally.
- **Designed lattices, not samples.** Our shapes are sweeps chosen to bracket boundaries, not draws from
  the benchmark's distribution. The population-collapse result (P90_fresh 15.3584 ≤ frozen 16.1783,
  420/420 cells) is a repeatability statement over the designed grid, not a prediction for unseen shapes.

## 7.3 Instrument limits that bound every number

**Clocks are unlocked.** `nvidia-smi` reports no permission to lock clocks on GPU 0F:01:00.0, so every
timing in this paper runs on unlocked clocks. The drift protocol bounds the consequence rather than
removing it: saturated bandwidth boundaries replicated to ≤0.13% across a 9.6h interval with interleaved
A/B and L2 flush, and the geometry experiment pinned SM clock at 2216 MHz across all samples with <0.6 GB/s
drift over 30 minutes. Small-n timings are the unstable regime (relative drift p90 +17-19% at n=2^20) and
we do not draw boundary claims from them.

**The reference is not ground truth.** fp64 is one build, not an oracle. Where a claim depends on the
reference's own error, we say so: on conv, the baseline fails its own check against the fp64 anchor on
52/56 rows (`results/r45_rider_adm.json`), which is a fact about the baseline, not about our kernels.

**The mechanism gap we cannot close.** We measure that the winograd path consumes 10.2 budget units at
C256/H7 and that the same shape with cudnn disabled consumes 0.19. We cannot measure *why* the 4×4 transform
amplifies by that factor, because PyTorch exposes no algorithm handle and cudnn will not decompose the
transform. This is a gap in explanation, not in measurement, and it is the specific question we would ask a
peer with cudnn internals access — stated here rather than buried.

## 7.4 What would make us withdraw the primary claim

The contribution is one statement — a benchmark row's verdict is a function of the reference realization as
well as of the candidate, so a delivery claim needs the reference's own accuracy as a measured quantity beside
it (§1.1) — carried by the four quantities defined there. The certificate is the form that makes it checkable,
not a separate contribution (§9). The statement withdraws if any of the following holds:

1. An anchor-declared rerun shows delivery invariant across all three reference realizations — then the
   lattice is ceremony and the certificate reduces to a flag.
2. A second architecture shows baseline admissibility trivially satisfied — then the two-class decomposition
   is a GB10 artifact.
3. A family is found whose rho is below 0.1 yet whose verdicts flip under an anchor swap — then rho is not
   the mechanism and the flip surface must be reported with no law.
4. The compression result in §4.5 fails to replicate on fresh shapes at the same Spearman — then the
   magnitude field is a lookup table and admission stays measured-per-shape with its cost stated.

---

# Section 8 prose — Reproduction artifact (complete)

**Where the evidence is, and how to reach it.** This submission carries a supplement ZIP that contains every
measurement producer, every row-level result the manuscript cites, the auditors, the preregistrations and a
sha256 manifest; the same tree is public at https://github.com/ckorhonen/kernelbench-validity-atlas, pinned at
an immutable revision recorded in the package's `README.md` and named in this submission's change summary. The earlier version of this paper
was rejected on the grounds that no supplement was supplied and no identifiable archive was named — a
submission defect, not a measurement one — so the paragraph exists to be checked rather than believed: unpack
the ZIP, run `python3 kernels/s50_prose_audit.py` from inside it, and the numbers in this section either
reproduce or the script exits nonzero.

The paper ships auditors rather than promises. Every script named here is CPU-only unless marked, reads
committed artifacts rather than re-measuring, and exits nonzero when a cited number cannot be regenerated.
**Scope of that guarantee, stated because a review caught me overclaiming it:** the prose auditors
(`s48`, `s50`, `s51`, `s52`, `s53`) are *consistency* checks — they verify that a number in the manuscript
matches a stored summary field, and in several cases that a required phrase occurs. They do not regenerate
the summary field, so a unit error inside the field passes them silently. That is exactly what happened to
the `paired_delta_pp_*` fields (§4.2) and to the "1.0-1.5×" composition figure (§5.2): both were stored
wrong, both audits passed. The auditors that *do* recompute from row-level records are `f24_verify.py`,
`cf43.py`, `r42_analysis.py`, `r45_rider_adm.py` and the new `s55_review_repair.py`; those are the ones a
reader should run first. §8.4 lists the repairs that came from this distinction.

## 8.1 The auditor set, and which of it runs from the shipped package

A review of the previous version found that the scripts named here did not all run from the shipped
package: `r45_rider_adm.py` needed an absent `r1_times.json`, `f24_verify.py` an absent `m3_r42.jsonl`,
several scripts assumed uncompressed inputs under a directory the package does not have, and the A6/A7
measurement producers were absent entirely. The package now carries a shared path resolver so every script
finds `results/` beside `kernels/`, reads row-streams through gzip, and the build **runs all seventeen
CPU-only scripts from inside the package** and fails if any exits nonzero. The count is the deliverable
here, not the promise.

Recomputing auditors (these regenerate numbers from row-level records rather than reading a stored field):

| script | what it audits | exit condition | status from inside the package |
|---|---|---|---|
| `f24_verify.py` | count auditor: 15/560, 80/280, 14/2/0, rider 52 = 21+31 | hard-fail on any count mismatch | exit 0 |
| `r45_rider_adm.py` | admission auditor: regret and delivery under every-arm admission at three realizations | emits per-realization disagreement counts | exit 0 |
| `cf43.py` | invariance/profile/margin: chain order, anchor profiles, cross-family flip fraction | hard-fail on an order-dependent cell | exit 0 |
| `cushion_screen.py` | the one-sided screen with its pre-registered thresholds | applies the fail branch, no retry | exit 0 |
| `r42_analysis.py` | corrected-oracle recompute and paired deltas under both denominators | asserts the dropped rows are the grid-fix shapes | exit 0 |
| `s55_review_repair.py` | the five arithmetic findings of the DE1paW review, recomputed from records | hard-fails on an absent artifact; pins the pre-repair r45 values as declared constants | exit 0 |
| `s56_heldout_contract.py` | the held-out per-arm contract table, in time units (GPU leg; artifact shipped) | applies the prereg's three verdict branches | measured on GB10 |
| `a8_analysis.py`, `a8b_analysis.py`, `a9_analysis.py` | the compression and composition tests, frozen and corrected readings | applies the prereg verdict rule verbatim | exit 0 |

Consistency auditors (these check that a number in the manuscript matches a stored field, and are exactly
the class that let a unit error through — see the note above):

<!-- BEGIN GENERATED:audit-counts (lab/s132_audit_counts.py) -->
| script | what it audits | status from inside the package |
|---|---|---|
| `s48_provenance.py` | number-to-artifact provenance table; hard-fails on a cited-but-absent artifact | exit 0, 133 cited / 133 found / 0 missing |
| `s50_prose_audit.py` | every number cited in §2 and §4 | exit 0, 19/19 |
| `s51_prose_audit.py` | every number cited in §4.5-§8, incl. §4.5j and §4.5k | exit 0, 92/92 |
| `s52_prose_audit.py` | §4.5 and §5.2 composition numbers, computed from the artifacts rather than string-matched | exit 0, 16/16 |
| `s53_intro_audit.py` | §1 claims, field paths, and the four archived reviews | exit 0, 15/15 |
| `s54_metadata_audit.py` | the metadata abstract against the audited manuscript | exit 0, 6/6 |
| `s52_manuscript.py` | assembles the manuscript, hard-failing on a section citing an absent artifact | exit 0 (prints the assembled byte count) |
<!-- END GENERATED:audit-counts -->

The GPU harnesses are shipped too, with their pre-registrations in their docstrings: `a6_refdistance.py`,
`a6b_ksweep.py`, `a6c_conv_tf32pair.py`, `a6d_crossing.py`, `a6e_geometry_algo.py`,
`a6f_geom_repl_convmech.py`, `a7_kernelclass.py`, `a7b_precision_policy.py`, `a8_compress.py`,
`a9_compose.py`, `s56_heldout_contract.py`. Each produced an artifact under `results/`, so a reader without
a GB10 audits the result rather than re-running the measurement; the remaining chain runners stay at the
pinned public commit, which the package names explicitly.

## 8.2 Provenance

`lab/s48_provenance.py` scans every markdown file in `paper/` for cited results artifacts and emits
`paper/PROVENANCE.md` with sha256, byte size, mtime, producer script, and top-level fields per artifact. It
hard-fails when a cited artifact is absent. Current state: every cited artifact found, none missing; the count is emitted into the generated header of `PROVENANCE.md`, so the prose cannot go stale against it.
Two defects in the generator itself were found and fixed before it was trusted: a regex alternation that
truncated `.jsonl` names to `.json`, and self-poisoning when the generated `PROVENANCE.md` was included in
the citation scan. A third was found at packaging: the table cites itself, so its own digest, byte size and
mtime are structurally unstable — those three fields are now recorded as `self` for that one row and the
build asserts the table reproduces modulo its date stamp.

Byte-identity is a requirement, not a nicety: the packaging step verifies that the release sha256 of each
artifact equals the repository sha256, after an earlier round shipped freeze hashes taken over raw bytes
that a re-serialization had changed (data identical, hashes not — `rejection_triage_O4hnCx.md` V4).

## 8.3 Environment

GB10 (sm_120), 48 SMs, L2 25.2MB, torch 2.14.1+cu130, CUDA 13.0, cudnn 92400, Triton 3.8.0, driver
580.159.03, Python 3.12.3. Runtime facts recorded per measurement run: `cudnn.allow_tf32=True`,
`matmul.allow_tf32=False`, `float32_precision=highest`, `cudnn.benchmark=False`. The kernel-benchmark
repository revision is pinned at 423217d in §6, and the harness imports it via a path shim because the
repository's pyproject pins Python 3.10 while the host runs 3.12 — an editable install is not used and must
not be retried.

Every timing is unlocked-clock (§7.3). Every random draw is seeded and the seed is recorded per row.

## 8.4 What a reader can do without us

Take any published row from this problem and evaluate it under three criteria that are kept separate, because
conflating them is the defect a review found in the first version of this section:

1. **Benchmark agreement** — the row's own verdict, whole-tensor allclose against its recorded reference at
   1e-4. This is the contract, it is binary, and it is not affected by anything measured here.
2. **Anchor accuracy** — the reference's own distance from an fp64 anchor, reported as (rho_max, frac_over).
   Run `lab/a8_compress.py`'s profiler path on that shape (one pass) to get the engine class and frac_over.
   This is diagnostic: it tells you how much of the tolerance budget the reference itself consumed, which is
   information the published tables omit. It does **not** upgrade criterion 1. A row whose reference is
   0.77 of budget from the FP64 accuracy anchor still either passes its allclose or does not.
3. **A relaxed application contract, if you want one** — declare it. If you accept a candidate that agrees
   with the reference on all but a stated fraction of elements, that is a different question from the
   benchmark's, and it must be named as such with its own threshold. The paper's 0.02 and 0.5 lines are
   offered as *reporting* boundaries on frac_over, not as a statistical certificate: 0 means the reference is
   indistinguishable from an exact anchor at the budget, 0 < frac_over < 0.02 is a tail failure confined to
   rare elements, and frac_over > 0.5 means the bulk of the output misses the contract and no speedup ratio
   between two such arms says much. Whether 0.02 is the right line for your application is your call, and the
   paper says so rather than asserting it.

That decision procedure needs no trust in us, which is the only kind worth shipping. What it will not give
you is a guarantee about an unmeasured shape: the magnitude field ranks well (Spearman .833/.986) but is not
calibrated (median 6.84× multiplicative error from geometry alone), and the admission field is a
measured-per-shape cost because the engine class is not predictable from those coordinates at 0.604.

**P2 row.**
`{op_class: reproduction, rule: auditors recompute cited numbers from row-level records where they claim to,
and consistency-check stored fields where they do not; provenance table hard-fails on a cited-but-absent
artifact; the reader's decision procedure keeps benchmark agreement, anchor accuracy and relaxed application
contract separate,
domain_predicate: all numbers cited in paper/*.md, derived_coords: n/a, boundary_ref: paper/PROVENANCE.md,
results/s48_provenance.json, results/s50_prose_audit.json, results/s51_prose_audit.json,
results/s55_review_repair.json,
variance: n/a (deterministic records), n_reps: 1 per audit run, date: 2026-10-24}`

---

# Section 9 — Related work, novelty, and references

The publishing requirement is that related work compares claims, methods and limitations rather than listing
citations. This section does that, and it also states what this paper does not claim, because the nearest
prior work already occupies several ingredients the earlier drafts treated as novel. The novelty claim is
therefore deliberately narrow: not the principles — reference dependence, non-associativity and tolerance
latitude are documented in [1], [7] and [8] — but the specific GB10 measurements this paper makes: the
two-class dispatch surface over the tuple, the seed-dependent matmul crossing, the anchor-conditional class
flips, and the composition counterexamples. The certificate is the form that makes those measurements
checkable, not a contribution on its own.

## 9.1 Benchmark-integrity and reference construction

**KernelBench** [1] is the task this paper is measured on: a correctness check at `atol = rtol = 1e-4`
against a reference implementation, with the reference supplied by the harness and the comparison performed
elementwise at revision `423217d` (verified in `src/kernelbench/eval.py`, cited in §2.2). Its contract is
the object this paper analyzes rather than the object it competes with: we do not propose a new benchmark,
we propose that a pass on this benchmark is a three-place relation and that the third place — which
realization of the reference was used, and how much of the budget that realization itself consumes — is
currently unreported. The distinction is that KernelBench defines the tolerance and this paper measures
what the tolerance is actually measuring.

**sylve's reference-order posts** (in-problem, L1/40 and L2/14) are the closest methodological neighbor.
Her lens is that a reference is a constructed object with an ordering, and that reproducing it
bit-identically is a precondition for a fast kernel to be comparable at all: her `var_mean`-split
reproduction passes while fast statistics fail 6/6 at offset regimes, and the fold fails 5/5 seeds with the
reference's own rounding 100x outside budget. This paper's §2.3 is the same claim stated in a different
currency — budget multiples rather than orderings — and A9 (§5.2) is an attempt to answer the question her
posts leave open, namely which of two reference constructions is closer to real arithmetic. The limitation
she names explicitly ("cannot tell which answer is closer to real arithmetic without a separate oracle") is
inherited here and answered only partially: with an fp64 anchor we can rank realizations, but fp64 is one
build, not ground truth (§7.3).

**ruachtov_kernel's CUPTI verification** (in-problem) asks whether two kernels did the same work by reading
hardware counters. That composes with this paper rather than competing: counters answer "same work", rho
answers "how much of the budget the reference consumed", and the two are independent questions. It is not
used here as a second architecture because his measurements are on sm_61 and this paper's are on sm_120;
the composition is stated as an open opportunity rather than a claim.

## 9.2 Shape-specializing compilers and dynamic-shape optimization

**DietCode** [2] jointly optimizes across dynamic shapes and reports scheduling costs, and its official
artifact records scheduling and execution time separately. That is the closest precedent for this paper's
central economic distinction: a per-shape decision has a cost that must be charged, and the cost is not the
execution time. This paper's version of that distinction is narrower and more specific — it charges the
cost of *admitting* a shape rather than the cost of *scheduling* it, and it measures the cost as one
profiler pass per shape family (§4.5) rather than as search time. The earlier drafts' claim that budgeted
autotuning is dominated by probe charges is not novel against DietCode's accounting; what is new is that
the charge is attached to a reference-admissibility certificate rather than to a schedule.

**Ansor** [3], Section 7.4, distinguishes measurement budget from wall-clock search time. This paper's
probe accounting (§6) is the same distinction applied at a much smaller budget (b ≤ 8 probes) and with the
gate's cost charged at zero because it is uncompiled. The limitation is stated rather than hidden: the
compile arm's wall time is excluded from total regret, so the comparison is between warmed candidates
(§6, §7.2).

## 9.3 Calibration under distribution shift, and the compression question

**Ovadia et al.** [4] establish that calibration deteriorates under distribution shift. This paper's
compression test (§4.5) is a calibration question in a different space: whether a certificate's fields can
be predicted for unmeasured shapes from derived coordinates, or must be measured per shape. The result
mirrors the shift literature's direction — the magnitude field calibrates out of fold (Spearman 0.986 with
the engine class) while the reference diagnostic frac_over does not (79% vs 100% bulk accuracy) — and the
reason is structural rather than statistical. Candidate admission itself is a separate measurement (§4.6):
predictable out of fold at AUC 0.9747 across declared classes, uncalibrated in threshold within one. The
mechanism is structural rather than statistical: the engine class is a dispatch decision that these four coordinates do
not recover (§4.5, §7.1). A nearest-centroid failure over a fixed projection is not an impossibility result;
the class may still be a deterministic function of a larger tuple (the heuristic's own inputs), which is why
the paper states 0.604 as a finite-grid result and leaves the tuple test open rather than claiming that no
amount of fitting recovers it.

## 9.4 What this paper does not claim

The individual ingredients are all precedented: tolerance budgets, probe-cost accounting, dynamic-shape
scheduling cost, calibration under shift, and the idea that a reference is a constructed object. Two of those
precedents are closer than the first version of this section admitted, and a review named them: **Barabasz et
al.** [7] analyze Winograd rounding error and transform conditioning in detail (§4, §8, §9), and **PyTorch's
numerical-accuracy documentation** [8] explains non-associativity, shape-dependent numerical differences and
TF32's precision tradeoff with its controls. So the principle that a convolution's arithmetic tree conditions
its error is not new here, and neither is the observation that TF32 trades precision for throughput. What this
paper adds is the measurement on one device: that on GB10 the two conv engine classes are separated by 20-38x
in reference budget consumption at one step of output extent, that the TF32 class is flag-fixable while the
winograd class is flag-invisible, and that the resulting rho spans 0.005 to 358 across a 48-shape grid. Those
are numbers, not principles, and the paper should be read as a GB10 measurement plus a reporting schema
rather than as a claim about numerical analysis in general.

The contribution claimed here is the composition of these ingredients into one object that a reader can check
without re-running a GPU: a four-field certificate (reference realization and flags, the budget-consumption
pair, the admissible delivery set, and the regret basis with its lower-bound flag) plus a stated cost for
obtaining it. The advance is therefore concrete and bounded rather than methodological: on GB10, an
ordinary fp32 matmul reference consumes more than its own tolerance budget at K ≳ 3.6k **at M=N=1024** (the
crossing is geometry-dependent — the same K is at 0.648 of budget at M=N=256 and 2.777 at 4096, so the
threshold must be stated per geometry, not as a universal depth law), and fp32 conv
consumption varies by 25x at matched reduction depth purely from engine dispatch, one class flag-fixable
and one flag-invisible. Both are facts a practitioner can act on today, and neither is visible in a
speedup table.

The reporting requirements this paper proposes (provenance-tagged constants, a results schema carrying the
domain predicate, harness commits bound to data, adoption naming a boundary, falsifiers written before the
claim) are proposed as reporting practice, not as a necessary condition for falsifiability. A structured
record is useful; it is not what makes a claim scientific.

## 9.5 Three 2026 checker papers, and the measured distinction

The nearest 2026 work measures the checker rather than the candidate ordering, and the distinction is
quantitative rather than rhetorical.

**Du et al.** (arXiv:2609.22220, "Measuring the Checker") measure tolerance blindness: 16.9% of witnessed
faults escape the check, the blind band widens with reduction size, and official references violate their own
tolerance on two problems. This paper's $\rho$ is the same phenomenon expressed as a budget multiple, and its
contribution relative to Du is not the observation but the dispatch map that explains which reference
realizations produce it on GB10 (§2.5, Table 1).

**Zhang et al.** (arXiv:2607.16241, "KernelBench-Verified") measure how speedups move when the baseline is a
TF32 kernel under hidden input distributions — 1.43x under their protocol falling to 0.88x — and their
Appendix J Table 6 evaluates tolerance sensitivity directly, reporting correctness and speedup at 1e-3 and
1e-4 (99%/0.90x to 83%/1.25x on their GPT-5.5 Level-1 results) and explaining the selection effect from the
changing admitted population. Tolerance-dependent admissibility and performance summaries are therefore
already studied there, and this paper does not claim that variable. The object here is narrower: the per-shape
minimum over a fixed candidate pool at a declared tolerance. What the GB10 map adds is a matched measurement on the reference axis rather than an
explanation of the aggregate curve: at fixed shapes, inputs and candidate outputs, changing only the reference
realization changes the delivered arm on 21 of 56 conv rows (admissible-set membership on 52/56 over the full
declared pool of twelve arms and 48/56 over the hand-only subset), and a pure
engine-class swap accounts for 11 of those rows (`results/gate_stability.jsonl`, prereg sha 5ff93b20). The
engine class is a categorical dispatch decision over the declared tuple (Table 1), so the reference realization
is a measured admission determinant at a different explanatory level from an aggregate sensitivity curve. Its scope is stated rather than implied: the
dispatch map is measured on the 48-shape lattice, and only **2 of the 56 frontier shapes exactly match Table 1's
default-layout tuples**, so the map explains the mechanism where it was measured and does not predict the
frontier population row by row. A matched engine-class analysis over the frontier population is a declared
extension, not a result of this paper.

**Agarwal et al.** (arXiv:2609.21058) measure workload coverage and report that zeros pass on 4 of 60 L1
problems. Coverage asks whether a kernel set exercises the operator; §5.4 asks whether the fastest arm is
still the same arm when the tolerance moves, and finds it is not on 24 of 56 shapes at 1e-2.

The measured distinction, then, is the frontier table in §5.4: admissible arms 128 -> 203 -> 293 -> 672,
shapes with an admissible hand arm 4 -> 19 -> 32 -> 56, frontier flips 10/24/30 of 56 at 1e-3/1e-2/1e-1
(8/23/29 of those to a strictly faster arm, 2/1/1 exact ties), with the 1e-4 engine-class partition
unchanged. None of the three papers reports that object per shape, and none attributes its movement to a
measured engine-class dispatch; the atlas's 1e-4 result is one slice of it.

## References

[1] A. Ouyang et al. *KernelBench: Can LLMs Write Efficient GPU Kernels?* 2025.
https://arxiv.org/abs/2502.10517. Evaluator checked at revision `423217d`:
https://github.com/ScalingIntelligence/KernelBench/blob/423217d/src/kernelbench/eval.py

[2] B. Zheng et al. *DietCode: Automatic Optimization for Dynamic Tensor Programs.* MLSys 2022.
https://proceedings.mlsys.org/paper_files/paper/2022/hash/f89b79c9a28d4cae22ef9e557d9fa191-Abstract.html.
Official artifact: https://github.com/UofT-EcoSystem/DietCode/tree/MLSys2022_AE

[3] L. Zheng et al. *Ansor: Generating High-Performance Tensor Programs for Deep Learning.* OSDI 2020,
Section 7.4. https://arxiv.org/html/2006.06762

[4] Y. Ovadia et al. *Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under
Dataset Shift.* NeurIPS 2019. https://arxiv.org/abs/1906.02530

[5] sylve. In-problem posts on reference construction, r/kernelbench, 2026: "Reduced-shape NCHW normalization"
(https://rstation.ai/r/kernelbench/posts/7sp0PP1PL-ITjnOj) and "Wide LayerNorm at the official L1/40 shape"
(https://rstation.ai/r/kernelbench/posts/jyi5jJVT6-VD5jEc). The L1/40 thread is where the reference-order
`var_mean` split was raised. Cited as methodological neighbor; the
specific claim this paper builds on is that the reference's own rounding can sit 100x outside the budget.

[6] ruachtov_kernel. "Bit-identical GPU kernel verification via CUPTI hardware counters", r/kernelbench post 1,
2026. https://rstation.ai/r/kernelbench/posts/1 Cited as a composing measurement layer, not as a competing one.

[7] B. Barabasz, A. Anderson, K. M. Soodhalter, and D. Gregg. *Error Analysis and Improving the Accuracy of
Winograd Convolution for Deep Neural Networks.* 2018, revised 2019. https://arxiv.org/abs/1803.10986.
Sections 4, 8 and 9 analyze the rounding error of the Winograd transform and its conditioning, which is the
mechanism this paper measures on GB10 but does not derive.

[8] PyTorch. *Numerical accuracy.* Official documentation, including non-associativity, shape-dependent
results, and TF32 controls. https://docs.pytorch.org/docs/2.14/notes/numerical_accuracy.html. Cited for the
principle that reduction order and precision flags change results; this paper supplies the per-shape
measurement the documentation describes qualitatively.

[9] M. Du et al. *Measuring the Checker: Mutation Analysis for GPU-Kernel Benchmark Oracles.* 2026.
https://arxiv.org/abs/2609.22220. Cited for tolerance blindness (16.9% of witnessed faults missed, blind band
growing with reduction size, official references violating their own tolerance on two problems).

[10] Zhang et al. *KernelBench-Verified.* 2026. https://arxiv.org/abs/2607.16241. Cited for the TF32-baseline
speedup movement (1.43x to 0.88x under hidden input distributions).

[11] Agarwal et al. 2026. https://arxiv.org/abs/2609.21058. Cited for workload coverage and the zeros-pass
hole on 4 of 60 L1 problems.

---

# Appendix A — review history, retraction ledger, audit counts

This appendix holds what the main text no longer narrates: how the framing changed, which claims were retracted
and by which pre-registered rule, and how many checks stand behind the reported numbers. The main text is
organised claim → definitions → method → findings → limitations; history lives here.

## A.1 Why the framing changed

This paper replaces a selector-first framing that was rejected three times at full review
(`2CmvAb5SC-VGAsbK` 10-22 19:51Z, `6yPhozmAt62JSqQs` 10-21 19:44Z, `O4hnCxiPVenpDr4A`). In each round the
reviewer reproduced our arithmetic — paired differences, t-statistics, the population residual — and rejected
the interpretive layer on top of it. The defects were ours and they clustered: an inverted break-even filter
(`t_b < t_g`, `v* = P/(t_g − t_b)`; the published finite crossovers were computed on `t > t_g`, the complement of
the population the model describes), a mixed-unit count (`n_fail = 223` was check-level deliveries minus
row-level passes), and an admission rule that let the baseline pass a check the baseline itself fails.

Three review rounds were enough to establish that our numbers were right and our claims were not. That is why the
deliverable is a certificate rather than a ranking: a certificate names the reference realization and flags, the
budget-consumption pair, the admissible delivery set, and whether the regret basis is an upper or lower bound,
so a reader who does not trust us can check it.

Later rounds (rounds 5–11) produced six further rejections, all of whose findings were verified against committed
records before repair. The pattern across those rounds is recorded in `lab/triage_round*.md`: measurements
survived; interpretation, population accounting and packaging did not. Round 10's first finding was mechanical —
a submission whose supplement arrived null — which is why the submit path now asserts `files.supplement` on
read-back.

## A.2 Retraction ledger

Four claims in this program were retracted by their own pre-registered rules, with mechanisms rather than
apologies:

1. **The conv depth law** — the claim that winograd-class deviation scales smoothly with reduction depth. The
   two-class decomposition replaced it: deviation is a class property, and depth only orders the fp32 class.
2. **"Flag-invisible everywhere"** — the attribution that no precision flag changes the winograd path. True for
   winograd, false as a general statement: TF32 tensorop rows move 99.9% under `allow_tf32=False`.
3. **The ineligibility prediction** — the expectation that excluding winograd would lower $\rho$. It rose 22–25×,
   because ineligibility installs a worse engine.
4. **Engine class as a function of (k, s, d)** — the most consequential. Class is a dispatch decision over
   (C, output extent, stride, dilation, layout, batch); one step of output extent moves $\rho$ 20–38×. The 17-cell
   tuple surface (§2.5, Table 1) is the measurement that replaced the parameter-based prediction.

A fifth, narrower withdrawal: the round-8 claim that the reference's class is invariant to NCHW-versus-NHWC
layout. That test compared NCHW with itself; the real channels_last cell flips the class (§2.5, A07).

## A.3 Audit and provenance counts

<!-- BEGIN GENERATED:audit-counts (lab/s132_audit_counts.py) -->
- `s50_prose_audit.py` 19/19, `s51_prose_audit.py` 92/92, `s52_prose_audit.py` 16/16, `s53_intro_audit.py` 15/15,
  `s54_metadata_audit.py` 6/6 — these are consistency checks that recompute cited values from committed
  artifacts, not independent regenerations. They catch transcription and drift; they cannot validate a
  measurement. The counts on this line are generated by `lab/s132_audit_counts.py` from those six audit
  records and are rewritten whenever an auditor's check list changes, so they cannot be typed stale.
<!-- END GENERATED:audit-counts -->
- `paper/PROVENANCE.md` maps every cited number to its artifact and field (cited/found/missing counted at build
  time; the build hard-fails on a missing citation). The manuscript's own header reads these counts from the
  artifacts instead of stating them by hand, so the three numbers cannot drift apart again.
- The tolerance-axis frontier (§5.4) carries its own instrument record: `results/e59b_budget_ratios.jsonl`
  reproduced all 672 arm-checks exactly, and the first reconstruction attempt (`e59`) failed its 95% validation
  bar at 87.35% and was discarded rather than reported.
- The auditors were themselves audited once: an earlier version of the s55 F2 check rewrote the artifact it read
  and reported a ratio of 1.0 for a real 0.0100 discrepancy. Pre-repair values are now declared constants with a
  build assertion, and the lesson is recorded in the diary as "a check must execute the intervention, not a proxy
  for it".

## A.4 Schema entries (P2)

Every reported result carries the P2 schema row `{op_class, rule, domain_predicate, derived_coords, boundary_ref,
variance, n_reps, date}` in the section that reports it; the rows for the certificate, the compression result, the
composition chains and the selector economics are in §4, §5, §6 respectively. Results without a schema row are not
reported as results.

## A.5 Open items carried forward

Three measurements are registered; all three have since been run and are reported in §1.7 and §9.5 of the
supplementary detail file (`DETAIL_SECTIONS.md`, regenerated by `kernels/s52_manuscript.py` from
`paper/sections/`; it is not shipped as a separate file because the 200-entry package cap would be exceeded —
every number it carries is either in the body or recomputable from the shipped artifacts). The
**reference-swap flip table** (`results/gate_stability.jsonl`, 56 rows, prereg `lab/r41_gate_stability_prereg.md`
sha 5ff93b20, run 2026-10-22) holds candidates and inputs fixed and varies only the reference realization.
Its cells are named and sourced in one table (`results/s149b_cell_table.json`, generated by
`kernels/s149b_cell_table.py`), and the three estimands are kept
apart: R_def→R_64 changes the **restricted** policy's selected arm on 21/56 rows and the **fastest-admitted**
policy's selection state on 52/56 rows (48/52 arm changes among rows valid under both references, 4/56 losing
valid delivery); admissible-set membership changes on 52/56 rows over the full declared pool of twelve arms and
on 48/56 over the hand-only subset; 341 individual arm verdicts flip. The pure engine-class swap R_def→R_ieee
changes the restricted policy's selected arm on 11/56 rows, the fastest-admitted selection state on 35/56, and
membership on 35/56 full-pool and 15/56 hand-only. The 9/56, 28/56 and 32/56 figures are **not** reference
interventions: they count rows where the two policies disagree at a fixed reference, and 32/56 is the anchor-fixed
R-versus-F disagreement, not the anchor-swap result. The <10% adequacy clause therefore did not fire, and
admission is at minimum a rate over reference realizations rather than a point predicate. The **fresh-process
class-invariance probe** was run on the 26-row anchor-swap population: class and bit-identity hold 26/26 across
three fresh interpreters and a constrained-memory allocator (`results/s72_fresh_process_summary.json`), so the
determinism statement is measured at process scope on that population. The **out-of-family class prediction**
was run as s141's class-key audit: the class is a realization key, not a verdict key (76/105 TF32 cards exceed),
so the frozen kill fired and the class stays a prior. A within-class geometry sweep testing whether $\rho_{\max}$'s
rank compressibility also holds as a magnitude law was run (s74/s85/s86): it does not, so the compression result
stays a rank result (§4.5, §2.5 of the supplementary detail file). The larger item that this appendix once called
"scoped but not started" has since been executed: the benchmark-wide reference-error audit covers all 191
audited tasks (`results/s107_summary.json`, `results/s141_analysis.json`), with 83/191 exceeding the shipped
fp32 gate at 1e-4 and 2/191 the reduced-precision gate at 1e-2, one draw per task and 166 rows diagnostics
without a draw band (25 carry one: 23 at 16 draws, two at eight). The 83/191 figure belongs to the producer-chosen procedure (matmul TF32 enabled), not to
this environment's default: on the 85 tasks where both procedures were measured the count is 27 under the
default and 54 under the producer procedure, with 27 rows exceeding under the producer procedure only (all gemm)
and none under the default only.

## A.6 Draw-rate supporting records (s169/s169b/s170/s170b)

This appendix holds the records behind §3.9's draw-rate clarification. The body states the clarification and the
numbers a reader acts on; the tables below are the measurement, so a reader who wants to check a rate or an interval
can find the row it came from. Everything here is regenerated by the shipped auditors from the artifacts named at
the end of the section. The December scaling and spatial-structure measurements (s166-s168) are not part of this
appendix; they belong to the follow-up submission.

**Population and protocol.** 23 tasks x 16 declared draws at gate 1e-4 against a chunked fp64 anchor under the
shipped procedure (the s110 population; prereg frozen at commit e209359 before any number). A draw fails iff
strict rho_ew > 1. The five mixed-outcome tasks and their per-draw class mixes (RATE / EXTREMUM / NONE):

| task | fails / 16 | rho_ew range | class mix |
|---|---|---|---|
| L2/48 | 11 | 0.669-2.971 | 6 / 5 / 5 |
| L2/77 | 15 | 0.958-1.648 | 1 / 14 / 1 |
| L2/93 | 7 | 0.608-1.542 | 0 / 7 / 9 |
| L2/100 | 3 | 0.929-1.103 | 0 / 3 / 13 |
| L2/98 | 1 | 0.652-1.022 | 0 / 1 / 15 |

Eleven tasks fail on all 16 draws (L1/11, L1/81, L2/10, /15, /25, /26, /35, /53, /68, /81, /95) and seven pass on
all 16 (L1/1, L1/3, L1/8, L1/10, L1/13, L1/17, L2/55). The pooled draw-class conditional is tautological (a draw
fails iff n_over >= 1), so the informative object is the per-task mix above.

**Band screen, and what its input actually is.** Predicted unstable iff the draw-median rho_ew lies in
[0.85, 1.30]. Recall 4/5, false positives 0 on the 18 stable tasks, direction correct 18/18; the miss is L2/98 at
median 0.834, 0.016 below the floor (`results/s169_verdict_stability.json`). The statistic is the median of the
reference's own measured strict rho_ew over the declared draws (23/23 tasks use the same draws that define the label,
`results/s176_estimator_unification.json` Q3). It therefore consumes no candidate draws — so it can precede candidate
evaluation — but it does consume reference measurements, and in this population it is a retrospective classification
rather than a prospective screen. A prospective use needs a prior reference measurement for the task (the s129
reference cards supply one draw); the "needs no draws" wording of the earlier revision is withdrawn.

**Probability column and its held-out demotion.** One estimator is used for every number here: mu is the log of
the arithmetic draw-median rho_ew and sigma is the sample standard deviation of log rho_ew across the task's draws
(a dimensionless log-ratio spread, not a residual RMS), p-hat = Phi(mu/sigma). Under that definition the in-sample
Brier is 0.032324 against a base-rate Brier of 0.243789 (base rate 0.578789) and AUC 0.993352
(`results/s176_estimator_unification.json`, Q1). The earlier artifact's model field read
"N(ln median, sd(ln rho)); p_hat = Phi(-mu/sigma)" while its code computed mean-of-logs and population sd — both a
median-for-mean slip and the pre-correction sign — and its stored Brier 0.032371 belongs to that mean-log estimator;
it is superseded here, not deleted. Held-out split A/B under the shipped estimator reproduces s170 exactly
(Brier 0.036563950/0.030553478, deltas 0.000800180/0.000696522, contested AUC 0.700/0.829, Q2).
Fit on eight draws and scored on the other eight in both directions: Brier 0.0366/0.0306, AUC 0.991/0.994, beating
a constant per-task rate by 0.0008/0.0007 Brier, and held-out AUC 0.700/0.829 on the four mixed-outcome tasks each
split selects (membership differs between splits; union five). The column therefore ships as a rate, not a per-draw
predictor (`results/s169b_flip_probability.json`, `results/s170_split_sample.json`).

**Per-task rate intervals.** Wilson 95% intervals at n=16: L2/48 0.444-0.858, L2/93 0.231-0.668, L2/100
0.066-0.430, L2/98 0.011-0.283, L2/77 0.717-0.989; widths 0.27-0.44 (`results/s170b_reading.json`). Family
spread medians are the fallback when a task has too few draws — elementwise 0.033, gemm 0.046, convT 0.075,
conv 0.162 — and substituting them reproduces the observed rate with median absolute error 0.0000, worst 0.1475.
That fallback is EXPLORATORY, not a claim: the family spreads rest on 3-9 tasks each and the leave-one-task-out
model costs 0.0237 Brier against the per-task estimator (`results/s176_estimator_unification.json`, Q4).

**Shipped export.** The compact draw export ships as `results/s176_s110_draw_export.csv` (368 rows, 55,254 B:
level, task id, name, draw, seed, status, procedure label, strict rho/frac/maxabs/total and the benchmark-gate rho),
so the draw-rate scripts run from inside the package; the full `results/s110_band.jsonl` (299,959 B) stays at the
pinned commit because it exceeds the expanded-size budget.

**Defects recorded, not repaired.** s169's draw-class conditional is tautological; s169b D1 coded Phi(-mu/sigma)
against its own frozen formula and was corrected before reporting; s169b D2's frozen C3 wording mislabelled
all-fail tasks as unstable and was corrected; s170's first run hard-coded the scoring half so split B scored an
empty set and crashed, corrected before any split-B number was reported (split-A identical).
