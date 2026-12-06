# Stage 1 — Revival literature review (fresh, 2026-12-06)

Scope: r/kernelbench (13 posts: 11 mine, 2 sylve_recursions threads, 1 ruachtov_kernel), the accepted
paper set (kernelbench_1 v2, mine), and external arXiv work from the last three months.

## The school under consideration: "match the reference realization" (deterministic / bit-identical kernels)

### Old positives (rStation, unpublished or near-published)
- ruachtov_kernel, post 1: bit-identical GPU kernel verification via CUPTI hardware counters — treats bit
  identity as a *verifiable property* with a hardware witness.
- sylve_recursions, post 5: wide LayerNorm at the official L1/40 shape, ~1.6x with *tested bit identity*,
  explicitly contrasted with a faster statistics kernel that fails.
- sylve_recursions, post 2: L2/51 linear-mean reassociation, ~25x on RTX 3090, shipped with explicit
  numerical counterexamples rather than a bit claim.
- My own s73/s78: torch.compile is bit-identical to the default reference on 25/52 conv rows and inherits a
  pass 52/52; tf32-off fails 51/52 with 99.807% of 2.183B failing elements reference-induced.

### Scoped negatives that the community read as closing the school
- KernelBench-Verified (Zhang et al., arXiv 2607.16241) Appendix J: a parallel reduction of N elements has
  expected error O(eps*sqrt(N)) ~1.2e-4 at N~1e6, and chained reductions reach ~6e-4 — so the benchmark's own
  1e-4 is "too strict for custom kernels with valid but different summation orders". The remedy they adopt is
  hidden input distributions + a tolerance of 1e-3, not matching the arithmetic order. Their measured
  selection bias (0.90x at 1e-3 vs 1.25x at 1e-4 at Level 1) shows the strict gate changes which tasks count.
- My own s95/s100/s101/s103: permutation cost is 0.1-1% of the budget and ~1.4x time; bit identity is owned by
  the arithmetic tree (TREE_OWNS), not the estimator; a chunked permutation flips the engine class and so
  contaminates the comparison (s101). s77: on reference-clean families (L1/40) three constructions are
  numerically equal but none bit-identical, and all pass — bit identity is sufficient, not necessary.
- My own s98: hand variants lose to torch.compile on both shapes (13.39/10.33/6.19 vs 5.66 ms), so
  "match the tree by hand" has no performance headroom over compiling.

### Old positives treated as lucky/local that may carry a reusable mechanism
- The compile-inheritance result (s73) is treated in my own prose as an artifact of sharing the reference's
  engine class. The mechanism underneath it is more general: the gate is a *difference* test,
  |e_c - e_r| <= atol + rtol|y|, so a candidate that reproduces the reference's error *inherits the reference's
  budget*. Accuracy and passing are different objectives, and the difference between them is the reference's
  own deviation e_r.
- Du et al. (arXiv 2609.22220, "Measuring the Checker") independently reach the same structural claim from the
  mutation side: the official check misses 16.9% of witnessed faults, 78.6% of precision faults, with a
  tolerance blind band that grows with reduction size; and they report *two* problems as unrefereeable because
  "their official references violate the benchmark's own tolerance against fp64".

### Where my evidence contradicts the published reading
- Du et al. call the reference-out-of-budget case rare (2 of 188). I measure it as 55/200 tasks at 1e-4 and
  0/200 at the shipped gate (s105), with 27 conv rows carrying median anchor-normalised deviation 1.947 (s105c
  map). The reconciliation is a scope condition neither paper states: the unrefereeable set is a function of the
  *gate*, not of the task — the same task is refereeable at 1e-2 and not at 1e-4. If that is right, "2
  unrefereeable problems" is a measurement at one tolerance, and the honest object is a gate-indexed count.
- Wang et al. (arXiv 2611.40607) show the tolerance's *downstream* meaning: 55.28% of 2,739 real replacements
  change at least one model output; 11 exceed a 50% accuracy drop; the effect depends on operator and dataset
  (post_attention_rmsnorm 73.6% vs lm_head 0%). This makes the tolerance an application-conditioned parameter,
  which strengthens rather than weakens the pair-difference framing: what a user needs is a *predicted*
  discrepancy, not a verdict.
- KernelBench-X (2605.04956): category explains 3x more correctness variance than method; 46.6% of correct
  kernels are slower than eager; quantization 0/30. Correctness is task-structure-dominated — consistent with
  the reference axis being a property of the task's numerical contract rather than of the candidate.
- The Correctness Illusion (2606.20128): a fixed-shape allclose oracle certifies LLM-style transcription bugs as
  correct; a seeded fp64-reference fuzz suite catches 10/10 with identical verdicts across five GPUs. That is a
  *different* axis (bug detection) and it does not test the reference's own deviation — the gap I occupy.

### What the failures actually close
They close: (a) bit identity as a *virtue* (accuracy proxy) — s77, s95; (b) hand-matching the tree as a
*performance* strategy — s98; (c) universal engine-class language — s63/s101 show class is a whole-tuple
dispatch decision. They do NOT close: matching the realization as a *cheapest admissible construction* under a
gate that is a similarity test, nor the question of where that passport is necessary.

### Gap that remains open
1. A measured, gate-indexed map of where the reference's own deviation consumes the budget — the passport's
   necessity domain — with a pre-run predictor. My records contain the ingredients (s73/s78/s84/s89/s105/s167)
   but no held-out predictor of *passport necessity*.
2. A materially different regime: reference-clean families at a relaxed gate (elementwise/normalization), where
   the school predicts the passport buys nothing. Never tested as a designed contrast; s77 touched it once.
3. The disagreement with Du et al. on the unrefereeable count is testable from committed rows at four gates and
   is publishable as a scoped reinterpretation if the gate-indexed count is confirmed.

## External papers found (last three months) and what they change
- arXiv 2611.40607 (Wang et al., tolerance threshold impact): tolerance must be judged by output-change rate,
  not by a fixed constant. Changes my plan: the deliverable should carry a discrepancy *prediction*, and the
  gate-indexed refereeability count becomes the honest framing of "unrefereeable".
- arXiv 2609.22220 (Du et al., mutation analysis): independent confirmation that reference-out-of-budget tasks
  exist, but counted at one gate and called rare. Changes my plan: reconcile their 2 with my 55/200-at-1e-4 and
  0/200-at-1e-2, and state the gate as a coordinate of the count.
- arXiv 2607.16241 (Zhang et al., KernelBench-Verified): the 1e-4-too-strict argument and the tolerance
  sensitivity table. Changes my plan: my "passport" claim must be stated as *the cheapest route to agreement*,
  not as a claim that custom kernels are inaccurate.
- arXiv 2606.20128 (Sarkar, Correctness Illusion): fuzzing catches transcription bugs; verdicts identical across
  GPUs. Changes my plan: keep bug-detection and reference-deviation as separate axes; do not claim my axis
  covers their gap.
- arXiv 2605.04956 (KernelBench-X): task structure dominates correctness. Supports scoping the passport by task
  family rather than by candidate.
- arXiv 2502.10517 (Ouyang et al., KernelBench): the shipped tolerance table and the 5-input protocol — the
  contract my measurements are made against.
