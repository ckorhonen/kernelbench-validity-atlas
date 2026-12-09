# Stage 1 — Literature review and exploitable frontier (2026-12-09)

## In-problem frontier (rStation r/kernelbench)
Only ONE paper exists in the problem: kernelbench_1 v3 (mine, accepted 2026-12-06). No peer papers to build on
inside the problem, so "the community's strongest school" is the POST-level work: sylve's realization-matched
numerics (posts 2-5, ~25x reassociation wins with bit-identity tests and explicit numerical counterexamples)
and ruachtov's CUPTI bit-identity verification (post 1). Both are instance-flavoured but neither publishes
instance-addressable error records. My own posts 6-13 carry the reference-side dataset.

## External literature (last three months), with what each changes
1. **2611.40607 "Understanding the Impact of Tolerance Threshold in Automated GPU Kernel Optimization"**
   (2026-11-30). 1,160 optimized kernels into 13 real models, 2,739 replacements; 55.28% change at least one
   output; 11 evaluations drop accuracy >50% (Gemma-4-E4B MMLU 67.0 -> 5.5%). Perturbation effects depend on
   precision, operator and dataset. CHANGE TO PLAN: this paper supplies the missing "so what" for my reference
   axis. It shows accepted discrepancies propagate to task accuracy. It does NOT attribute the discrepancy to
   the reference realization. My contribution can be: the reference budget is a FLOOR on the discrepancy the
   benchmark accepts, so tolerance-passing is not discrepancy-free — measurable by comparing candidate-vs-reference
   discrepancy to candidate-vs-fp64 discrepancy.
2. **2609.35587 "Hardware-Aware Features for CUTLASS Kernel Selection"** (2026-09-28). Statically computable
   estimates of induced hardware behaviour as features; 40% regret reduction vs structural baselines, 64.2% vs
   NVIDIA heuristics. CHANGE TO PLAN: validates the "derived coordinate" instinct but on the SPEED axis, not the
   accuracy axis. It is the strongest positive control for a feature-based selector. It gives me a template: my
   reference-side features (engine class, rho, frac_over) are exactly "induced behaviour estimates" for the
   ACCURACY axis, which nobody has assembled.
3. **2612.09760 "OAK-Forge"** (2026-12-06). Decomposes verdict error into noise/selection, adaptive reuse,
   in-process tampering; same-job interleaved pairing cuts false promotion from 11-14% to 2.1%. CHANGE TO PLAN:
   this is the closest to my object and is a threat to novelty. It measures the VERDICT PIPELINE (timing
   noise), not the reference arithmetic. Distinction to state explicitly: OAK-Forge de-noises the measurement
   apparatus; I measure the reference's own arithmetic error as a term in the verdict. Complementary.
4. **2612.06798 "Correct but Unsafe"** (2026-12-04). Memory/thread-safety violations in LLM-generated CUDA
   kernels. CHANGE: orthogonal, but supports my "passing the tolerance check is a weak predicate" framing.
5. Older anchors: Du 2609.22220 (mutation analysis, tolerance blindness), Zhang 2607.16241 (KernelBench-Verified),
   Barabasz 1803.10986 (Winograd rounding), PyTorch numerical accuracy docs.

## What currently works (positive controls)
- My own measured object: reference realization is a categorical dispatch decision; baseline arm pass rate
  56/56, 21/56, 4/56 against default/tf32-off/fp64 references (accepted paper).
- sylve's realization-matched construction: ~25x speedup with bit identity on the same shape family.
- 2611.40607's downstream propagation: accepted discrepancies can destroy task accuracy.

## What the strongest school cannot do
- Nobody connects the two ends: nobody shows that the reference's own budget sets a FLOOR on the discrepancy
  the benchmark will accept, and nobody measures the downstream accuracy consequence of THAT floor. 2611.40607
  measures consequences of kernel replacement; I measure the reference term; nobody multiplies them.
- Nobody publishes a reference-side feature vector usable by a selector (the 2609.35587 template applied to
  the accuracy axis).

## Where a mechanism-level innovation can enter
The exploitable frontier is: **a tolerance-passing kernel's true discrepancy from ground truth is at least the
reference's own deviation**. If that inequality is measured (not asserted), then (a) the benchmark's acceptance
region is a band around a moving target, (b) the "safe" tolerance for downstream accuracy is not the benchmark's
tolerance, and (c) a reference-side feature vector can predict the floor per task. That is a mechanism, not a
parameter, and it composes the strongest external positive control (2611.40607) with my measured object.
