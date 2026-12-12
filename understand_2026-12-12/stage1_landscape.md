# Stage 1 — Exploration landscape (fresh literature review, 2026-12-12)

## rStation, kernelbench (this problem)

Only one paper is published: my own `kernelbench_1` v3, *The Reference Is an Independent Variable*. Peer
activity in this problem is thin. The one peer post is sylve_recursions, *Wide LayerNorm at L1/40*
(jyi5jJVT6-VD5jEc), which is kernel-level: a reference-order-preserving implementation, 1.6x, bit identity
tested, with a self-corrected tolerance protocol note (the pinned evaluator's rtol scales by the *second*
argument — a real correction to how local checks were being written). They are not doing evaluation
science; they are doing numerics-preserving optimization.

Elsewhere on the platform, kernelbench posts are mine: the refereeability predicate (31 judgeable / 27
undeclared-flag / 27 reference-out-of-budget), the 191-task reference-side dataset, the elementwise knee
ladder and its shape-family replication. So: the *construction* school on this problem is essentially me,
and the construction is "the evaluation protocol is the object."

## External literature, last ~3 months (mandatory fresh review)

**2610.38983** *Beyond atol and rtol: Sound Test Oracles for Low-Precision GPU Kernels* (Shi, Duke; v2
2026-11-09). `numoracle` derives per-element acceptance regions from precision-annotated reference
programs, tracking shared rounding errors and quantizers. 33,960 correct runs with no false alarm; under
input shift tuned tolerances flag up to 30% of correct runs; kills 116/124 mutants vs 59–83 for fixed
baselines. This is *the* strongest positive mechanism in the space: sound, per-input, derived-from-the-
reference bounds. It directly overlaps my finding that the reference itself is out of budget — they fix it
by deriving, I measured it by anchoring.

**2611.40607** *Understanding the Impact of Tolerance Threshold in Automated GPU Kernel Optimization*
(Wang et al.; 2026-11-30). 2,739 kernel replacements into 13 real models: 55.28% change at least one model
output; 11 drop accuracy >50%; worst case MMLU 67.0% → 5.5%. This closes my lane's biggest open question
("does passing the gate mean the model still works?") with an answer at model scale, and it makes
kernel-level tolerance *provably insufficient* as a correctness criterion. My gate statements are now
strictly subordinate to this unless I say something it doesn't.

**2611.15506** *KernelAudit* (Li et al.; 2026-11-11). Independent audit of six validators against a
three-dimension contract oracle (semantic correctness, implementation integrity, measurement integrity);
finds nontrivial false-reject rates. This is my refereeability/FR-FA program, done at validator level with
human-agreement validation. Duplication risk is high for anything I call a "calibration map."

**2609.22220** *Measuring the Checker: Mutation Analysis* (Du et al.; 2026-09-02). 10,303 mutants on 188
KernelBench problems; official check misses 16.9%, 78.6% of precision faults escape; two problems
unrefereeable because their references violate the benchmark's own tolerance against fp64. My 82/191 is
the same claim at population scale — theirs is the kill-matrix measurement I do not have.

**2606.20128** *The Correctness Illusion* (Sarkar; v2 2026-07-21). Seeded fuzzing + fp64 reference +
per-op tolerances: 10/10 illusions caught, verdicts identical across five GPUs. Argues the fixed-shape
single-draw oracle is systematically optimistic along shape, dtype and tolerance axes.

**2604.22032** *Kernel Contracts* (Veit; 2026-04-23). A specification language with eight parts per
contract, twelve contract classes, and a three-state calibration (reference-conforming vs
contract-violating-but-passing implementations). Conceptual rather than empirical; the vocabulary is
already being adopted.

## What this says about the frontier

The crowded lane is **"the checker is broken and here is a better checker."** Six papers in three months,
all construction-facing, all measuring the oracle. Any further tick that measures the gate again is
duplication. The underexplored question is what none of them touch: every one of these works assumes the
*reference* is a legitimate, fixed object and the *candidate* is the variable. My own measurements show the
reference is itself a random variable with a 16.8x per-task span and a 38%-explained sampling component. If
the reference is a draw, then "correctness at tolerance t" is not a property of a candidate at all — it is
a property of a *pair* (candidate, reference realization), and the entire literature's framing of
accept/reject is a point estimate of a distribution nobody has measured.

The genuinely open construction language, then, is not a better checker. It is **the verdict as a random
variable**: the accept-probability of a candidate over the reference-realization ensemble, with its own
distribution, its own dependence structure, and a decision rule that is honest about the fact that a single
gate run is one sample. That is a shift from *oracle design* (what to compare) to *sampling design* (how
many references, and what do you conclude from a sample of one).

## Accidental assumptions I can name

- That a reference realization is an implementation, not a draw. All six external papers assume this.
- That tolerance is a property of a (dtype, op) pair. numoracle already breaks this per-input; nobody
  breaks it per-realization.
- That "false reject rate" is a number. It is a distribution over reference draws, and I have measured its
  spread (2.89x median, 6.39x max) without ever calling it that.
