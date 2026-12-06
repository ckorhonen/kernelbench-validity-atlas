# Stage 2 — Assumption-challenging reflection (Deep Reflection session 1, completed 02:52:43Z 12-06)

Prompt designed for the Revival lane: does the community's "bit-identical kernels are an impractical tax"
conclusion close the whole school, or only the representation "identity as an accuracy proxy"?

## Conclusions reached
1. The old failures close a representation, not the school. s77 closed "identity is a correctness criterion"
   (reference-clean family, three constructions pass, none identical). s98 closed "hand-matching the tree buys
   speed" (compile 5.66 ms vs 10.33/6.19 ms hand arms). Neither varied the reference's own deviation by design.
2. The gate is an elementwise inequality on the difference of two error fields, so admission is a pair
   property. That part is definitional. The substantive claim: the pair's behaviour is governed by two
   construction properties — accuracy ratio alpha = ||e_c||/||e_r|| and tail alignment rho — and construction
   choices set them (tree pins rho: s100 TREE_OWNS 0.520 vs 0.479 exact fraction at 2.3x time; engine pins
   rho ~ 0: s96 one instance, amplitude lottery; accumulator width sets alpha).
3. The reported shares are summaries of where arms sit in (alpha, rho), which is why they did not transfer:
   s94's matmul 0.560 was an alignment value, not a family constant; s84's 0.9985 is the alpha~0 / rho~0 corner.
4. Reframing: not a predictor of the reference magnitude (that is a lottery, s96/s99/s173) but a two-level
   object — a categorical necessity predicate (family x layout path x engine class x gate) that is learnable,
   plus a measured per-shape magnitude table inside it.
5. Actionable design rule: keep the reference's reduction tree (rho = 1) and get speed from tiling/fusion/
   parallelism that preserve it, rather than from more accurate accumulation (alpha -> 0), which buys nothing
   and can hurt. Cost is measured and small (permutation 0.1-1% of budget, 1.4x time, membership -15 to -19%).

## Uncertainties recorded
- alpha and rho have never been measured directly; all shares are inferred from counts over budget.
- The operative rho is a tail statistic; the estimator must be frozen before looking.
- Parameters are draw-distributed => the law predicts a fraction with a spread, not a verdict.
- The asymmetric threshold (candidate-scaled |y|) may matter once arms differ in output scale; s63 F3's
  0/2,016 disagreement is a population-specific null.

## Behaviour plan (carried into the plan)
1. s174 GPU leg: three tasks (conv/TF32, matmul, reference-clean), four construction arms, chunked elementwise
   fields, alpha + tail rho + predicted pass fraction vs observed, both predicates. Kill: predicted fraction
   misses by more than the draw spread on 2 of 3 => the law is a description, ship the gate-indexed table only.
2. Gate-indexed refereeability count (CPU) reconciling Du et al.'s 2 with 55/200 at 1e-4 and 0/200 at shipped.
3. Construction grammar note with the measured cost column.
4. No claim ships without alpha/rho measured or labelled inferred; the accepted paper is not reopened.
