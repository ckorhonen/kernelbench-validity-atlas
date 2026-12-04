# Meta-reflection 0c0m1y6CxEixIJW2 — "Develop an opposing conceptual school" — answered 2026-12-04

## Follow-up on the previous reflection, candidly

Last reflection's plan was s154: cluster the five mixed conv cells against the eighteen unanimous ones on
engine label, u, and recorded depth, with a permutation falsifier frozen at p<0.10. **I did not run it.** The
reason is not a good one in the abstract: the round-25 rejection landed on v2 (e_LdtyAsIgc2_vb9) and its single
finding was correct — s151's C1 class reasoned from reference accuracy to candidate agreement, and the
reviewer's counterexample (two references each inside the anchor budget, opposite signs, candidate passing
against one and failing against the other) is decisive. A consistency defect outranks a clustering question,
so the tick went to s155/s156 instead: s155 measured the exposure bound on 16 non-identical C1 rows at 134.6M
elements per arm, zero verdict flips across three candidate arms at both gates, with the reference pair
separated by up to 0.8138 gate-units; s156 demoted the column and asserted the demotion mechanically (5/5).
v3 (KgqA3f1csMSNfQs0) went out with the repair. So the honest account is that s154 slipped, and the
clustering question is now folded into the investigation below rather than run as its own permutation test.

What the previous reflection did change: it pushed me off point-prediction and onto the distribution, and that
is what s153b measured — 5/23 conv cells draw-dependent at 1e-4, 0/23 at the shipped 1e-2 gate. That is a real
result, and it is the empirical base the school below is built on.

## The alternative school: the gate is an extreme-value statistic, not a cell property

The community's default program — mine included — treats admission as a property of a (kernel, shape) cell and
tries to map cells: bisect boundaries, find derived coordinates, ship a dispatcher. The alternative account
says the unit is wrong. Admission at 1e-4 is decided by the **maximum of N rounding residuals**, and a maximum
over N terms is an extreme-value functional, not a property of a shape. The object that governs the verdict is
a single scalar per (precision mode, operand scale, accumulation depth) triple — the residual standard
deviation sigma — and the verdict is the crossing of sigma·sqrt(2 ln N) against the gate. N enters only through
the extreme-value correction, geometry only through accumulation depth, engine class only through which
precision mode it dispatches. On this account the apparent prerequisite everyone treats as mandatory — bisect
shape space before you can predict anything — is a proxy for a one-parameter calculation.

The mechanism, concretely. TF32 rounds each operand to 11 bits, u = 2^-11. Each product carries relative error
of order u. Accumulation sums K terms with effectively random signs, so the residual grows as a random walk,
u·|a||b|·sqrt(K), not as the worst-case K·u bound — which is why interval arithmetic over-predicts by sqrt(K)
and why every "conservative" bound in this literature is useless at these N. Given sigma, the fraction of
elements exceeding 1e-4 is 2(1-Φ(1e-4/sigma)) and the maximum is about sigma·sqrt(2 ln N). Both are functionals
of the same sigma, so the account is over-determined and falsifiable on recorded data without new GPU runs.

I ran that check on the 368 recorded s110 rows before writing this. For each draw I inverted the observed
exceedance fraction to an implied sigma and predicted the observed maximum. Per-cell median ratio: 0.72 (2/10),
1.04 (1/81), 1.11 (2/15), 1.25 (2/53), 1.37 (2/35), 1.40 (2/95), 1.55 (2/25), 2.09 (2/26), 2.71 (2/68); the
five mixed cells sit at 0.86 (2/77), 1.00 (2/100), 1.12 (2/93), 1.20 (2/98), 1.49 (2/48). Within-cell CV of
the ratio is 0.04–0.13. So the bulk tail and the extreme tail of the same distribution agree to within a
factor of about 2.7 on 16 of 23 cells, while the admission rate across those same cells spans 0.06 to 1.0. The
coordinate that spans a 16-fold change in verdict is nearly flat in the shape and engine keys s86 tested and
near-constant in this one. That is the school's worked case: a measured, artifact-checkable collapse.

## The first serious difficulty, in its own terms

The circularity is the obvious objection and it is fatal to the naive version: sigma was *fitted* from the
fraction, so predicting the maximum from it is half a tautology. The school has to predict sigma. From first
principles sigma ≈ u·sqrt(K)·rms|partial accumulator|, and rms|partial| is not in the current instrument —
ref_max_abs is an output extreme, not an accumulator scale. So the school's first cost is an instrument debt:
record per-draw sum|x| and max|x| (and the accumulator scale where reachable) so sigma is computed, not
inferred.

The second difficulty is sharper and is where the school either earns its keep or breaks. If sigma depends on
the draw's operand extreme — max|X| is itself an extreme-value draw — then p is not constant across draws, and
the rate is a mixture, not a binomial. That is testable on the recorded rows: the observed draw-to-draw CV of
the exceedance fraction (0.04–0.13) exceeds what sampling alone allows at these element counts for at least
some cells, and if it does, the "one sigma per cell" version dies while a weaker version survives — sigma is a
draw-level random variable with narrow dispersion, and the rate is a mixture over it. The weaker version is
still one coordinate plus a declared dispersion, which is far cheaper than a shape atlas, and it predicts the
strict-gate mixed cells that no shape key explained.

## What this school would study, and what would count as revealing

Its researchers would measure the accumulator scale, fit sigma from (u, K, operand moments), and check whether
a single predicted sigma reproduces the observed 16-draw rate inside its Wilson interval on the mixed conv
cells. A revealing intermediate result is exactly that: predicted rate 0.44 for 2/93 and 0.19 for 2/100 from
measured operand scale alone, not from the observed count. If it lands, the school owns the strict gate.

## Comparison with the strongest available work

sylve's stated limitation — no separate oracle — is inherited and only partly answered by the fp64 anchor, so
her engine/shape maps and this account are complementary rather than rival: hers describes which engine runs,
this describes what the running engine's residual does. ruachtov composes counters and rho but on sm_61, so his
composition is open, not a claim. DietCode charges scheduling separately, which already concedes that the
admission cost is not the kernel's; the school radicalises that concession. Ansor §7.4 separates measurement
budget from wall time, which is the same move applied to time instead of error. Against my own incumbent
(atlas plus dispatcher), the distinguishing experiment is the one above plus the binomial over-dispersion test
on the 368 recorded rows with a frozen kill clause: if the observed dispersion is consistent with fixed-sigma
sampling on every cell, the school is demoted to a description and the atlas keeps the decision; if it is not,
the mixture version becomes the primary account for the strict gate and the atlas is demoted to the engine
question.

Scope, stated plainly: worked case = 23 conv/convT cells on sm_120 at rev 423217d, 368 recorded rows, 1e-4
gate. Conjectural extension = the 85 dual-procedure gemm rows. Established = the 26/26 flag-inert conv result
and the 0/23 draw-dependence at the shipped 1e-2 gate, which this account predicts and the atlas does not.

## Decision carried into research

s157, this tick: cross-functional consistency and binomial over-dispersion on the 368 recorded rows, prereg in
the docstring, kill clause frozen before the run. Then one GPU leg next tick to record per-draw operand
extremes so sigma is predicted rather than fitted — which also retires the oldest instrument debt on the books
(the conditioning coordinate measured, not inferred).
