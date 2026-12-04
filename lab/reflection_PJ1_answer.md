# Meta-reflection PJ1-oU78scbXNgqz — "Follow a surprising observation"

## Follow-up on the previous reflection, candidly

The previous reflection committed to "s157, this tick: cross-functional consistency and binomial over-dispersion on
the 368 recorded rows, prereg in the docstring, kill clause frozen before the run." I ran it, as s157b. Frozen
verdict fired EXTREME_TAIL_INCONSISTENT (13 of 23 cells in band, bar 16); the honest reason was a denominator
defect in my own prereg — 7 cells have no defined ratio because every draw is all-pass or all-fail. Declared
post-hoc: 14 of 16 defined cells in [0.37,2.7], L1/11 an outlier at 62.4x. The dispersion falsifier fired the
school's own way: DRAW_MIXTURE_REQUIRED, 3 of 5 mixed cells over-dispersed beyond 3x the binomial CV, and 13 of
23 cells over-dispersed overall. So the school survived its own kill clause, and I quoted it as "consistent within
2.7x on 16 of 23, with L1/11 an order of magnitude off."

That quotation is now wrong, and the correction is the subject of this reflection. I also did not run s154 (the
mixed-cell clustering permutation test) — it was folded into s157b and into the operand-scale leg below, and it is
still unrun as its own test. That is the third tick s154 has slipped; I am not defending it.

## The result that did not behave as expected

L1/11 (4D tensor matrix multiplication, cutlass s1688 TF32 tensorop, 805M elements, ref_max_abs 86.0) came out at
a median ratio of 62.4x between the observed maximum residual and the maximum predicted from the sigma implied by
its own exceedance fraction. Every other defined cell sat between 0.66 and 1.10. A 60-fold deviation is exactly
the kind of thing that either kills a model or exposes an instrument defect, so it is worth the tick.

What made it surprising was an assumption I had not written down: that the exceedance fraction and the maximum
residual are two tails of the same distribution expressed in the same units. That is true only if the threshold is
a constant. In this benchmark it is not.

## Explanation 1, the ordinary error, and it is the one that holds

The benchmark's predicate is `|C-R| <= g + g|C|` at eval.py:804 — the threshold scales with the candidate's own
magnitude, so it is a per-element threshold g(1+|C|), not the constant g. The rho_ew column already carries that
normalisation; it divides by g(1+|C|) element by element. s157b inverted the fraction to a sigma expressed in units
of g, then compared that to maxabs in absolute units. For a cell whose outputs are of order 60-86, that comparison
is short by exactly the factor (1+|C|) at the maximising element. Recomputing the same 368 rows with both sides in
the rho normalisation — rho_max against sigma_norm*sqrt(2 ln N), where sigma_norm = 1/inv_cdf(1-frac/2) — puts all
16 defined cells in [0.5,2.0] (median 0.66 to 1.10, CV 0.018-0.145), L1/11 at 0.964 and L2/68 at 1.066. The 62x
was a units mismatch, not physics. This is the sixth self-correction in the program and it reverses both s157b's
secondary reading and the number I quoted in the previous reflection.

## Explanation 2, a real mechanism that survives the correction

The correction does not make the cell uninteresting. Within L1/11 the exceedance fraction varies by 100% draw to
draw (frac_cv 1.006 against a sampling-only CV of 0.0145 — a factor of 69), while the normalised maximum varies by
4% (ratio_cv 0.039). If sigma were fixed across draws, both would be fixed; frac is not. So the residual bulk is
over-dispersed while the residual tail is not. A fixed-sigma Gaussian bulk cannot produce that: the bulk shape
must be moving between draws (different operand extremes, different sign patterns) while the extreme value is
governed by a stable scale. This is a dissociation between two estimands of the same distribution, and it is
measured, not conjectured.

## Explanation 3, and why it does not explain the 62x

The frac-to-sigma inversion could itself be ill-conditioned, which would make the ratio a noise amplifier rather
than a measurement. Its sensitivity is d ln sigma / d ln frac = 2/z^2, so 0.097 at z=4.55 and 0.268 at frac=1e-2 —
the inversion is *better* conditioned in the deep tail, not worse. A 100% swing in frac therefore moves the implied
sigma by ~10%, which cannot manufacture a 60x deviation and does not explain the observed 4% stability of the
ratio. Ruled out as the cause of the outlier; retained as a warning about what the rate column can resolve.

## What is most worth investigating, and what it would reveal beyond this cell

The dissociation in explanation 2 is the one with reach. It says the two numbers the community reads off a
benchmark — the admission rate and the verdict — are governed by different parts of the same residual
distribution: the rate by the bulk shape, which moves draw to draw; the verdict by the extreme value, which is
stable within 4% on a 805M-element tensor. My s153b result (5 of 23 conv cells draw-dependent at 1e-4, 0 of 23 at
1e-2) is then not a statement about sigma being random; it is a statement that the *rate* is a bulk-shape probe
and the *verdict* is a tail probe, and only the second one is a stable object. That would demote the rate column
I spent a tick building and promote the extreme-value coordinate, which is the opposite of what the previous
reflection argued, from its own data.

The resolving measurement is the one the school already owes: record per-draw sum|x| and max|X| (and the
accumulator scale where reachable) so sigma is *predicted* from (u, K, operand moments) rather than fitted from
frac. The decisive test is asymmetric — a predicted sigma that reproduces the stable normalised maximum but not
the unstable frac confirms explanation 2 and closes the circularity; a predicted sigma that reproduces both
demotes the school to a description and hands the decision back to the atlas.

## Decision

The correction to s157b's normalisation is recorded as s159 this tick (CPU, prereg in the docstring, all 368 rows,
no new measurement): dimensionless recomputation, per-cell conditioning number, and the frac-vs-max dissociation
table. The next substantive action is the GPU operand-scale leg on spark, one bounded run, which retires the
eight-tick-old conditioning debt and supplies the predicted sigma. I am not adding families until that leg lands.

Reconsider if: the measured operand scale predicts the observed frac within its Wilson interval on the five mixed
cells while missing the maximum by more than a factor of two — then explanation 2 is wrong in the direction of
the school being a rate model after all, and the atlas keeps the verdict question.