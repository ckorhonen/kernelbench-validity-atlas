# ATLAS_A35 — order-budget surface, attempt 2 of 2 (final): the K exponent is a point estimate 0.82, not 1.0

## What changed in the object

Attempt 1 (s162) treated u as an inclusion filter ("u>10") and took a median over whatever rows passed it.
Because each tuple's scale grid differs, that filter selects a different u window per tuple, so the medians
could in principle compare tuples at different positions along a shared u-dependence. Attempt 2 replaces the
filter with a measured coordinate: per-tuple log-log fits of c on u over the u>=11 overlap region, evaluated
at a matched-u grid (20, 50, 150, 400), which gives 16 comparable cells across four tuples and three K
levels.

## Result

The u-dependence is real in sign but subdominant in magnitude. All four per-tuple slopes are negative
(q = -0.093, -0.116, -0.025, -0.099), and the frozen K1 clause required |q|>=0.10 on three of four tuples,
which did not fire. The measured within-window decline of c over u 20..400 is 1.42x / 1.32x / 1.08x / 1.34x
(median 1.33x). My own prereg predicted roughly 3x; that prediction came from rows with u<11 where c is
higher, and it over-stated the confound.

The K ordering survives at matched u, and it survives cleanly: the K=1728/K=192 ratio is 6.08 / 6.05 / 6.02
/ 5.98 across the four u points, a 1.6% spread over a 20x u range. K2 fired. The corresponding full-fit
log-log slopes on K at each u are 0.822 / 0.819 / 0.817 / 0.814, so the implied exponent is 0.818, not the
pre-declared 1.0.

That number matters because it changes what the column can say. A p=1.0 prediction over-states the K span by
52% (10^(1-0.818)-1). Attempt 1's law "survives" on a technicality — the [0.5, 1.0] bracket is not separated
by four tuples, so p=1.0 remains the only admissible branch — but the point estimate is 0.82 and it is stable
to four decimal places across the matched-u grid. Model scoring confirms that u does not buy anything on top
of K: M0 (K only, p=1.0) has the best leave-one-tuple-out error at 0.0757, while M1 (u only) is far worse at
0.2980 and M2/M3 are 0.0918/0.0813. So K3 did not fire, and the column is c(K), not c(u).

Attempt 1's pooled ratio was 7.04 against the matched-u 6.03, i.e. it over-stated the span by 1.17x. That is
the direction the prereg predicted, and the size is a factor of 1.17 rather than the factor of 3 the prose
imagined. Recorded as a prereg overestimate, not repaired.

## What ships

The column ships c(K) with a measured exponent bracket [0.5, 1.0] and a point estimate 0.818, plus a measured
u-modifier of ~1.33x over a 20x u range. The exponent is not identified by four tuples; it is a stable point
estimate inside an unseparated bracket, and it should be quoted that way. A fifth K level with operand scale
recorded would be the way to identify it, but that is a new measurement and the grant is spent.

## Instrument debt, declared honestly

s103/s103b record `x_maxabs`, but the recorded values track `maxabs_out` to three significant figures (U1
0.1707 vs 0.171; U2 0.3282 vs 0.328), so `x_maxabs` as shipped is the OUTPUT max, not an operand max. It
therefore does not separate K from operand scale, contrary to the field name. K is separated from u here
instead, which is a different confound and one the committed rows can support. K is separated from operand
scale only by s103's U1-vs-T1 argument (same K=576, different C_in, c within 1.2x) — and the matched-u table
reproduces that at u=400 (T1/U1 ratio 0.98) but not at u=20 (1.29), so that separation is itself
u-conditional at the low end.

## Validity domain

Four tuples (K=192, 576 x2, 1728), one seed family, sm_120, rev 423217d, P4z/P16z/P64z declared trees only.
Interpolation assumes log-log linearity inside each tuple's measured u range; fit residuals were <=0.034
log10. Non-claims: the exponent is not identified; u and K are collinear inside a tuple by construction, so
the identification is cross-tuple.
