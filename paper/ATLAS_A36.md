# ATLAS A36 — the exceedance fraction is a tail-shape event at large magnitude, not a cancellation-mass event (s164/s164b)

**Question.** s160b measured that the residual scale is draw-stable while the exceedance fraction is not (8/8
cells), and s161b left L2/48 an unattributed lottery. The strategic reflection xC5kWF9PQKlEx1uX named the
decomposition as load-bearing: if the fraction is a property of the input population (E1, cancellation mass),
admission is a task-level property a declared draw protocol can pin down; if it is a rounding lottery with no
input-side driver (E3/E2), admission is irreducibly a distribution and the honest deliverable is an interval
per task. The two readings imply opposite recommendations to benchmark users.

**Measurement.** s164, prereg in the docstring committed at e4ce17a before the artifact. 24/24 ok rows on
spark GB10: L2/48, L2/93, L2/100, 8 draws each, s110 protocol, harness-default reference (tf32 both),
reference-scaled statistic at g=1e-4, chunked fp64 anchor (self-check 0.0 or <=3.1e-4 where recorded),
per-bin decomposition of frac = sum_b mass_b * exceed_rate_b over six relative-magnitude bands
|R64|/rms|R64|, per-draw operand moments, and an in-process repeat of the same model on the same inputs.

**Routing result: GLOBAL_E3_ROUTE on 3/3 cells, and E2 is killed.**

- **E2 killed, 24/24.** The repeat call returns a bit-identical output on every row (max abs difference
  exactly 0.0) and the repeat's exceedance count is identical on every row. Intra-kernel nondeterminism does
  not drive the fraction on these cells; the 16/16 bit-identical repeats of s155/s157 extend here to the
  fraction level, which is what the reflection asked for.
- **E1 falsified in its stated form.** Every exceedance on all 24 rows falls in bands with
  |R64| >= 0.1 rms|R64|; the bands below that threshold carry mass 0.99999 (L2/93), 0.0817 (L2/100 below
  0.1) and 0.0 exceedances. The near-zero cancellation population is not where the gate fails, because at
  g=1e-4 the bound on a near-zero element is the absolute floor g and its absolute error is far below it.
  So the fraction is not "the mass of outputs the gate can catch" — the catchable mass is at the top of the
  magnitude distribution, not the bottom.
- **E3 supported with a variance decomposition.** The share of frac variance attributable to within-bin rate
  movement is 0.9915 (L2/48), 0.7793 (L2/93) and 0.999997 (L2/100); the mass-share is the complement. The
  active bands and their mean exceedance rates: L2/48 bands 0.1..1 and 1..10 at 1.35e-3 / 8.23e-4 with
  rate CV 2.62/2.64; L2/93 bands 1..10 and >10 at 9.71e-3 / 1.51e-2 with rate CV 2.41/1.82; L2/100 band
  0.1..1 at 2.29e-10 with rate CV 2.65.
- **s154 folded in (nine ticks overdue).** Engine class is invariant on exactly these cells (s112, one
  primary engine 16/16) and depth is constant within a cell, so the cluster key reduces to the measured
  conditioning coordinates. L2/48: Spearman(frac, cancel) = -0.929 and Spearman(frac, u) = +0.905 over 6
  distinct frac values, so its lottery is ATTRIBUTED to the measured conditioning, not unattributed.
  L2/93: rho_u = +0.548, ATTRIBUTED. L2/100: rho_cancel -0.190, rho_u +0.286 over only 2 distinct frac
  values (one nonzero draw), UNATTRIBUTED and reported as such rather than as a zero.

**What this changes.** The reflection's dichotomy resolves to the second branch with a qualification: the
fraction is not pinnable by a declared input-draw protocol through the cancellation population, so admission
stays a distribution and ships as a per-task interval. But the movement is not a lottery either on the two
cells where it can be checked — it tracks the measured conditioning ratio, which means the interval's width
is itself predictable from an operand statistic, and the rate column's per-task interval can be keyed on
cancel rather than left open. The E1 reading would have made the benchmark's input generator the finding;
that reading is now the one this measurement removes.

**Limits.** Three cells, 8 draws, one seed family, sm_120, rev 423217d, harness-default reference, the
reference-scaled orientation (s157's shipped choice), chunked fp64 anchor as an approximation, and E2 tested
within-process only (cross-process algorithm variability is s104b's result, cited not retested). L2/48's
mass_active is 1.0 by construction, so its E1 branch was structurally unreachable; the bin-level mass CVs
(0.237/0.259) and rate CVs (2.62/2.64) are the informative quantities there, and the route is read from
those rather than from the aggregate.

**Coded slips recorded, not repaired silently.** s164's printed identity residual divided counts in twice
(corrected max residual is 0.0 on 24/24 rows) and its E2 bit-identical counter treated a 0.0 difference as
falsy (corrected count 24/24). Neither affected a frozen clause: the identity is recomputed in s164b from
the recorded counts/overs, and R0 tests the repeat's exceedance count, which was recorded directly.
