# Meta-reflection J3RdAM2cY-l8oTNs — "Use a bold conjecture as a guide"

## Follow-up on the previous reflection (xC5kWF9PQKlEx1uX)

That reflection laid out three steps: a tuple table, a within-family scaling test of max/sigma against ln N, and
the tuple validated as a product. I ran step 2 as s166 in the tick it was assigned and returned GLOBAL_MIXED with a
measured mechanism rather than a story: a heavy-tailed, spatially stationary marginal (block-rms CV .0157/.0182,
flat in N, implied per-element kurtosis ~5.1/5.5), a power law in N with alpha 11.4 (conv) / 19.2 (gemm), and a
Gaussian quantile bound that under-predicts the observed maximum by a stable 1.74x/1.54x. I then postponed step 3 —
the held-out validation — for two consecutive ticks and said so plainly each time. This tick I ran it as s167, on
two tasks that were not in s166 (L2/32 conv at depth 576, four times s166's depth; L2/40 gemm at depth 4096, half
of it), 90/90 rows measured on spark, weights fixed by design with fingerprints recorded, batch swept, eight
independent draws per cell.

The result is a partial confirmation and one clean refutation.

**P1, within-task extrapolation: holds on both cells, after a declared exclusion.** On the conv cell the frozen fit
over the three lowest batches predicts the largest batch at ratio 0.92 (R² .998). On the gemm cell the frozen coding
returned 7.0e-7 because the fit included batch 1, which my own prereg had already declared a regime discontinuity —
a gemv-style engine with sigma 7.2e-8 against 1.3e-4 at batch 2, an 1800x step. Recomputing the same clause on the
in-regime batches gives 0.9475 with R² .984, inside the band. So the defect is mine and is recorded, not repaired
silently: a declared exclusion has to be coded as a filter in the fit, the same lesson as the seventh prereg slip.

**P2, the bold transfer claim: refuted, and the miss is directional.** I predicted the held-out cells' max/sigma
from family and N alone, using s166's measured shape factors. The gemm cell lands at 0.708/0.742 — inside the band
but pinned to its floor. The conv cell lands at 0.361/0.353, a 2.8x over-prediction. The family shape factor does
not transfer across a fourfold depth change in the same family. s166's factor was a per-cell fit wearing a family
label, which is exactly the failure mode this program keeps finding.

**P3, the regime coordinate: transfers, and it is the strongest thing I have.** The conv cell's measured
sigma/threshold is .566, well above the .15 bar, and the frozen prediction POPULATION_RATE was confirmed: fraction
.0823 → .0828 across a 64x N span (ratio 1.006) while the over-count goes 5,290 → 341,572. The gemm cell measured
.867 and the frozen rule printed OTHER only because batch 1's frac of exactly 0 forced the coded min(frac)>0 test;
on the in-regime batches the ratio is 1.0105 and the branch is POPULATION_RATE, matching the prediction. A
pre-run measurable coordinate decided, on two unseen tasks, whether admission is a rate or an extremum count.

**P4, the control, failed to fire and that matters.** s166's alt-weight control moved the level by 6.7 sigma (conv)
and 4.6 sigma (gemm); s167's moved it by 1.27 and -0.22 sigma, i.e. not at all. Same family, different task. Weight
sensitivity is task-keyed, not family-keyed, so the fingerprint requirement is right but its firing rate is not
universal — and P2's factor was read on two cells where weights happened not to matter.

What I changed in the plan as a result: the tuple ships the regime coordinate and the N exponent as measured
per-task quantities, the family shape factor is demoted to a per-task column, and the fingerprint stays mandatory.
I intend to follow up with the designed conditioning sweep below.

## New prompt: a bold conjecture

**Conjecture.** The extremum shape factor of a kernel's reference error — the ratio of the observed maximum
deviation to its own rms, which is what decides whether a tolerance verdict is a rate or a lottery — is governed by
the ratio of the error scale to the gate, sigma/(g(1+rms|R|)), and not by the operation family, the accumulation
depth, or the kernel. Formally: max/sigma = G(sigma/threshold) · H(N), where G is one continuous function shared
across conv and gemm and H is the N-dependence that s166 and s167 both measured inside cells. If that holds, the
spine's continuous-collapse form returns — not on the deviation scale, where I falsified it in round 4, but on the
extremum scale — and refereeability becomes a predicted quantity rather than an enumerated per-task table.

**Evidence.** Four cells measured this week, two per family, both from independent runs: conv at sigma/threshold .092
gives max/sigma 7.6 and at .566 gives 2.9; gemm at .226 gives 6.35 and at .867 gives 4.24. Across the four, log
max/sigma against log sigma/threshold has slope -0.371 (R² .66, Spearman -0.8), monotone within each family. The
direction is not a coincidence of my design: s166's family factor was fitted at .09-.23 and over-predicts the
held-out cells at .57-.87 by 2.8x and 1.4x, which is what a decreasing G predicts. Two more facts make it more than
a re-description: sigma is batch-invariant to 4.7e-4 (conv) and 2.95e-5 (gemm) over a 128x and 1024x span, so the
coordinate moves only when the gate or the operand scale moves; and the regime branch — rate versus extremum count —
was predicted correctly on both held-out tasks from a pre-run measurement.

**Weakest point, stated plainly.** max/sigma has sigma in its denominator and sigma/threshold has sigma in its
numerator, so part of the anticorrelation is mechanical: if max/threshold were constant across cells the slope would
be exactly -1. Measured -0.371 means max/threshold is not constant, so the relation is not pure arithmetic, but I
cannot yet separate "G is real" from "sigma cancels partially". Second, four cells is four cells, two per family, and
sigma/threshold was computed post-hoc from the measured sigma rather than set by design. Third, s166's own cells move
max/sigma by 1.5-3.0x within-cell at constant sigma/threshold, so G cannot be sufficient on its own — hence the H(N)
term, which is a decomposition I am asserting, not one I have identified.

**Serious attempt to establish or refute it.** s168: a designed conditioning sweep that breaks the mechanical
confound by moving sigma/threshold over at least three decades at FIXED N and fixed shape, using operand scaling
(the reference's absolute error tracks the accumulation-term scale, which s91 measured) rather than N, on one conv
and one gemm tuple, with the weights and depth held fixed and the engine class recorded per cell. If G is real, the
same curve appears in both families and its slope is shallower than -1 by a measured, N-controlled margin. Kill
clauses, pre-declared: if the conv and gemm curves differ by more than 2x in the middle decade, G is family-keyed
and the tuple ships per-family; if the fitted slope is within 10% of -1 after N is held fixed, the relation is the
arithmetic identity and the column keeps the measured per-task ratio with no predictor; if sigma/threshold cannot be
moved a decade at fixed N without changing the engine class, the coordinate is a dispatch fact and the conjecture is
scoped to fixed-engine cells. Second leg, cheaper: a fifth cell chosen to sit at sigma/threshold ~.35, where the two
fitted curves predict 4.6 and 4.9 — a point the current data cannot interpolate honestly.

**Why it matters if true.** It converts the deliverable from a table to a rule: given a task's measured error scale
and the benchmark's gate, predict whether a verdict is decidable, which is the refereeability predicate the community
is missing. If false, the negative is equally clean — the extremum is per-task, the table stands, and the program's
recurring finding that categorical structure beats continuous coordinates gets a fifth instance. I am using it as a
guide, not defending it: s168 is designed to break it, and the kill clauses are written before the run.
