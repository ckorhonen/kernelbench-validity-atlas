# ATLAS A38 — fixed-shape N sweep: the residual extremum is heavy-tailed and spatially stationary, not
# patch-structured; the exceedance fraction is a population rate in the sigma/threshold regime, and the
# Gaussian quantile bound under-predicts by a constant shape factor

Session 2026-12-04 evening (s166/s166b/s166c/s166d). Prereg committed d695348 before any row existed.
GPU leg on spark GB10 sm_120, torch 2.14.1+cu130, rev 423217d, harness-default reference (tf32 both),
chunked fp64 anchor with per-row self-check. 96 ok rows + 2 declared alt-weight controls.

## Why this leg exists

s165 tested max/sigma against ln N across cells and returned MIXED, but its N spans were also shape spans,
so N and shape were not separated, and the strategic reflection's change-course trigger could not fire at
that power: the Gaussian functional moves only ~1.09x over a 16x N span while median draw CVs are 0.10-0.23.
The decisive design is one kernel, one weight set, one accumulation depth, batch varied.

## Design

Two cells: L2/25 (conv, K=16*3*3=144, batch 1..128, N 64,516..8,258,048) and L2/95 (gemm, K=8192, batch
1..1024, N 8,192..8,388,608). 8 draws per batch, independently seeded (not nested). One model instance per
cell built from seed 0 and reused for every batch and draw, so weights are fixed by design; fingerprint
sum|w| recorded (25: 384.56; 95: 377243). Declared alt-weight control: a second instance from seed 9999 at
the maximum batch.

## Frozen verdict: GLOBAL_MIXED, and one clause was structurally unreachable

Neither cell met E1 EXCHANGEABLE_IN_N. Slope ratio to the Gaussian slope was 4.17x (conv, R^2 .967) and
1.93x (gemm, R^2 .968); the frozen E1 clause also required ms_at_N1 <= 2.0, and the measured max/sigma at
the smallest batch is already 7.61 and 6.35, so a linear-in-ln-N fit through these points cannot have an
intercept inside the half-normal range. That clause was unreachable by construction. Recorded as a prereg
design defect, not repaired: the clause assumed the small-N asymptote was in range, and it is not.

## What the measurement shows (declared post-hoc, same rows, no new measurement)

**Spatially stationary, not patch-structured.** Block-rms CV over 4096-element blocks is 0.0157 (conv) and
0.0182 (gemm) with no trend against batch (rho .10 / .57). The prereg's stationary constant was itself
wrong — it declared 1/sqrt(B) = .0156, but for a Gaussian field the rms of a chi2 block has CV ~
1/sqrt(2B) = .0111. Corrected (s166d), the measured field is 1.42x/1.65x the Gaussian expectation, which
corresponds to per-element kurtosis ~5.1 (conv) and ~6.5 (gemm) at block scale, N-invariant within each
cell. So the residual marginal is heavy-tailed but homogeneous in space: no patch, no accumulation hot spot.

**The extremum scales as a power law in N, not as a Gaussian quantile.** ln(max/sigma) vs ln N gives
implied tail index alpha 11.4 (conv) and 19.2 (gemm), R^2 .965/.959, max log residual 0.046/0.049. The
Gaussian bound sigma*sqrt(2 ln N) under-predicts the observed max by 1.74x (conv, spread 1.25 over the span)
and 1.54x (gemm, spread 1.12) — a roughly constant shape factor, not an N_eff error. This is the concrete
answer to the round-4 objection: N_eff was weakly identifiable because the functional was the wrong one.

**The exceedance fraction is a population rate, and the regime coordinate is sigma/threshold.** On the gemm
cell frac is 2.18-2.23e-3 across a 512x N span (ratio 1.02) with over-counts rising 36 -> 18,493, i.e. a
constant rate with a growing count. On the conv cell frac is 0 above N=5.2e5 and 3-4 elements at the two
largest batches. The measured sigma/(g(1+rms|C|)) is 0.226 (gemm) and 0.092 (conv). Reading, declared: at
sigma/threshold = 0.23 the threshold sits inside the bulk of a kurtosis-6.5 marginal and admission is a
population rate; at 0.09 the threshold sits in the far tail of a kurtosis-5 marginal and admission is an
extremum count of a few elements. That reconciles s164's "1-64 elements at the top of the magnitude
distribution" with a constant rate: they are the same statistic at different sigma/threshold, and the
coordinate that separates them is measurable before any kernel is run.

**The absolute level is weight-keyed.** The alt-weight control sits 6.7 sigma (conv) and 4.6 sigma (gemm)
outside the fixed-weight draw spread at the same batch, so weights are a live covariate of max/sigma. This
does not affect the N trend (weights were fixed inside the sweep) but it does mean the tuple must ship the
weight fingerprint, and any cross-task comparison of max/sigma must fix or record weights.

## Deliverable shape (updated)

Per-task tuple: family, accumulation depth K, output N, measured scale sigma_meas/rms|C|, per-element
kurtosis at block scale, draw-stable max/sigma, sigma/threshold, regime (population rate vs extremum count),
flag status, weight fingerprint, gate. The cross-cell law is now narrower than s165 left it: within a fixed
shape, max/sigma follows a power law with a cell-specific index, and the Gaussian quantile bound is
admissible only with the measured shape factor (1.5-1.7x here) applied.

## Non-claims

Two cells, one seed family each, sm_120 only, engine class changes at batch 1 on the gemm cell (sigma
4.78e-8 vs 2.95e-5, i.e. a gemv-style path) and that is recorded as part of the operation coordinate rather
than controlled; alpha is a shape descriptor from 5-7 points, not an identified extreme-value index; the
anchor is a chunked approximation; intra-kernel nondeterminism was killed 24/24 in s164 and is not retested.

## Falsifiers that would change this

A third family at fixed shape whose block-rms CV grows with N would restore patch structure. A cell where
sigma/threshold ~0.2 but frac still moves with N would kill the regime coordinate. A weight-fixed sweep
whose implied alpha moves with the weight fingerprint would make alpha a weight property, not a kernel one.
