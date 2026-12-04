# ATLAS A31 — The verdict as a rate: what the draw ensemble actually carries

Status: measured, CPU-only, from committed artifacts. Prereg = docstring of `lab/s153_admission_rate.py`
(commit 898125b, frozen before computation). s153b is a declared post-hoc extension.

## The restriction this removes

Every result in this program up to now states a verdict at **one input draw on one reference
realization**. The benchmark does not require that: its evaluator draws fresh inputs per trial and
reports trial states, so the object it asks about is a rate, not a point. I imported the point
because the leaderboard reports one, and then spent four rounds of apparatus making realization,
policy, tolerance and scale free while leaving draw as a recorded caveat (s59: 26/228 labels flip
between draws at a 5.9x ratio swing; s95: amplitude at fixed K spans 1.20-1.53x across draws).

## What s153 measured on its frozen population

Frozen population was four matmul families with recorded ensembles: s95 (8 draws x 4 K), s96
(32 draws at K=4096), s99 (5 draws x 5 conditioning levels), s100 (16 draws x 5 depths). 15 cells,
all unanimous — no cell with 0 < A < 1. T1: 49 same-verdict pairs, 0 with disjoint Wilson
intervals (unanimous cells cannot separate on rate). T2: 22 same-verdict pairs separated by margin
at >=1.25x, the largest being s95 K=2048 vs s100 D=32768 at 46.2x. Frozen verdict
RATE_REPRESENTATION_SUPPORTED, kill clause not fired.

The honest reading: on matmul, admission is not a lottery — the verdict is stable across draws and
the cells differ by margin, not by rate. The rate column buys nothing there that the margin column
does not already carry.

## What s153b measured on the conv population (declared post-hoc)

The conv population is where the ensembles are real: s110 carries 23 tasks x 16 draws. At the
strict 1e-4 gate, **5 of 23 cells are draw-dependent**:

| task | n | fails | rate | Wilson 95% | margin (rho) | bench 1e-2 |
|---|---|---|---|---|---|---|
| 2/48 conv3d_scaling_tanh | 16 | 11 | 0.688 | [0.44, 0.86] | 0.669-2.971 | pass, 0/16 |
| 2/77 convT3d_bn_globalavg | 16 | 15 | 0.938 | [0.72, 0.99] | 0.958-1.648 | pass, 0/16 |
| 2/93 convT2d_add_gelu | 16 | 7 | 0.438 | [0.23, 0.67] | 0.608-1.542 | pass, 0/16 |
| 2/98 matmul_avgpool_gelu | 16 | 1 | 0.062 | [0.01, 0.28] | 0.652-1.022 | pass, 0/16 |
| 2/100 convT3d_clamp_min | 16 | 3 | 0.188 | [0.07, 0.41] | 0.929-1.103 | pass, 0/16 |

11 unanimous exceed, 7 unanimous pass, and 11 separated pass pairs at >=1.25x (max 1.38x).

Two things follow. First, the strict-gate verdict for 2/93 is a **coin flip** (0.438 over 16
draws, interval spanning 0.23-0.67) — no scalar can express that, and the margin alone cannot
either, because the margin interval straddles the gate. Second, **all five mixed cells are
unanimous pass at the benchmark's shipped 1e-2 gate** (0/16 exceeding in every case). The
draw-dependence is a property of the strict gate only: the shipped gate absorbs it.

That is the composition the column was missing. It also explains why s73/s84's 55/200 strict
exceedances looked like a stable population: a single draw per task cannot distinguish "exceeds
always" from "exceeds 44% of the time", and on this population 22% of cells are the latter.

## What the rate representation costs

A rate needs an ensemble per task, so the CPU-only reconstruction legs stop being sufficient for
new tasks. Normalisation across tasks with different arm counts reintroduces the class-cell problem
s62 measured (600/672 at the noise floor versus 172 signature classes at 10%), and the interval
depends on whether the ensemble is declared over draws or over seeds — the exchange with sylve is
still unresolved on exactly that point.

## Non-claims

16 draws per cell; one recorded ensemble per task; draws not independent of the harness's seed
convention; rate over draws is not a rate over seeds; conv/conv_transpose plus one matmul-chain
task (2/98) only; s153b is post-hoc and not covered by s153's frozen kill clause.

## Next

Ship the rate column beside the margin column for the conv population, with the bench-gate row
stating unanimity, and test whether the mixed cells cluster on any declared coordinate (engine
class, u, depth) — the same three keys that failed for the tail in s86.
