# Revival lane — stage 2 assumption-challenging reflection (2026-12-08)

Deep Reflection session completed 12:36:56Z, five rounds.

## What the rounds established

**1. The old failures close a representation, not a school.** Every failed experiment (A6/A6f geometry,
A8 frac_over compression, s85/s86 tail geometry, s74 bias-vs-tail) tried to predict a CONTINUOUS
magnitude from a CONTINUOUS coordinate. None tried to predict a VERDICT from a CATEGORICAL cell. The
strongest counterexample — s105c's 80x conv-vs-gemm gap at the same engine class — was shown by s106 to
be a flags-crossing join, so the categorical claim survived its own best counterexample.

**2. The artifact risk is real and has a name.** My measurements are one draw, one arch, one venv,
reduced shapes. The categorical pattern could be labelling convenience. Counter-evidence: s96 resolved
eight profiled draws to ONE cutlass instance while the amplitude still varied 1.41x — class stable,
within-class magnitude variable, which is what a grammar predicts. Direct falsifier still unrun:
per-draw engine labels varying within a tuple would destroy the key.

**3. The census is a negative result about one axis, not a positive about a grammar.** s199 proves
orientation-invariance. What makes it grammar-relevant is the gate vector 55/6/0/0 — a monotone
response across four tolerance values on an exhaustive population. Falsifier: if engine class does not
interact with tolerance, tolerance alone is the key and "grammar" overclaims.

**4. The conflation is visible in my own prose.** A8's COMPRESSION_PARTIAL was written as a failure of
the atlas when it was a failure of ONE statistic (frac_over, an extremum) while another (rho_max, a bias
statistic) compressed at .986. Two statistics, opposite answers, reported as one verdict.

**5. A genuine revival requires held-out prediction.** Enumerate cells, measure per-cell rates with
intervals, show cell count small and stable, predict a verdict on a shape the cell was not fitted on.
A cosmetic rerun would rename rho_max a coordinate and re-run the same LOO regression.

## Round 2–5 additions

- A uniform population (all 55 rows in one cell) cannot distinguish a table from a lookup. The census
  alone cannot be the revival; it supplies one axis.
- s106's lesson generalizes: a categorical coordinate is only as good as the flag configuration it was
  measured under, and my map mixed configurations. The revival must re-measure under one declared config.
- **s200's FLOOR_NOT_IDENTIFIED_BY_OBJECTIVE is WITHDRAWN.** The reviewer's refit reproduces exactly
  (A=2.13996e-8, B=2.96533e-5, RMS_log=0.002019); a ±10% move in A raises RMS to 0.0354–0.0376 (17x).
  The intercept IS identified. s205 (this tick) reproduces both the stored and reviewer numbers.
- c* must come from the log-space optimum: gemm-95 c* = 0.000721, not the shipped 0.01362 (19x).

## Mechanism statement carried forward
Reference deviation is a rounding-tree property of a realized arithmetic path, so a verdict is a function
of (path, gate, statistic) — not of the task. The open question is whether those axes form a finite table
whose cells predict verdicts on shapes they were not measured on.
