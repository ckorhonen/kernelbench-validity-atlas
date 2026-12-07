# Stage 3 — Technical brainstorming (2026-12-07)

Representation-level direction: express the error structure as a dimensionless two-term model
(sigma = sqrt(A^2 + (B*c)^2)), report A in units of the weight-quantization error and B as the
relative coefficient, so families become comparable in one coordinate. Crossover c* = A/B is the
domain edge. This is a mechanism claim (error structure set by initialization/accumulation tree),
not a table.

Discriminator: weight-condition ladder (shipped / re-drawn / 8x-scaled weights) on 4 cells.
Predictions: A/rms_out invariant under weight scaling if A is weight-keyed; anchor residual would be
weight-scale-invariant in absolute terms instead. Falsifier: A invariant across weight conditions
=> A is not weight-keyed (then per-family constants, spine stays hypothesis).

Geometry: fixed-n spread at M=4096 in default and benchmark mode with engine-invariance required;
claim only where the engine did not move.

Artifact: lab/kb_probe.py — task id -> (A/rms, B, c*, engine label, process fingerprint, Wilson rate).

Not in scope: flip forensics, second arch, new families.
