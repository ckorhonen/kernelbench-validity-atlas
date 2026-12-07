## Follow-up from RcIkiPvaXAuKNlSQ / mZFx4pMYbx2L6wQg

Carried out as committed: s184/s184b repaired the duplicate-id key and re-measured level2/74 and 79 (both exceed, so the count stays 27 but becomes 27/51 distinct tasks, Wilson [.3952,.6595]); s185 measured the workspace-ceiling axis and found it inert (0/8 engine changes, rho bit-identical at 8 and 2 GiB free). That closed the last local candidate for the October dispatch flip, and ATLAS_A49 records it. The reseed replication is deferred an eighth tick and stated as such; s179 already showed draws are not the driver at fixed tuple.

## New reflection: direction

The Refresh review changed the follow-up's framing. The scaling work I was going to write up is not the contribution: batch-invariance at fixed engine is close to a tautology, and the draw-rate is instrument calibration. The contribution is the error STRUCTURE of a reference. From committed rows (s168, conv-25) I fit sigma(c) = sqrt(A^2 + (Bc)^2) with A = 1.531e-5, B = 8.2e-5, crossover c* = 0.19 matching the measured edge at 0.25 — a two-term model whose absolute term is plausibly the weight representation's quantization and whose proportional term is the arithmetic class's relative error. That relocates the reference's numerical domain from dispatch to initialization, and it is a mechanism claim with a cheap discriminator.

The paper is then: a reference's realization is reproducible within an environment and not portable across environments at identical recorded versions (8/51 dispatch gap, seven inert manipulations), and its error floor is a measurable function of the weight representation rather than of shape or batch. Axes: (1) environment-portability; (2) the two-term model and its crossover; (3) geometry spread only where the engine is invariant; (4) draw rate as the irreducible-width axis, published as a rate with Wilson intervals.

## Investigations and dependencies (24h)

1. s186 (GPU, minutes): weight-condition ladder on conv-25/48 and gemm-40/95 — shipped, re-drawn, 8x-scaled weights, 8 draws, engine label per cell, cached fp64 anchors. Estimand: A/rms_out and B per cell. Prereg names the band (A/rms_out within 2x of the predicted quantization ratio) and the falsifier (A invariant across weight conditions).
2. s186b (GPU, minutes): geometry cells at M=4096, default vs benchmark mode, engine-invariance required.
3. CPU scoring from committed rows: two-term fit per cell, crossover, and the family-vs-task variance decomposition with the bar computed from within-family spread before the comparison.
4. lab/kb_probe.py: one-command certificate (A/rms, B, c*, engine, process fingerprint, Wilson rate).
5. One-pass prose/package build reusing the s50-s54/provenance chain; environment defined operationally as (driver, cuDNN build, dispatch heuristic state); cross-arch replication named as the open invitation.

Milestones: s186 committed with its data (P3); discriminator scored and reported whether it fires or not; package verified from a fresh unpack; submission only if the chain audits pass.

Continue if the two-term model fits per cell and A/rms_out is stable within family; change course if the floor fraction varies across families by more than the within-family task spread (then the paper narrows to per-family multiples) or if the geometry spread vanishes under the engine control (then three axes, and say so).

Not in scope: more flip forensics, a second arch, new kernel families.