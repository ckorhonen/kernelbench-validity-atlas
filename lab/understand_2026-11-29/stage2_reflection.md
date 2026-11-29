# Stage 2 — Target reflection (completed 15:19Z 2026-11-29)

Question asked: is the missing step a mechanism (rounding-tree model), a measurement (dispatch-tree
identification), or something else?

## Conclusions reached
1. The certificate's object must be a RATE WITH AN INTERVAL, not a point verdict. 5/25 banded rows flip gate
   verdict across draws; s109b's boundary row exceeds on 15/16 draws. So the deliverable is a calibrated interval
   per (task, tolerance, procedure) plus a per-task reference share — the same shape as 82.3125 [79.339, 84.584].
2. The crucial uncertain step is not predicting an opaque reference. It is whether the reference column can be
   indexed by a DISPATCH OBSERVATION (kernel instance key) rather than an fp64 anchor, because an anchor costs
   2-10x the kernel's runtime (s127: 1.07e9 elements; s128: 17.1 GB anchor OOM). Without that, the certificate
   costs more than it certifies.
3. Decisive measured quantity #1: within-instance log-spread of frac on committed rows under top-1 dispatch
   identity, against each row's own draw band. s79c hints 3.66x at n=5 after a containment-grouping correction;
   s75b's 26,083x is a CLASS spread and kills class, not instance.
4. Decisive measured quantity #2 (conditional): a rounding-tree model scored on predicted frac per row, never on
   mean e; structural inputs (depth, per-term count, nominal precision, term magnitudes); 14.01 bits must be an
   OUTPUT. Scaffold = CPU numpy emulation with forced fp32 rounding and explicit chunking; support removal =
   GPU declared chunk tree, then opaque engine instance.
5. Relevance risk named: at the shipped 1e-2 gate the certificate changes nothing (all arms admissible on s130
   rows; 2/191 marginal). Audience = strict-gate users, cross-realization comparators, and attribution.

## Weak assumptions challenged
- "The reference stays measured" is too expensive to be the shipped form.
- A global 9% draw-CV bar is wrong: CV is row-specific (1.12x-1.55x spreads measured), so acceptance must be the
  row's own draw band, with model parameters fitted on other rows (avoids circularity).
- Reporting 14.01 as a fitted parameter would rename the measurement; it must be derived.

## Remaining uncertainties (carried)
- Whether the tile descriptor in a kernel name parameterises the tree well enough to be a predictor input.
- Whether the 1.83% plateau constant survives a second engine family.
- Whether the community wants a rate where it asked for a verdict (unmeasurable; hence declaration standard first).
