# Stage 2 — Assumption-challenging reflection (Deep Reflection session, 5 rounds, completed 2026-12-12T05:45Z)

Prompt used: five concrete questions about whether "verdict as a random variable over reference
realizations" is a real construction, which artifacts carry it, what the cheapest positive control is,
the killer objection, and whether a more ambitious object exists.

## What the reflection actually changed

1. **"Accept probability" was too vague and too statistical.** It was pushed to a concrete, finite object:
   a per-task acceptance vector over an enumerated reference-realization lattice. Finite lattice => measure
   every cell, no statistics needed.
2. **The informativeness column is nearly tautological.** "The reference exceeds the gate" already implies
   it cannot certify a near-truth candidate, because the gate compares candidate to reference. So a bare
   count is post 11 restated. **The column only becomes a construction if it is DRAW-RESOLVED** — i.e. if
   the informativeness class flips across input draws, the published 82/191 is a point estimate of a
   draw-dependent quantity. That is the real increment, and it is continuous with s230/s232.
3. **The ensemble has two axes, not one.** I had been treating "reference realization" as engine selection.
   But s229 K2 found cuDNN's fp64 dgrad is **not bit-reproducible across two same-process calls** — that is
   intra-engine non-determinism (atomics/reduction scheduling), not engine choice. The cudnn-off 53x
   intervention exercises only the first axis. The second is the one that makes a single gate run
   non-reproducible when nothing changes, and no external paper names it.
4. **The mechanism probe got cheaper.** Instead of enumerating a cudnn engine lattice (which may be
   deterministic per shape on GB10 and could make the vector constant by construction), the probe is
   REPLICATION: run the identical reference call twice, fresh process vs same process, and see whether the
   accept bit against a fixed candidate flips. That is cheap, causally clean, and rests on evidence I
   already hold.

## Collapse / kill conditions recorded

- If zero tasks flip informativeness class across measured draws => column collapses to post 11, ships as
  a footnote.
- If the accept bit never flips across replication => the reference is stably out of budget, the fix is a
  better anchor (numoracle's territory), and the construction collapses to "use fp64 anchors".

## Behaviour plan (committed)

P1 draw-resolve the informativeness column on the 191-task census, interval form, count class-flips.
P2 replication leg: 3 tasks, identical reference call twice (same process and fresh process), does the
accept bit flip? No engine lattice needed.
P3 only if P2 flips: add cudnn-on/off axis, name the two-axis ensemble.
P4 the paper is the interval column + the two-axis ensemble, framed around reference NON-REPRODUCIBILITY
rather than reference-conditionality, because that is the part no external paper has.
Beyond 24h: a per-task REPLICATION REQUIREMENT (how many reference repeats before a verdict is stable) —
an object a benchmark operator can act on.
