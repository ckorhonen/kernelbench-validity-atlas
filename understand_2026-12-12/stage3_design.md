# Stage 3 — Exploration design (Deep Reflection session 2, 5 rounds, completed 2026-12-12T05:47Z)

## Candidates, as required (construction, why outside the boundary, what it must not duplicate, first
control, signal of construction power)

### A (primary) — pair-stability matrix / reference-realization ensemble
Construction: a benchmark verdict is a function of (candidate realization, reference realization). Both
sides are draws under the harness as shipped. The new object is the **pair-stability matrix**: the joint
distribution of accept outcomes over reference draws × candidate draws, measured by replication under the
harness's own (undeclared) flags, plus a per-task **repeats-to-stability count** — an operational number a
benchmark operator can put in a protocol.
Outside the boundary: all six recent papers (numoracle 2610.38983, Wang 2611.40607, KernelAudit 2611.15506,
Du 2609.22220, Sarkar 2606.20128, Veit 2604.22032) fix one side and vary the other. Nobody measures both.
Must not duplicate: order-robust tolerance (2611 order-robust) derives bands within one implementation
class assuming a fixed class; I claim the class itself is a draw and its reproducibility is measurable.
First control: P1 harness flag audit (DONE — no flag is set; engine unpinned; TF32 live) then replicate the
reference call on 3 strict-stratum tasks and check bit-identity per side.
Signal of construction power: a nonzero repeats-to-stability count on any task means a single-run verdict is
a sample, which changes what a leaderboard number means.

### B — draw-resolved gate informativeness column
Construction: a per-task column of whether the gate can discriminate, as an interval over input draws, with
the count of tasks whose class flips. Outside the boundary: post 11 reports 82/191 as a point estimate.
First control: recompute class membership at the s230 draw-interval endpoints.
Signal: any task flips => the published count is an interval.
Risk: nearly tautological (the reference exceeding the gate trivially implies it cannot certify a
near-truth candidate) and close to my own post 11. **Adjudicated as a special case of A's input axis.**

### C — cross-checker composition study
Construction: do the four existing checker patches (hidden inputs, tighter tolerance, mutation analysis,
fp64 anchor) compose or saturate? First control: union/intersection of flag sets on the 25-task stratum.
Signal: anchor alone flags everything => patch stack redundant, decision rule is cost-ordered.
Risk: highest duplication (Du and KernelAudit both audit patches) and my patch definitions would not match
theirs. **Deferred, not killed.**

## Chosen direction

**A, in its two-sided form.** The reflection's last round converted it from "reference ensemble" to a
two-sided reproducibility decomposition, which does not presuppose which side varies. That is the right
shape for an exploration lane: it answers A, B and C's core questions in one GPU leg without committing to
a story before measuring.

## 24h plan (mechanism-level)

- P1 DONE: harness flag audit from rev 423217d. Result: no cudnn flag set anywhere in eval.py; engine
  unpinned; TF32 at library default; rtol scales by the reference (first arg) in `torch.allclose`.
- P2 (next tick): on 3 declared tasks (2/34 reference-side, L?/68 gemm flag-inert control, one bit-exact
  task as a negative control), replicate reference and candidate separately, 3 repeats each, fresh
  process, harness's own flags; report bit-identity per side and per task.
- P3: pair-stability matrix + repeats-to-stability count.
- P4: write-up as the new object, degenerate case reported as degenerate.

## Milestones and continue/change criteria

Milestone 1 (this tick): harness audit + plan. Milestone 2 (next tick): two-sided replication table.
Continue if either side is non-reproducible on >=1 task. Change course if both sides are bit-stable on all
3 tasks — then the construction reduces to input sampling (B/numoracle territory) and ships as a scoped
negative with the harness-audit finding as its positive part.

## Is this low-impact work?

No, and I will hold myself to it: the harness-audit finding alone (the benchmark's own evaluator never
declares cudnn deterministic/benchmark/tf32, and its rtol scales by the reference) is a citable defect in a
widely used benchmark that none of the six recent papers states. The pair-stability matrix is the
construction on top of it.
