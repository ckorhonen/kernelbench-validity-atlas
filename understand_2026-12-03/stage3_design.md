# Stage 3 — Understanding design reflection, conclusions (session completed 17:16:03Z)

Full transcript: reflect3_t1..t5.json (+ _out).

## Chosen primary direction: A — refereeability predicate WITH instructions

Not a taxonomy. Per KernelBench task, the output is a tuple plus an action:

- (gate, procedure, engine class, rho, frac, class) -> instruction
- instruction ∈ {judge against shipped reference; judge against anchor because the flag is
  undeclared; judge against anchor because the shipped reference is out of budget}

## The measured split that makes this a decision rather than a count

From committed rows (s135_reference_cards_v2.jsonl, 191 cards; 106 are B-only, no A measurement,
declared):

On the 85 rows with both procedures measured, at gate 1e-4:
- both exceed: 27 (conv/conv_transpose, tf32 flag bit-inert — one realization effectively)
- B only exceeds: 27 (all gemm; A rho .007-.056, B rho 2.5-11.3 — matmul tf32 is the mechanism)
- neither exceeds: 31
- A only exceeds: 0

So the reference-side failure count on the same 85 tasks is 27 under the environment default and
54 under the producer-chosen procedure. A factor of two from a flag the harness never declares.
At 1e-2 the same 85 give 83 pass / 2 fail.

## Controls

- Positive: class (iii) = reference out of budget under both procedures, anchor-referenced.
- Negative: class (i) = anchor passes under both.
- Discriminating: class (ii) non-empty = the verdict moves with an undeclared flag; must exist or
  the predicate is degenerate.
- Mechanism test (b): conv rows in class (iii) must be flag-inert engine classes; a TF32-tensorop
  conv row in class (iii) would falsify the flag-inert explanation.

## Honest limits to state in the post

1. 106/191 rows are B-only; the two-procedure test covers 85 rows, not 191.
2. The anchor is chunked fp64 (self-consistency 0.0) — an approximation, not exact arithmetic.
3. Scope: sm_120, torch 2.14.1+cu130, rev 423217d; cross-arch untested.
4. The 27 conv rows rest on the anchor alone (single effective realization), weaker than the gemm
   rows' two-procedure structure.
5. "Unrefereeable" reads as "the shipped reference is out of budget" — the candidate can still be
   judged against the anchor. That is the actionable instruction, not a verdict of hopelessness.

## Deferred candidates

- B (derived budget law over class + conditioning S/(|out|)/budget): one bounded attempt next tick,
  kill at held-out rank < .8 or MAE > .15. Prereg must pre-declare the exponent (0.5 mean-zero,
  1.0 biased), not fit it.
- C (checker composition): folded in as one paragraph + the 1e-2 demonstration.

## 24h milestone order

1. Round-23 delivery debt repair (A.5/§2.3 from one cell table; prose-to-cell binding auditor;
   DETAIL_SECTIONS.md shipped or de-cited; procedure naming on every count). Resubmit.
2. Predicate script on committed rows (prereg in docstring first), with the mechanism test.
3. Post 13 + dataset revision.
4. Then B.

## Change-course trigger

Mechanism test (b) fails on >1/5 of class (iii) rows => publish the split as measured observation
with the mechanism left open; do not force a story.
