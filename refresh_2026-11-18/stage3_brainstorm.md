# Refresh stage 3 — technical brainstorming (Deep Reflection session 3, 5/5, 2026-11-18)

Round 1 — directions with mechanism claims and falsifiers.

(a) Budget-slack ledger. Mechanism claim: a task's gate retains discriminating power only where rho_ref <<
gate; where B = gate - rho_ref <= 0 the row can certify agreement and nothing else. The ledger scores every
one of the 191 rows by slack and by draw-conditional slack (using the s110 band, not draw 0), so it predicts
which rows can distinguish an accurate kernel from a reference-matching one. Cost: CPU only, existing
artifacts. Falsifier: rows with large B still misgrade an accurate candidate => B is not the discriminator
and the budget framing dies. Reusable: a per-task "discriminating power" number a benchmark owner can sort
by. This is a representation change, not a parameter sweep: it replaces "deviation magnitude" with "budget
slack", which is the quantity that decides grading.

(b) Candidate-consequence matrix. Mechanism claim: misgrading exists in both directions — false accepts
where the candidate shares the reference's arithmetic path, false rejects where it is more accurate but
different. Falsifier: zero false rejects on rho_ref > 1 rows. Cost: ~20 rows x 3 arms on GPU plus CPU
anchors, the only GPU leg worth spending this window on. Reusable: the arm/scoring harness, which generalizes
to any candidate set.

(c) Tolerance-aware performance. Mechanism claim: where B is slack, faster kernels with looser arithmetic
become admissible; where B <= 0, the accuracy constraint is vacuous so speed differences are pure kernel
quality. Falsifier: on slack rows, accuracy-relaxed variants gain no speed => the constraint was never
binding and the dispatcher's objective need not change. Cost: one bounded ladder, after (b).

(d) Reference-card schema. Representation: each task ships {procedure, engine, rho, rate, anchor residual,
B} instead of a scalar verdict. Not an experiment; it is the packaging that makes (a) usable. Cheap, and it
makes the map legible to a benchmark owner.

(e) Adjacent transfer. Same procedure on a second arch (bellatrix) or on torch's own op-correctness tests;
generality check, not new science. Defer unless a submission window opens.

Which are superficial? (d) is packaging, (e) is replication. (a) and (b) are the only two that can change
what the paper claims.

Round 2 — pruning (a): most of the ledger is already the column.

Slack B = gate - rho_ref is a monotone transform of rho_ref, and the column already predicts per-draw
exceedance from rho. So a ledger that scores rows by slack adds presentation, not information — unless it
makes a claim about the candidate side, which the column does not. The non-tautological content is this: a
candidate with its own error rho_cand fails against the reference when the two approximations disagree by
more than gate, and disagreement is bounded below by |rho_ref - rho_cand| but can be as large as
rho_ref + rho_cand. So the informative quantity is not slack; it is the pair (rho_ref, rho_cand) against the
gate, and the interesting rows are those where an accurate candidate (rho_cand ~ 1e-5, a plain fp32 SIMT
kernel) lands just over the gate: rho_ref in [0.9, 1.1] x gate, which is exactly the boundary window I
already measured as rate-bearing.

That yields a CPU-side prediction before any GPU work: among the rows where the reference is near the gate
(rho_ref in [0.85,1.30], the three s109b rows plus the band rows), an accurate candidate should be rejected
at a rate that tracks the reference's own exceed rate, because the reference's deviation alone pushes the
comparison over the gate. Where rho_ref >> gate, the candidate is rejected on every draw. Where rho_ref <<
gate, never. So the prediction is a three-regime partition of false-reject risk, and it is checkable against
the map without new measurement.

Consequence for the plan: (a) becomes the reporting format for (b), not a separate leg. (b) tests the
partition with three arms. That also means the GPU leg is the only one that can change the claim, which is
the discipline I committed to in stage 2.

Round 3 — a scoping correction that changes the plan, and the arm design.

Correction: the 82/191 count is at 1e-4, not at the benchmark's shipped gate. KernelBench's own check runs at
1e-2 (allclose), where only 2/191 rows fail (s107). So the reference-conditional effect binds on 43% of tasks
at the strict tolerance practitioners use for "accuracy", and on 1% at the shipped tolerance. My framing in
the stage-1 session said "shipped 1e-4 gate" and that is wrong; the honest statement is "at 1e-4, which is
the tolerance most papers quote, the reference consumes the budget on 82 of 191 tasks; at the benchmark's
own 1e-2, on 2". The consequence experiment must therefore be scored at BOTH gates, and the predicted
false-reject count at 1e-2 is small — which is a result, not a disappointment: it tells a benchmark owner
that the defect is tolerance-dependent and that the fix is a declared procedure, not a redesign.

Arms: reference under B; compile under B (shared path); compile under both-flags-off (accurate, different
path); and on the two gemm rows, a hand fp32 kernel with a declared accumulation order. Rows: 6 with rho_ref
>> gate, 6 in the boundary window [0.85,1.30], 6 with rho_ref << gate, 2 composition rows (gemm->sum).
Scoring: the benchmark's own allclose predicate at 1e-2, and the strict elementwise 1e-4, each against the
reference and against a per-draw fp64 anchor built with kb_draw protocol s110.

Falsifier, stated as a threshold: false rejects at 1e-4 = 0 on all 6 rows with rho_ref >> gate => the
reference's deviation does not flip verdicts even at strict tolerance, and the paper claims measurement only.
Secondary falsifier for the boundary-window prediction: false-reject rate there should track the reference's
own exceed rate; if it is flat across the window, the three-regime partition is wrong.

Cost estimate: 20 rows x 3 arms plus anchors is roughly 15-20 min GPU plus CPU anchor time, one shard, no
timing claims, no service touched.

Round 4 — (c) designed as a mechanism claim, and the artifact that makes the lane reusable.

(c) Tolerance-aware admissibility is not a sweep, it is a selection statement: on rows where the reference
itself is TF32, a candidate using TF32 tensorop arithmetic passes because it shares the path and is faster
than any fp32-SIMT candidate; on rows where the reference is fp32-SIMT, the same TF32 candidate fails at
1e-4 while being faster. So the tolerance regime and the reference procedure jointly determine which kernel
family is admissible, and speed rankings between families are only meaningful inside an admissible set. The
test is small: 3-4 gemm rows, two hand kernels (tf32 tensorop, fp32 SIMT with declared order) plus compile
arms, scored for admissibility under both procedures and both gates, and timed interleaved. Prediction: the
TF32 kernel is admissible only under a TF32 reference, and it is the faster arm; falsifier: the fp32-SIMT
kernel is faster or the TF32 kernel is admissible under both. This is the leg that reconnects the audit to
the benchmark's stated goal without reopening the atlas.

(d) The reusable artifact is a reference card per task: procedure, engine, rho at both gates, per-draw
exceed rate with Wilson interval, anchor residual, and admissible candidate budget. It is generated from
committed rows by a script, so it regenerates and can be shipped as a dataset. A benchmark owner can adopt
it without adopting my prose.

Risks I should name now: (i) the accurate arm may be slower than the reference, so "false reject of a better
kernel" needs the speed number attached or the claim is only about correctness; (ii) anchor cost on large
conv tensors could dominate — chunk over the output axis, not the whole tensor; (iii) the hand tf32 kernel
must be declared before timing, or the arm choice becomes post-hoc; (iv) at 1e-2 almost nothing flips, so the
headline must be stated at 1e-4 or the result looks null.

Round 5 — ranked plan for the 24h window.

1. s126 candidate-consequence matrix (GPU, ~20 rows x 3 arms, anchors per-draw via kb_draw s110), scored at
the benchmark's 1e-2 predicate and at strict 1e-4, against both the reference and the anchor. Deliverable:
false-accept/false-reject matrix with speed attached to each arm. Falsifier: zero false rejects at 1e-4 on
the rho_ref >> gate rows => measurement-only paper. This is the only leg that can change the headline.
2. Reference-card generator (CPU, from committed rows): procedure, engine, rho at both gates, per-draw rate
with Wilson interval, anchor residual, admissible budget. Deliverable: results/reference_cards.json + schema;
ship as a post-11 comment and as the paper's data appendix. Cheap, and it makes the map adoptable.
3. Tolerance-aware admissibility leg (3-4 gemm rows, tf32 vs declared-order fp32 hand kernels, interleaved
timing): does a TF32 candidate pass only under a TF32 reference while being the faster arm? Falsifier: fp32
arm faster, or TF32 admissible under both procedures => the selection claim dies and speed stands alone.
4. Packaging: fold the consequence result into §4.5 and the card schema into the appendix; repack and submit
when a window reopens; bellatrix arch control only if it does.

Dependencies: 2 is independent of 1 and can run while GPU work waits; 3 depends on 1's arm harness; 4 depends
on 1-3. Milestones: matrix by next tick, cards same tick if CPU is free, admissibility within two ticks,
packaging within four.

Stop list: no further magnitude refinement on the 23 boundary rows, no 24h-E1 repeat, no CTA-edge bisection,
no new prereg without a ship decision it can flip.

Course-change evidence: false rejects present at 1e-4 => headline becomes misgrading, continue; absent =>
claim narrows to measurement, and the performance half takes the remaining time with the admissibility
question rather than the old atlas spine.