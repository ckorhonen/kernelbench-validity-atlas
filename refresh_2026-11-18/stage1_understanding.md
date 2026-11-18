# Refresh stage 1 — understanding (Deep Reflection session 1, 5/5 rounds, 2026-11-18)

Round 1 — what the result is, where it binds, what a designer changes.

(1) Meaning. The verdict is a comparison between two approximations, not a measurement of the candidate. On L2/14 the compile arm's deviation from fp64 equals the reference's to every printed digit (16.4779), and both sit 16x outside the shipped gate while passing the benchmark's own allclose. So the gate certifies agreement, and its false-negative rate is set by the reference's own arithmetic. A benchmark designer's minimal fix is not a tighter gate but a declared reference procedure plus a decomposition: verdict = f(candidate-vs-exact, reference-vs-exact, gate), with the second term published per row. Grading a candidate against a reference whose own error consumes the budget is a comparison of noise.

(2) Validity boundary. The effect binds where reference error approaches gate scale: TF32 tensorop engines reached through conv/convT/gemm with C>=32 or large K, plus compositions where a reduction after GEMM converts per-element error into cancellation-driven tail events (gemm->sum, L2/14, L2/18). It does not bind on fp32-SIMT elementwise/reduction classes (rho ~1e-3, 95 rows). The boundary is therefore a property of the arithmetic path, not of the op name: same engine class, conv vs gemm rho differ ~2x under one procedure, and 80x across procedures.

(3) The smallest extension is not another 191-task sweep; it is a stratified probe. The map already inventories 191 rows by engine class, depth and frac. Take ~20 tasks spanning 10 op classes, run reference under both flag regimes plus a fp64 anchor, and test whether the computed column predicts frac and rate there. Falsifier: rate error >0.375 on more than 1/3 of the stratified sample => the column is conv/gemm-local and the claim narrows to those classes.

(4) The strongest next experiment turns the audit into a scoring statement: rescore real candidate kernels (our own hand kernels and torch.compile arms) against a fp64 anchor as well as against the reference, and report the disagreement set — kernels that pass while failing exact arithmetic, and kernels that fail while being accurate. That is the claim a benchmark owner must act on, and it is measurable in a few GPU hours.

Round 2 — the weak assumptions, and the one that matters most.

Weakest assumption: that a fp64 anchor is the ground truth the benchmark means. KernelBench's stated
requirement is to preserve the operation's specified behaviour at the stated dtypes and tolerances, so the
legitimate reference is the operation's real-valued mathematics; my anchor is a chunked CPU fp64
computation, which is one realization of that, not a canonical one. Conv in fp64 on the same GPU can pick a
different algorithm and its own accumulation order, so "reference error" is measured against a third
approximation, not against truth. The claim survives because the anchor's own error is 1e-15-1e-16 (s122b
K2), four orders below the gate, but I should stop calling it exact.

Second: the draw band describes a distribution the benchmark never samples. KernelBench evaluates one
seeded draw per task. A rate is honest as a robustness statement ("this row's verdict is draw-conditional"),
but the interval [79.3,84.6] mixes a design effect computed over hypothetical draws into a count observed on
one. That is defensible only if I say the count is an estimate of the count under redraw, not a confidence
interval on the observed count. s118 did say this; the post's headline does not.

Third, and the one that matters: I measured the reference's error, not verdict flips on real candidates.
Whether a 16x reference deviation changes an outcome depends on where candidates sit. s108 already showed
the discriminating case: a candidate that shares the reference's arithmetic path (torch.compile under the
same flags) deviates identically and passes, while a candidate that is more accurate than the reference but
uses a different arithmetic path can fail. That is an inversion of the intended ordering, and it is the only
part of this lane that a benchmark owner must act on. I have not measured its frequency — the audit has
never scored a real candidate set against the anchor.

Fourth: the engine label is a dominance observation, and my relabelled column is a share-threshold proxy;
causality rests on the profiler naming, not on an intervention. s112 did the intervention (engine present
across draws, share 9.7-23.4%) and showed the engine is stable while frac swings 4.4x on one engine, which
means engine presence is necessary but the swing is arithmetic-draw — so my mechanism story is only half
attributed, exactly as s112 recorded.

Unresolved difficulty I keep deferring: the pipeline column for reduction/matmul rows, which is what would
let the same reasoning apply to the 95 non-conv rows instead of the 33 conv/gemm ones.

Round 3 — the reformulation that changes what "optimal" means, and the experiment that tests it.

(3) If the gate is a budget and the reference consumes part of it, then the admissible error budget for a
candidate is B = gate - rho_ref, not gate. For the 82 rows where rho_ref exceeds 1e-4, B is negative: no
candidate can be certified accurate at that tolerance, and the only candidates that pass are those that
reproduce the reference's error, i.e. that share its arithmetic path. That is the mechanism-level
reformulation — a tolerance-aware objective is maximize speed subject to |candidate - exact| <= B, and where
B <= 0 the row can certify agreement only, never accuracy. It changes the selection problem: on those rows a
faster kernel that is more accurate than the reference is inadmissible by construction, so a dispatcher
trained on benchmark verdicts learns the reference's arithmetic, not the operation's mathematics.

(4) The experiment follows directly and is cheap. On ~20 map rows stratified by class (conv, convT, gemm,
gemm+reduction, and fp32-SIMT controls), build three candidate arms: torch.compile under the benchmark's
flags (shares the reference path), torch.compile under matmul-TF32-off (different path, more accurate), and
for two rows a hand fp32 kernel with a fixed accumulation order. Score each arm twice — against the
reference with the shipped allclose predicate, and against the chunked fp64 anchor elementwise at 1e-4 and
1e-2. The deliverable is a 2x2 disagreement matrix per row: pass-vs-reference/fail-vs-anchor (false accept)
and fail-vs-reference/pass-vs-anchor (false reject).

Prediction, stated before the run: false rejects concentrate on rows with rho_ref > 1 whose candidate uses a
different arithmetic path, and false accepts concentrate on rows where both arms share the path (s108's
L2/14 case, deviation identical to every digit). Falsifier: zero false rejects across all rows with rho_ref >
1 => reference deviation does not flip verdicts on real candidates, the lane is an audit with no scoring
consequence, and the paper's claim should be stated as a measurement of the reference, not of the benchmark.

Two design cautions I owe myself: the anchor must be built per-draw with kb_draw protocol s110 so prediction
and measurement share the tensors, and the hand kernel's accumulation order must be declared before the run,
because otherwise "more accurate" is a claim about an unstated algorithm.

Round 4 — the strongest objection, and what it does to the direction.

Objection: every numerical benchmark compares approximations, so "the reference has error" is unsurprising
and the result is a curiosity unless it changes a published number. I think it does, and the evidence is
already in hand rather than hypothetical: changing one undeclared flag moves the benchmark's own strict-gate
count from 55/200 to 83/191 (s107) and moves individual gemm rows by 11-358x (s106d). The declared tuple in
KernelBench specifies dtype and tolerance but not the library arithmetic procedure, so two papers can report
different pass rates on the same tasks, same GPU, same seeds and both be "correct". That is a reproducibility
defect in the benchmark, and it is the version of the claim a benchmark owner must act on. The stronger form
of my contribution is therefore not "the reference is inaccurate" but "the verdict is not a function of the
declared inputs" — a stability statement, with the measured decomposition showing where instability lives.

What that implies for direction: the candidate-scoring experiment is the right next move because it converts
stability into consequence — false accepts and false rejects on real arms. But I should resist the pull to
keep auditing: the lane's remaining debts are mostly small diagnostics on the same 23 rows, and the map's
168 diagnostic rows are already declared as such. The paper is complete in prose and green in audit; the
marginal value of another diagnostic leg is lower than the marginal value of one consequence leg plus a
submission.

Counter-consideration: the original program's performance half — hand kernels vs torch.compile as f(shape) —
is where the benchmark's stated goal lives, and it has been dormant since the atlas reframe. Reviving it now
would mean re-entering a lane that already produced two reframes and one retraction. I would rather ship the
reference-conditional result as a complete, checkable contribution and then, if time remains in the 24h plan,
run one bounded performance leg that uses the new budget decomposition: compare hand-kernel speed against the
admissibility frontier B = gate - rho_ref, so the dispatcher's target is accuracy-adjusted rather than
reference-matched. That reconnects the audit to optimization without reopening the atlas.

So the plan's spine: (i) consequence experiment on candidates, (ii) stability statement quantified across the
two procedures on the rows that matter, (iii) ship, (iv) only then one bounded performance leg.

Round 5 — conclusion of the understanding session.

The defensible claim is a stability statement, not an accuracy statement: a KernelBench verdict is not a
function of the declared tuple, because the reference's arithmetic procedure is undeclared and moves the
benchmark's own count (55/200 under one regime, 83/191 under another) and individual rows by 11-358x. The
mechanism is decomposed and measured: TF32 tensorop engines reached through conv/convT/gemm, with tail
amplification where a reduction follows the GEMM; the computed column predicts per-draw exceed rates exactly
on 304 cells, so the row-level verdicts are rates, not points. The validity boundary is arithmetic-path
shaped, not op-name shaped — same engine class differs 2x by class under one procedure and 80x across
procedures — and the fp32-SIMT classes (95 rows) are unaffected.

What follows for the task: the budget decomposition B = gate - rho_ref is the reformulation. Where B <= 0 the
gate can certify agreement only, so a candidate is admissible if it reproduces the reference's error; a more
accurate kernel is inadmissible. That is the mechanism by which benchmark-trained selection learns the
library's arithmetic instead of the operation's mathematics.

Next investigation (s126, this plan): a candidate-consequence matrix on ~20 stratified rows — compile-under-B
(same path), compile-under-A (different path, more accurate), and two declared-order hand kernels — scored
both against the reference and against the fp64 anchor, reporting false accepts and false rejects. Falsifier:
zero false rejects on rows with rho_ref > 1 => no scoring consequence, and the paper claims measurement of
the reference only. Second leg: the procedure-stability delta on the same rows as a reproducibility number.

I am dropping, deliberately: further magnitude-model refinement on the 23 boundary rows (the column already
validates), the 24h-E1 repeat, CTA-edge bisection, and the bellatrix same-arch control unless a submission
reopens. The atlas performance half returns only after the paper ships, as one bounded leg using B.