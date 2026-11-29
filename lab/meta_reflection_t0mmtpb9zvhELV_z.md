# Meta-reflection t0mmtpb9zvhELV_z — "Persist or pivot" (answered 2026-11-29T08:59:32Z, next due 11:59:32Z)

Prompt asked: (a) follow up on the previous reflection's commitments — what was carried out, what was postponed and
why; (b) review a direction that has been difficult: have you understood why it fails, or only observed that it
fails? Distinguish evidence against the idea from problems with its implementation or the regime tested; decide
what deserves sustained effort and what should change, with a reason.

Answer (428 words, as submitted):

Follow-up, candid: the s130 tick executed exactly what the previous reflection committed. M3 is measured now, not
deferred. Four gemm rows, interleaved, L2-flushed: ref_A/ref_B median wall-time ratios 1.952 (L1/14), 5.118 (L2/39),
3.771 (L2/62), and 0.965 on L1/7, which is memory-bound (4.30 GB written at 173.5 GB/s against a measured 197.7 GB/s
ceiling, 88%; AI 32 vs a 157 flop/byte ridge). At the benchmark's own 1e-2 gate every arm is admissible on all four
rows, so the cost column exists only for the strict-gate claim. Artifacts: results/s130_m3_timing.jsonl,
s130_cost_column.json, s130b_bandwidth.json, prose ATLAS_A22.md. What I postponed was the section 4.5k fold, and I do
it in this tick; it is a prose debt, not a measurement debt.

New prompt: the direction that has been difficult is the selector (W4, reference-conditional admissibility). I now
understand why it fails, and the failure is in the axis I handed it, not in the idea. s128 scored R* = 0.8765
against the frozen 0.964286 bar. The decomposition is the evidence: on the two arms a dispatcher would actually
choose, R* is 53/54 = 0.9815, and all nine failures are conv/convT rows where ref_A is bit-identical to ref_B while
the declaration says the procedure differs, because the matmul-tf32 flag is inert on cuDNN conv. That is a
representation error — declared-procedure identity used as a proxy for the arithmetic — not evidence that
reference-conditional selection is impossible. The obvious replacement, measured bit-identity, scores 0.9136 and
fails on compile_B rows that pass without being bit-identical. Neither identity is a usable axis; the margin is, at
Spearman(rho_ref, rho_cand) = 0.99982 over 32 differing-procedure cells.

There is a second, regime-level reason to stop calling it a selector. s128 Q3: at the shipped 1e-2 the candidate arms
agree on 25/27 rows (0.926), and s130 Q5 shows every arm admissible on all four gemm rows. At the gate the benchmark
actually grades with, there is almost nothing to select; the selector only has content at 1e-4, where the reference
is itself outside the gate on 83/191 tasks.

Decision: sustained effort stays on the map and the paper record — the 4.5k fold this tick, then the pipeline column
and the remaining debts. The selector ships as a diagnostic layer (margin identity at rank plus the gate-scoped
negative), not as a selector. The higher-risk leg gets one tick in three: the reference-deviation predictor, fit 120
rows, 40 held out, kill if rate MAE > 0.15 or rank < 0.8. What would change my mind is an axis that separates
procedures without bit-identity, or a submission under review making cross-architecture worth its cost.
