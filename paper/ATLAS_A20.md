# ATLAS A20 — the reference-conditional selector, scored (s128)

Date 2026-11-28. Prereg `lab/s128_prereg.md` frozen pre-run (commit 12ea8c0); runner
`lab/s128_one.py` (one process per row), instrument extension `kb_draw.anchor_rho_stream`;
artifacts `results/s128_selector.jsonl` (28 attempted, 7 ok), `s128_selector_retry.jsonl`
(21 ok after the key/fallback repair), `s128_analysis.json`.

## What was asked
The W4 revisit (reflection Czrsu71tbooEOxQo) set one falsifiable bar: a reference-conditional
admissibility rule must beat s58's arm-class baseline 96.4286% on held-out rows, else the
dispatcher stays descriptive. s128 extended the s126 consequence matrix from 7 decidable rows
to a stratified sample of the 191-row map and scored one frozen, parameter-free rule.

## Population
28 of 29 sampled rows produced usable records; L1/63 (conv, 2.14e9 elements) is excluded —
its whole-model fp64 anchor needs 17.1 GB against 11.7 GB free after the row's reference tensors
are resident, so the row OOMs. Declared exclusion, not a silent drop; the conv|TF32 exceed
stratum keeps three other rows. Final population: conv 5, conv_transpose 4, gemm 9, elementwise 1,
softmax 1, other 1, pool 1, reduction 2, plus the four s126/s127 tie-out rows — 27 rows, 81 cells.
Draw: one per row, protocol s110 seed 0.

## Frozen rule and its score
R*: predict the benchmark verdict pass_ref = TRUE iff the arm's declared procedure equals the
reference's, or rho_ref(1e-4) <= 1.0, with rho_ref measured this run against a chunked fp64 anchor.

| rule | cells | accuracy |
|---|---|---|
| R* (frozen) | 81 | 71/81 = 0.8765 |
| R* on candidate arms only (compile_B, compile_off) | 54 | 53/54 = 0.9815 |
| B0 arm-class (s58 generalization) | 81 | 62/81 = 0.7654 |
| B1 always-admit | 81 | 59/81 = 0.7284 |

**The frozen kill fired: 0.8765 <= 0.964286, so the dispatcher stays descriptive.** The gap is
not spread across the population: it is one arm. The nine ref_A failures are all conv/convT rows
where ref_A is bit-identical to ref_B (rho_cand exactly 0.0, rho_ref 1.1-5.0) — the declaration
says the procedures differ (matmul tf32 off) but the flag is inert on cuDNN conv, so the rule
predicts a fail where the evaluator records a pass. On the two arms a dispatcher would actually
choose, the same rule scores 53/54 = 0.9815, above the bar, and its single failure is L2/14
compile_B at rho_cand 2.747 (compile's own approximation, not a reference effect).

## The rule's identity axis is wrong in both directions
A post-hoc variant R*_measured replaces declared procedure identity with measured bit-identity
to ref_B. It scores 74/81 = 0.9136: seven failures, all compile_B rows that pass without being
bit-identical (rho_cand 0.0008-0.037). So declaration-based identity over-predicts failure on
flag-inert rows and bit-identity-based identity under-predicts it on numerically-equal rows.
Neither is a usable axis. What survives is the measured margin: over the 32 differing-procedure
cells with positive margins, Spearman(rho_ref, rho_cand) = 0.99982 — a candidate's failure margin
against the reference is the reference's own deviation from truth, at rank level. That is the
same rank-composes-magnitude-does-not result as s121/s123, now measured on 27 rows rather than 11.

## The gate question, and a reconsider-if that fires
At the shipped 1e-2 gate the two candidate arms agree on verdicts on 25 of 27 rows (0.926), and
the two disagreements are exactly L2/14 and L2/18 — the s108/s126 COMP rows. The reflection's
reconsider-if (a) was ">=90% agreement at 1e-2 => nothing to select", so it fires: at the
benchmark's own tolerance there is almost nothing for a reference-conditional selector to choose.
The selector's content is confined to the strict 1e-4 regime and to the two COMP rows.

## The inversion is not family-scoped
reconsider-if (b) asked whether the 1e-4 inversion is confined to conv/gemm. It is not.
Elementwise L1/11 (rho_ref 1.365) false-rejects both accurate arms (rho_cand 1.3665, passing
against the anchor) and false-accepts compile_B (passes vs ref, fails vs anchor). Counts by family
over the non-compile_B cells: gemm 8/16 false rejects, conv 5/14, conv_transpose 4/12,
elementwise 2/2, and zero in softmax/other/pool/reduction — those four families are reference-clean
at this draw (rho_ref <= 0.045), so the inversion tracks reference exceedance, not op class.
That is the useful negative: the consequence generalizes exactly as far as the reference deviates,
and the map already says where that is.

## Controls and instrument findings
K1 in-process repeat bit-identical on 26/27 rows; the exception is L1/72 conv_transpose, the known
dGrad repeat non-determinism (s109/s112), consistent with the record. K3 tie-out to s126/s127 is
exact on 4/4 shared rows (rel 0.0 on rho_ref). K2 needs a scoped reading: `anchor_rho_stream`'s
self-check compares the fp64 chunk against the *fp32 reference*, so it measures the reference's
deviation on that slice (1.8e-7 to 4.0e-4 across rows) rather than anchor reproducibility — it is
a deviation probe, not a reproducibility gate, and it agrees with rho_ref by construction.
Two instrument repairs were needed and are committed: the streaming anchor (so no full fp64 copy is
held for >4e8-element populations) and per-row process isolation with a 420 s wall cap (the first
attempt lost 22 rows to a KeyError in my own comparison wrapper and one row to OOM).

## Ship decision
The dispatcher does not ship as a selector. What ships is (i) the measured margin identity —
rho_cand tracks rho_ref at rank 0.99982 over 27 rows, 32 cells — and (ii) the gate-scoped negative:
at 1e-2 the arms agree on 25/27 rows, so reference-conditional selection has no room; at 1e-4 it
has room exactly where the reference exceeds. The atlas keeps the categorical dispatch surface and
the per-shape admission cost; the selector is a diagnostic layer over the map.

## Non-claims
One draw per row; 27 of 191 rows; verdicts only, no timing claim (medians recorded under idle GPU,
not used); compile_B "shares the reference's procedure" is a declaration, not a guarantee.
