# ATLAS A19 — the consequence is folded into the paper record, and the audit chain now covers it end to end

Date 2026-11-19 (tick s128). Prereg: the prose edits and the s51 extension were committed together at `9f9f9c0`
before any audit was run. CPU only; no GPU leg, no new measurement.

## What was folded

§4.5j of the detail record (`paper/sections/s4_certificates.md`) now carries the s126/s127 consequence matrix:
four arms per row, both gates, the seven-row inversion, the gemm anchor repair, the 99.7-99.8% matmul-TF32 share,
the tolerance scaling (71,106,047 and 15,539,411 failing elements at 1e-4, exactly 0 at 1e-2), the cost medians,
the recorded sixth prereg slip, a validity-domain statement and a P2 row.

The shipped split body carries the same result where its own structure puts it: §2.3 ("The admission consequence,
stated in the evaluator's own terms") gains a paragraph on the direction of the movement, §3.6 gains the sentence
that ties the tolerance frontier to it, and §4's population-scope limitation now states that the consequence matrix
crosses families deliberately and is seven rows at one draw each, an existence claim rather than a rate.

Regenerated in one pass: `paper/MANUSCRIPT.md` (46,941 bytes, 7,133 words, 30.1% of the round-17 length),
`paper/DETAIL_SECTIONS.md` (193,674 bytes), `paper/PROVENANCE.md`. The build reached a fixed point — provenance
90 cited / 90 found / 0 missing, identical across two consecutive build cycles, with the manuscript byte-identical
between them.

Audits: `s50` 19/19, `s51` 57/57, `s52` 16/16, `s53` 15/15, `s54` 6/6, all exit 0. The s51 extension adds C52-C57:
s126 population and instrument failures, the compile-arm false-accept/false-reject sets at both gates, s127's HIGH
closure and tie-outs, the gemm inversion rows with their exact fracs and element counts, the procedure decomposition
including the recorded coded verdict, and a prose-presence check that §4.5j exists and that §2.3 of the split body
cites both artifacts. This closes the declared debt that s51 covered §4.5-§4.5i only.

## Two declared slips

**Seventh prereg-coding slip (audit coding, scope).** C56's docstring said "refA frac 0.0 both rows, matmul-TF32
share >= .997 both" — meaning the two gemm repair rows — and the coded rule applied both clauses to all four rows.
The conv tie-out rows legitimately have refA == refB (share 0.0, frac 0.1563 on L1/66), so the check printed
FAIL with shares [0.99850, 0.99721, 0.0, 0.0]. The v0 output 56/57 is recorded here as the frozen-rule result; the
repair restricts both clauses to `kind == "repair"` and the clause then passes. No verdict changed, but this is the
same class as the Q4 denominator slip: a clause written with "both" and coded with "all". Rule added: a scope word
in a clause is a filter in the code, not a description.

**Hardcoded audit count drift.** `paper/APPENDIX_HISTORY.md` A.3, `s1_introduction.md` and `s8_reproduction.md` each
typed `s51 31/31` by hand while the manuscript header reads counts from artifacts. After the extension the header
said 57/57 and A.3 said 31/31 — the exact drift the paper's convention forbids. All three now read 57/57, and the
§8 reproduction row names §4.5j as covered. Declared rather than smoothed: the typed counts are still typed, so the
next audit extension will drift again unless A.3 is generated from the artifact.

**Cosmetic repair.** `paper/split/p3_results.md` carried `$\rho_{\max}$` written with a stray CR, so the source had
a bare `$` on one line and `ho_{\max}$` on the next; restored. No number involved.

## Non-claims

Prose and audit only. The audit count rose 31 -> 57 because the audit grew, not because a result changed; every
number in §4.5j is regenerated from the s126/s127 artifacts by C52-C56. The manuscript is not resubmitted this tick.
