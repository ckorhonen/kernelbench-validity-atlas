# ATLAS_A32 — Refereeability predicate: class definitions, actual predicate, finite observation, contract

Date: 2026-12-04. Producers: `lab/s151_refereeability_predicate.py` (classes), `lab/s155_c1_candidate_margin.py`
(reference-scaled diagnostic), `lab/s157_bench_orientation.py` (benchmark orientation, prereg frozen pre-run,
GPU leg), `lab/s158_round26_repair.py` (this consolidation, CPU only). This appendix supersedes
`paper/ATLAS_A30.md`'s C1 paragraphs and `results/s156_instruction_column_v2.csv`; both remain in the package
so the history is legible, and the supersession is stated in DISPOSITIONS.md.

## 1. Class definitions (read from results/s151_predicate.json, not restated)

C1 31 (dual-measured, both procedures inside the anchor budget), C2 27 (producer-only, flag undeclared),
C3 27 (reference out of budget under both procedures), C4 0 (default-only), C5 106 (provisional, no
procedure-A measurement). C3 composition is 2 conv / 24 convT / 1 gemm; the single gemm row is
L2/14 and is out of budget for a reason other than the flag, so the flag-inertness test covers the 26
conv-family rows.

## 2. The actual predicate, stated with its argument orientation

The benchmark calls `torch.allclose(output, output_new, atol=tolerance, rtol=tolerance)` with
`output` = the reference and `output_new` = the candidate (`src/kernelbench/eval.py:804`). `torch.allclose(a,b)`
tests `|a-b| <= atol + rtol*|b|`, so the operative bound is **candidate-scaled**: `|C-R| <= g + g|C|`. The
reference-scaled form `|C-R| <= g + g|R|` that s151/s155 used is a different predicate, and the two can
disagree: with g=1e-4, C=0, R_A=9.9999e-5, R_B=1.00001e-4, the reference-scaled check passes against both
references while the candidate-scaled check passes against R_A and fails against R_B. s157's K5 self-test
reproduces exactly that construction before any row is scored (reference-scaled A 0.999890 / B 0.999910;
candidate-scaled A 0.999990 / B 1.000010), so the implementation cannot silently run the wrong orientation.

## 3. Finite observation (s157, one draw, 16 rows, all gemm)

Under the benchmark orientation, across 3 candidate arms and the analytic probes, at both gates
(1e-4 and 1e-2): **0 element-level verdict flips** and **0 arm/probe whose whole-tensor
verdict differs between R_A and R_B**. The reference pair is separated by up to 0.8138 gate-units under
the candidate-scaled statistic (0.8138 under the reference-scaled statistic), so a candidate whose margin
to R_B sits inside that band can flip; none of the tested arms does. This is a finite observation on 16 of the
31 C1 rows at one draw, not an invariance for untested candidates. Controls: repeat bit-identical 16/16, A/B
non-identical 16/16, card tie-out 3.15e-10 relative, anchor self-check 6.05e-15 where recorded.

## 4. Contract limitation

switching a task to an accuracy anchor changes the evaluation contract; it is a declared remedy for an out-of-budget or undeclared-flag reference and is not a validated way to reproduce benchmark agreement. Anchor accuracy and the benchmark contract stay separate objects: the anchor tells you what the
reference's own error is, the contract tells you which reference the verdict is defined against. A task moved
to the anchor policy is evaluated under a different contract, so its pass/fail cannot be compared with a
benchmark-contract verdict without saying so.

## 5. What is not claimed

One draw per row; gemm only in the s157 leg; the 15 bit-identical C1 rows are invariant by construction
(rho_AB = 0); the chunked fp64 anchor is an approximation; no timing claim; `compile_B` sharing the reference's
procedure remains a declaration. The orientation comparison concerns this predicate's two arguments and no
other tolerance convention.
