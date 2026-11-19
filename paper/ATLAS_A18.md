# ATLAS A18 — the s126 instrument debt is closed; the inversion replicates on gemm; the reference's gemm deviation is 99.7-99.8% TF32-matmul-carried

Date 2026-11-19 (tick s127). Prereg lab/s127_prereg.md frozen pre-run (commit cabcb1b, together with the
kb_draw repair and the runner). Artifacts: results/s127_consequence_gemm.jsonl (4/4 rows ok, sha256
472f6950adf8ff9be28bd4c04c9f2beef8e292f1f325e015634e4730ae652a0b), results/s127_summary.json.
Scripts: lab/s127_consequence_gemm.py, lab/s127_analysis.py, lab/kb_draw.py (repair).

## Instrument repair (the reason this leg exists)

s126 lost L1/9 and L1/7 instrument-side: `fp64_anchor` sliced every input on dim 0, so a matmul's second
operand (K, N) became (chunk, N) and the call aborted with "mat1 and mat2 shapes cannot be multiplied
(16x32 and 16x32768)". The repair is a slicing convention, not a new measurement: slice a tensor only when
its dim0 equals the batch count being chunked, verify the produced block shape against the fp32 model on the
same slice, self-check two interior rows against a direct fp64 call, and fall back to a whole-model fp64 call
if the chunked path raises or mismatches. `fp64_anchor` keeps its tensor-only signature (info in
`kb_draw.LAST_ANCHOR_INFO`), so no recorded leg changes behaviour.

Verification on the two repaired rows (32768x32768 outputs, 1.07e9 elements each — the largest populations in
this record): path=chunked, block shape equals the fp32 probe shape, self-check rel 0.0 at row 16384, chunk-16
and chunk-64 anchors agree to rel 0.0. Tie-out controls reproduce s126's recorded numbers exactly: L1/66 rho
4.839172166866513 / frac 0.1563413982675219, L2/34 rho 18.33358600804077 / frac 0.32449403032660484, rel 0.0 on
both quantities. HIGH stratum is now 4/4 decidable (Q1 HIGH_CLOSURE, Q2 INSTRUMENT_TRUSTED).

## Consequence matrix, gemm rows

At 1e-4, against the fp64 anchor as ground truth and the default reference as the grader's comparator:
compile_B (shared TF32 path) is a FALSE ACCEPT on both rows — it passes the benchmark's check against the
reference while sitting outside the gate from exact arithmetic; compile_off (both flags off, accurate) is a
FALSE REJECT on both rows — it is inside the gate from exact arithmetic and fails against the reference.
At the benchmark's own 1e-2 both arms pass both comparisons on all four rows (Q3 CONSEQUENCE_REPLICATES_GEMM).

So the s126 inversion is not a conv/convT phenomenon: it now stands on 7/7 decidable non-low rows (5 from s126
plus these 2 gemm rows), with 0 counterexamples. Reference deviation at 1e-4 on L1/9 is rho 3.1428 / frac
0.06622 (71,106,047 elements of 1.07e9), on L1/7 rho 2.5555 / frac 0.01447 (15,539,411 elements); at 1e-2
exactly 0.0 failing elements on both, and rho 0.0314/0.0256. These are the largest failing-element populations
measured anywhere in this program, and they vanish at the shipped gate — the tolerance-dependence correction
recorded on 11-18 now has its strongest instance.

## Procedure sensitivity: the flag carries the deviation (and a prereg slip)

refA (cudnn tf32 on, matmul tf32 off) versus the fp64 anchor: rho 0.004714 / frac 0.0 on L1/9, rho 0.007132 /
frac 0.0 on L1/7. refB (both flags on) versus the same anchor: 3.1428 and 2.5555. Share of the reference's
deviation attributable to the matmul TF32 flag: 0.99850 (L1/9), 0.99721 (L1/7). rho(refA vs refB) at 1e-4 is
3.1440 and 2.5562, i.e. 3.1x and 2.6x the gate, with 6.62% and 1.45% of 1.07e9 elements crossing it.

**Recorded slip (sixth of the prereg-coding class, not repaired):** Q4's coded rule compared
rho(refA vs refB) / rho(refB vs anchor), which is 1.00039 / 1.00029, so it printed GEMM_PROCEDURE_ABSENT and
its 2x kill clause fired. That denominator tests "does the procedure swap differ as much as the deviation it
was measured against", not "is there a procedure effect". Intent-consistent reading: GEMM_PROCEDURE_SENSITIVITY
at 3.1x/2.6x the gate; my >=10x prediction is falsified, the 2x kill is not fired in substance. Rule going
forward: a prereg clause names its numerator and denominator explicitly, and the coded rule prints both.

## Timing (medians only, no claim)

GPU was at 96% utilisation by another tenant during the run, so these are cost indications, not measurements:
L1/9 ref 0.0531 s / compile_B 0.0530 / compile_off 0.0534; L1/7 0.0530 / 0.0532 / 0.0541; L1/66 0.0173 /
0.0176 / 0.0267; L2/34 0.1450 / 0.0674 / 0.2628. The accurate arm costs 1.5x on L1/66 and 3.9x on L2/34, and
nothing on the two pure-matmul rows.

## Non-claims

One draw per row (seed 0): a row is a draw, not a rate. The gemm coverage here is two pure-matmul rows, a
probe rather than a stratum. Timing medians are single-run with no interleaved A/B and no clock lock. The
0.9985 carrier share is a per-row decomposition, not a class property (s89's coverage caveat still applies).
