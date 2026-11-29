# ATLAS A22 — M3: the cost of the accurate arm on gemm rows, and the gate at which that cost disappears

Prereg `lab/s130_prereg.md`, frozen pre-run at commit `a196242`. Runner `lab/s130_m3_timing.py`, analysis
`lab/s130_analysis.py`, artifacts `results/s130_m3_timing.jsonl` (sha256 441f5e72…), `results/s130_analysis.json`,
`results/s130_cost_column.json`, `results/s130b_bandwidth.json`. Four gemm rows from the 27 whose strict-gate
frac is 0 under the accurate procedure and > 0 under the shipped one (s129 cards).

## Q1 — cost of accuracy: three rows pay 1.95x-5.12x, the fourth pays nothing

Median over 9 interleaved blocks per arm, L2-flushed (128 MB against a 25.2 MB L2), arms permuted per block,
clocks unlocked (nvidia-smi -lgc refused, rc=4, permission denied; observed 2398-2405 MHz during runs against a
3003 MHz max):

| row | geometry | AI (flop/byte) | ref_B med | ref_A med | ref_A/ref_B | IQR ratio |
|---|---|---|---|---|---|---|
| L1/7 | 32768x32768x64 | 32.0 | 24.75 ms | 23.88 ms | 0.965 | 0.934-1.000 |
| L1/14 | 4096³ triu | 2048 | 3.93 ms | 7.67 ms | 1.952 | 1.761-2.159 |
| L2/39 | 16384x4096x4096 + BN | 2048 | 19.00 ms | 97.24 ms | 5.118 | 5.073-5.337 |
| L2/62 | 1024x8192x8192 + GN | 4096 | 6.29 ms | 23.72 ms | 3.771 | 3.757-3.783 |

The prereg predicted > 1.0 on all four in the 1.15-3.0 band; the band was exceeded on L2/39 (5.12) and the
prediction was wrong on L1/7, where the arms are indistinguishable (ratio 0.965, IQR range straddles 1.0). The
declared falsifier (ratio < 1.0 on >= 2 rows => ACCURACY_FREE) did not fire. Branch: **ACCURACY_COSTS_3_OF_4**.

L1/7 is the row the derived-coordinate reading explains rather than an exception to it. It writes a 4.30 GB
output, achieves 173.5 GB/s doing so, and this tick's copy/zero probe measures the box at 219.3 GB/s
read+write and 197.7 GB/s write-only — so the row runs at 88% of the measured write ceiling. Its arithmetic
intensity is 32 flop/byte against a measured ridge point of ~157 flop/byte (31 TFLOP/s fp32-class over 197.7 GB/s),
i.e. it sits well inside the memory-bound region, where the tensor-core rate that tf32 buys cannot show up. On the
three compute-bound rows (AI 2048-4096) the accurate arm costs 1.95x-5.12x.

## Q2 — admissibility and tie-out: 4/4 and exact

ref_A is admissible at 1e-4 on 4/4 (rho 0.0071, 0.0393, 0.0560, 0.2584); ref_B is inadmissible on 4/4
(rho 2.56, 2.97, 11.32, 37.15, frac 0.0145, 0.00144, 0.109, 0.322). Tie-out to the s129 cards is exact on
4/4 rows and both gates (relative 0.0, one at 1e-12). K0: the cudnn flag is bit-inert on all four gemm rows
(maxabs 0.0), confirming the s129 finding that the declaration gap is matmul-only; K1: ref_B repeat bit-identical 4/4.

## Q3 — the compiler does not fix the reference, and its accurate arm is sometimes cheaper

compile_B reproduces ref_B's anchor deviation exactly on 4/4 (identical rho at both gates), so torch.compile on
these gemm rows inherits the reference's TF32 numerics rather than escaping them. compile_off is admissible at
1e-4 on 4/4 and slower than compile_B on 3/4 (1.97x, 2.42x, 4.51x; L1/7 indistinguishable at 0.97x). The
compile cost is not uniformly the eager cost: on L2/39 the compiled accurate arm runs at 13.73 TFLOP/s against
eager's 5.65 (the 5.12x eager penalty becomes 2.42x compiled), while on L2/62 compile buys almost nothing
(6.16 vs 5.79 TFLOP/s). One declared instrument defect: `kb_draw._slice_rows` cannot tell a square 2-D operand
whose dim0 equals the batch, so L1/14's streamed anchor fell back to the whole-model path (correct, tie-out
exact, but memory-heavy); the same defect class as s127, now observed through the fallback rather than the abort.

## Q4 — variance and drift inside the bands

Max within-arm CV 0.0767 (< 0.15), max first-4/last-5 median drift 0.0445 (< 0.15). Clocks unlocked but
stable across the four rows (2398-2405 MHz observed); no correction applied.

## Q5 — the gate at which the cost disappears

At the benchmark's own 1e-2 gate every arm is admissible on all four rows: ref_B rho 0.0256-0.371, ref_A
7e-5-0.0026, compile_B identical to ref_B, compile_off identical to ref_A up to L2/62's third digit. So the
cost column exists only for the strict-gate claim: at 1e-4 the accurate arm is the one that passes and pays
1.95x-5.12x; at 1e-2 both arms pass and the accuracy is free in wall time terms because the tolerance already
absorbs the TF32 error. The four cards gain `cost_of_accuracy` and `compile_cost` in
`results/s130_cost_column.json`; the other 187 cards keep their declared no-cost-column status.

## P2 row

{op_class: gemm; rule: accurate-procedure admissibility (matmul tf32 off) on the 27-row strict-gate stratum;
domain_predicate: GB10 sm_120, torch 2.14.1+cu130, draw protocol s110 seed 0, unlocked clocks, four measured rows;
derived_coords: arithmetic intensity 32-4096 flop/byte, achieved write GB/s vs measured 197.7 ceiling, achieved
TFLOP/s per arm; boundary_ref: ATLAS_A21/s129 cards, s126/s127 consequence matrix; variance: max CV 0.0767, max
drift 0.0445, n_reps 9 interleaved per arm; date: 2026-11-29}.

## Validity domain and what this does not say

Four rows, one draw, one arch, one torch build. The cost ratios are existence claims at these shapes, not rates
over the gemm stratum. Nothing here says the accurate arm is affordable in production — it says the price is
shape-conditional and, at 1e-2, zero. The ridge-point arithmetic borrows the 31 TFLOP/s fp32 figure as a label
(GB10 spec), while the 197.7 GB/s ceiling is measured this tick; the memory-bound classification of L1/7 rests on
the measured ceiling alone and would survive a 30% error in the fp32 label.
