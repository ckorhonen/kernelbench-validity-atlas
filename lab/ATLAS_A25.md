# ATLAS_A25 — s136: per-(task, procedure) budget share measured on 8 benchmark gemm rows; the synthetic share band does not transfer, and the reason is structural

Prereg lab/s136_prereg.md and runner lab/s136_benchmark_share.py committed at 766e3c8 before the run.
Artifacts: results/s136_benchmark_share.jsonl (sha256 9e76e23b…, 64 draws, 64 ok), s136_summary.json,
s136_analysis.json, s136_column_patch.json. Frozen branch: ONE_SIDED_ATTRIBUTION (8/8 rows, threshold >=5).

## What was measured

8 of the 27 gemm rows (frozen every-third rule over the s135 column: L1/6, L1/15, L2/28, L2/33, L2/53,
L2/63, L2/75, L2/88), 8 s110 draws each, three declared procedures (P_B shipped tf32, P_A strict fp32,
P_M medium), one fp64 anchor per draw. Instrument green: K1 repeat bit-identical 8/8 tasks; 48 anchors
carry a row self-check at rel 0.0; 16 anchors are whole-model (L1/15 probe-failed, L2/75 chunk-mismatch),
declared, with no row self-check available.

## Result: the shipped procedure exceeds on every draw, and the attribution is one-sided

P_B exceeds the 1e-4 gate on 8/8 draws on every one of the 8 tasks: rho median 1.54 (L2/53) to 15.06
(L2/88), full range 1.38-21.10. P_A is admissible on 8/8 draws everywhere, rho max 0.148. P_M is
bit-identical to P_B on all 8 tasks, so the three declared procedures are two effective realizations —
the mantissa is not separated by `medium` on this arch (s134's declaration repeats).

The attribution share (fraction of elements where P_A and P_B disagree beyond the gate that are
attributable to P_B being out of budget against the anchor) is 0.9888-1.0000 on all 8 rows, and the
mirror share with P_A as reference is 0.0 on all 8. So on benchmark gemm tasks under the shipped
procedure, a clean-precision realization is denied admission entirely by the reference's own budget:
there is no element where the disagreement is the candidate's fault.

## Why this kills the band transfer, and what it means

The s94/s95 band [0.25,0.75] was measured with a *partial-carrier* candidate (a chunked fp32 tree whose
error is comparable to the reference's). On benchmark tasks the candidate stand-in is the strict arm, whose
error is ~0, so the split is near-tautological: if |P_A - P_B| > thr and P_A ≈ anchor, then P_B must be
over budget at that element. The prereg declared that risk; the measurement confirms it rather than
discovering it. The transferable statement is therefore not a share constant but the per-task budget
consumption, which is what the certificate needs: frac_over at 1e-4 under P_B spans 1.19e-4 (L2/53) to
1.0 (L1/6), four decades, so no population band on frac survives either. Every arm is admissible at the
benchmark's own 1e-2 gate (rho max 0.211), so the strict-gate cost exists only for the strict claim.

## What the column gains

8 of the 27 rows move from `unmeasured_rate` to measured: rate 1.0 under P_B and 0.0 under P_A on all
eight, with per-task rho, frac and the measured attribution (s136_column_patch.json, s135 column schema).
The other 19 rows keep `unmeasured_rate`; the borrowed band is retired for these 8 and remains a declared
population statistic for the synthetic family only.

## Instrument repair (declared)

kb_draw._anchor_impl raised on reduction-style outputs whose dim0 collapses (L2/75: block 0:16 has dim0
1 != 16). Added a declared whole-model fp64 fallback (`whole_chunk_mismatch`) that fires only where the
old code raised, so no previously shipped artifact changes. `anchor_rho_stream` keeps the old raising
behaviour — debt.

## Limits

One arch; gemm only; composite level-2 tasks mix the matmul flag effect with elementwise arithmetic; the
candidate stand-in is a procedure arm, not a submitted kernel; 8 draws resolve a rate, not a tail; the
share statistic is degenerate under a clean candidate, so it is reported as a direction, not a magnitude.

# s137 — the declared setting grid collapses to two realizations (2026-11-30)

Prereg = docstring of `lab/s137_flag_probe.py`, committed before the run; `lab/s137b_repeat.py` is the repeat
control, also frozen pre-run; `lab/s137_analysis.py` recomputes the partition from the stored digests rather than
reading s137's own clustering.

Design: 3 gemm tasks (L1/14, L2/39, L2/62) x 2 draws under the s110 protocol x 12 nominal settings
(`cudnn.allow_tf32` x `cuda.matmul.allow_tf32` x `float32_matmul_precision` in {highest, high, medium}) = 72 cells,
each with a read-back effective state, an output digest, rho/frac against a chunked fp64 anchor at both gates, and a
one-iteration profiler capture (top-3 kernels by self time).

Frozen branch: BRANCH_FLAG_SPACE_COLLAPSED (2 clusters on all six task-draws; kill would have been >=6 on >=2 tasks).

Measured:
- Every task-draw has exactly 2 bit-identity clusters, and the partition is identical across all six task-draws:
  the four `highest` settings form one cluster (regardless of either boolean) and the eight high/medium settings
  form the other (regardless of either boolean). Both declared booleans are inert at every precision here; the
  cudnn flag does nothing on gemm and the matmul boolean is masked by the precision setting. `high` and `medium`
  are bit-identical.
- 12 nominal settings -> 6 distinct effective read-back states -> 2 realizations. The collapse is therefore in the
  arithmetic, not only in the labels.
- The two realizations are FP32_SIMT (`cutlass_80_simt_sgemm_128x128_8x4_nn_align1` on L1/14,
  `magma_sgemmEx` on L2/39) with rho 0.0393-0.0560, and TF32 tensorop
  (`cutlass_80_tensorop_s1688gemm_128x128_32x3_nn_align4`) with rho 2.97-41.55; separations
  75.6x / 79.2x / 202.3x / 206.0x / 143.8x / 159.9x.
- Controls: repeat bit-identical 6/6; anchors chunked with self-check 0.0-2e-16 on L2/39 and L2/62; L1/14's anchor
  took the declared whole-model path through the known `kb_draw._slice_rows` square-operand defect.

Consequence for the certificate: a declared flag block is a recipe that maps many-to-one onto realizations, so the
key cannot be the declared block. The key is (task, measured realization id), with the declaration carried as
provenance. This sharpens the declaration-gap finding at paper level: the harness declares nothing, and even a
declaration that named all three settings would not identify the arithmetic it produced.

Limits: gemm only, one arch (GB10 sm_120), two draws; bit identity is sufficient-not-necessary as a realization
detector (s77), and the detector is blind to non-deterministic kernels (s109b's dgrad rows), which are absent here.
