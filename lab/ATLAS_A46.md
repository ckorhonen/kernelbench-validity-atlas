# ATLAS_A46 — gate-indexed refereeability count: the 1e-4 population is dispatch-conditional and collapses by 1e-3

Date: 2026-12-06 16:1x-16:4xZ. Producers: lab/s180_gate_indexed_count.py (prereg c6b2b09, amendment A1
chunked metrics after 8 rows), lab/s180b_gate_cpu.py (prereg). Artifacts: results/s180_gate_count.jsonl (53
rows), s180_gate_count_summary.json, s180b_gate_cpu.json, s180_run.log. One GPU leg on spark (209.5 s), CPU
analysis on the host. No submission this tick.

## What was owed and what was measured

Four ticks owed: the refereeability count as a function of the gate at 1e-4/1e-3/1e-2/1e-1, anchored by
s174/s179. Population by rule: the 55 rows of s105c with frac_strict > 0 at 1e-4 (49 labelled TF32_TENSOROP,
6 OTHER). The complement is clean at every looser gate by monotonicity (rho(g) is non-increasing in g), so
the count is fully determined by the 55. 53 of 55 were measured (two duplicate problem_id rows — 54 and 61
appear at two levels — were skipped by the resume key; declared defect D1, not repaired).

Counts on this run's draw, gates {1e-4, 1e-3, 1e-2, 1e-1}: **27 / 0 / 0 / 0 of 53**. Recorded draw (s105c):
55/200 at 1e-4, 0/200 at 1e-2. The unrefereeable population at 1e-4 is therefore roughly half the recorded
one on a fresh process, and it disappears entirely at 1e-3 — a single decade of gate erases it.

## Why 26 rows flipped: dispatch, not luck

The 26 rows that are now clean have rho_max at 1e-4 of 0.0-0.064 (fp32-accurate: median 0.000, max 0.064),
while the 27 that still exceed have rho_max 1.29-6.39 (TF32-scale: median 4.5). This is not a boundary
jitter — it is a different arithmetic realization. Engine labels recorded today disagree with s105b on 35 of
53 rows. The mechanism visible in the kernel lists: the exceeding rows dispatch `sm80_xmma_*_tf32f32_*`
(xmma tensor-core) or a cudnn implicit-gemm kernel carrying TF32-scale error, and the clean rows dispatch
cutlass SIMT sgemm, vectorized elementwise, reduce kernels, i.e. fp32 arithmetic.

Reading: at 1e-4 the reference's own verdict depends on which engine cudnn/cuBLAS dispatches in this
process, and that dispatch is not stable across processes at fixed shape and fixed seed (alignment-dependent
engine selection is the plausible mechanism, not tested here). This is the accepted paper's thesis — the
reference is an independent variable — extended to the refereeability claim itself: "55/200 unrefereeable at
1e-4" is a property of a dispatch realization, not of the benchmark.

## The conjecture: strong form refuted, mechanism survives

The meta-reflection conjecture was that refereeability is engine-class-keyed (TF32 references exceed, SIMT
references do not). On committed rows (s180b): TF32_TENSOROP 49/110 = 44.6% [35.6, 53.9], OTHER 6/61 = 9.8%
[4.6, 19.8], FP32_SIMT 0/26 [0, 12.9], FP64 0/2, CUTLASS 0/1.

- K1 (SIMT falsifier: median frac > 0.02) did NOT fire: FP32_SIMT median frac 0.0, 0/26 exceed.
- K2 (label-not-key: class separation <= within-class family spread) FIRED: separation 0.347, within-class
  family spread 0.885 (TF32: conv 0.88, gemm 0.02, convT 0.77, elementwise 0.0) and 0.667 for OTHER. So the
  class label does not beat the op_class cells — the key coordinate is (arithmetic class x reduction
  structure), not class alone. Strong form refuted.
- Label integrity (C3): 9 of the 55 exceeding rows carry a matched_kernel with no tensor-core marker
  (`implicit_convolve_sgemm`, `convolveNd_dgrad_float_engine`) yet show TF32-scale error (rho 1.1-2.2), and 6
  are composite tasks whose top kernel is elementwise/layernorm so the compute engine is not in the recorded
  field at all. Verdict: the s105b label field is unreliable for composite tasks (fifth occurrence of the
  s173 D1 defect class); the *measured error scale* is the only trustworthy class signal.

## Non-claims

Not a rate over draws: one process, one seed, one allocator state. Not a cross-arch statement: GB10 sm_120,
torch 2.14.1+cu130, rev 423217d only. The 1e-3 collapse is a count of zero at a gate ten times looser than
1e-4 on this population; it does not say a different population (e.g. gemm with large K) has no boundary.
The monotonicity theorem covers the complement only because it was measured clean at 1e-4.

## Defects recorded, not repaired

D1 resume keyed by problem_id although the map carries duplicate ids across levels (54, 61, 74, 79) => 2 of
55 rows unmeasured. D2 35/53 engine labels disagree with s105b (dispatch drift across processes). D3 the
classifier's `sgemm -> FP32_SIMT` rule mislabels cudnn implicit-gemm kernels that carry TF32-scale error. D4
one row (77) failed the repeat bit-identity control (non-deterministic reference across two calls in the same
process, recorded).

## Next

(1) the same count with alignment controlled: pin input/output allocations to fixed alignments (or run the
reference twice with a deliberate offset) so the dispatch is fixed, and report the count as a function of
alignment — that is the discriminating test for the mechanism above; (2) reseed-protocol replication on
T1/T3 remains owed; (3) the scaling/spatial follow-up as ONE paper; (4) standing debts unchanged.
