# ATLAS_A23 — s133: the declared procedure carries the verdict, not the draw

Prereg lab/s133_prereg.md, amendment 1 declared before v1 (v0 kept). Artifacts:
results/s133_procedure_decomp_v0.jsonl, results/s133_procedure_decomp_v1.jsonl (sha256 043abb1d…),
results/s133_summary.json. Runner lab/s133_procedure_decomp.py, analysis lab/s133_analysis.py. GPU leg on spark
GB10, 8 draws x 3 arms, ~1 min.

## Design
One tuple (L1/14, upper-triangular matmul, N=4096, 1.68e7 outputs) where s130 had measured a procedure effect.
Arms are the arithmetic realization as a user would declare it: P_B `set_float32_matmul_precision("high")` (tf32
matmul, the benchmark's shipped procedure), P_A `"highest"` (fp32), P_M `"medium"` (bf16). One whole-model fp64
anchor per draw; the anchor does not depend on the arm, so anchors = 8 and cells = 24.

## Result
eta^2_procedure = 0.9993, bootstrap CI [0.9989, 0.9999] over 2000 draw resamples => frozen branch
PROCEDURE_IS_A_COORDINATE, kill clause (< 0.10) not fired.

| arm | rho_ew median (1e-4) | range over 8 draws | frac at 1e-4 | exceeding draws | frac at 1e-2 |
|---|---|---|---|---|---|
| P_B (tf32) | 3.163 | 2.949-3.567 (1.21x) | 1.437e-3 | 8/8 | 0.0 |
| P_A (fp32) | 0.0410 | 0.0393-0.0454 (1.16x) | 0.0 | 0/8 | 0.0 |
| P_M (bf16) | 3.163 | identical to P_B | 1.437e-3 | 8/8 | 0.0 |

Between-procedure ratio 77x; within-procedure draw spread 1.21x. The verdict is procedure-conditional on 8/8
draws: the tf32 arm fails the strict gate on every draw, the fp32 arm on none, and at the benchmark's own 1e-2
gate both are admissible.

## What this establishes and what it does not
Establishes: on this tuple the declared procedure, not the input draw, owns the reference's verdict, so a
procedure-keyed reference column (task x declared procedure) is the right cache and per-candidate fp64 anchoring
is unnecessary for this family. It replicates s130's ref_A/ref_B 1.952 admissibility split by a different route
(variance decomposition rather than paired timing).

Does not establish: a population statement (one tuple); that draw is irrelevant elsewhere (s122 measured an 846x
frac swing on one conv row at fixed engine, and s109b's boundary row exceeds on 15/16 draws - the draw term is
small here, not everywhere); that bf16 is inert (P_M reproduced P_B to 4 decimals on 8/8 draws, which is recorded
as an observation: 'medium' appears to route to the same tf32 path on this shape, and the mantissa is not
separated).

## Instrument notes
- v0 defect (kept): `set_float32_matmul_precision("highest")` sets the matmul-tf32 gate OFF regardless of
  `torch.backends.cuda.matmul.allow_tf32`, so v0's P_B and P_A realized the same fp32 path (bit-identical 8/8).
  Amendment 1 defined arms by the precision setting alone. This is the ninth prereg/declaration slip of the
  same class in this program: a declared procedure did not match what the code did.
- The anchor took the whole-model fp64 path (`whole_probe_failed`: mat1/mat2 shapes 2x4096 and 2x4096) because
  L1/14's weight is square with dim0 equal to the batch - the s130 square-operand ambiguity, now surfacing through
  the fallback. The whole-model fp64 anchor is exact by construction; no self-check row exists on this tuple.

## Next
M2: three tuples (add L2/39 and L2/62 from s130) and a procedure-keyed column for the 27 gemm strict-gate rows,
emitting reference cards v2 with a declared-procedure block. M3 (one-in-three slot): the declared-tree CPU rounding
model scored on frac with the effective mantissa derived. Route C floor unchanged.
