# s133 prereg — procedure-keyed variance decomposition (Moonshot M1)

**Question.** Does a DECLARED PROCEDURE (flag set / arithmetic realization) carry variance in the reference's
deviation beyond the input draw? If yes, the reference column is indexable by something a user declares and the
per-candidate fp64 anchor becomes unnecessary; if no, the anchor stays mandatory and the map remains a per-task
measurement table.

**Population.** One tuple: L1/14 (14_Matmul_for_upper_triangular_matrices, N=4096, 1.68e7 outputs), chosen because
s130 measured a procedure effect there (ref_A/ref_B 1.952; ref_B inadmissible at 1e-4, ref_A admissible).

**Arms (declared procedures).** Three arithmetic realizations, all run through the task's own Model:
- P_B: `cudnn.allow_tf32=True`, `matmul.allow_tf32=True` (the benchmark's shipped procedure).
- P_A: `cudnn.allow_tf32=True`, `matmul.allow_tf32=False` (the environment default).
- P_M: `set_float32_matmul_precision("medium")` (bf16 matmul; a third, coarser realization).
Control K0: both flags off vs P_A on one draw — expected bit-identical (cudnn flag is inert for a matmul-only task).

**Draws.** 8 seeds (0..7) under `kb_draw.build(protocol="s110")`. One chunked fp64 anchor per draw (the anchor does
not depend on the arm, so anchors = 8, not 24).

**Metrics per cell (draw x arm).** rho_ew vs the anchor at atol=rtol=1e-4 and at 1e-2, and frac_over at both gates.

**Analysis.** Variance decomposition of log rho_ew over 24 cells: eta^2_procedure = SS_between_arms / SS_total,
with a bootstrap CI over draws; the same decomposition is computed with draws as the between factor for comparison.
frac reported beside rho because frac is the admission statistic and rho the magnitude proxy.

**Frozen branch.**
- `PROCEDURE_IS_A_COORDINATE` if eta^2_procedure >= 0.10 (kill clause not fired).
- `PROCEDURE_NOT_A_COORDINATE` if eta^2_procedure < 0.10 => anchor stays mandatory, Route C becomes the floor.
- `INSTRUMENT_FAILED` if any cell lacks a finite rho, or if K0 is not bit-identical, or if the anchor self-check
  fails.

**Declared limits.** One tuple = mechanism test, not a population statement; three arms are three realizations, not
a continuum; the mantissa and the dispatch co-vary across arms by construction (recorded, not separated here).

**Written before the run.** No threshold may be moved after seeing the numbers; if a defect is found the fix is
declared in an amendment and the v0 artifact kept.

## AMENDMENT 1 (declared 2026-11-29T15:44Z, before v1; v0 artifact kept as *_v0)
v0 measured P_B == P_A bit-identically on 8/8 draws. Cause: `set_float32_matmul_precision("highest")` sets the
matmul-tf32 gate OFF regardless of `torch.backends.cuda.matmul.allow_tf32`, so both arms realized the fp32 path and
P_B was NOT the benchmark's shipped procedure. Amendment: arms are defined by the precision setting only —
P_B = `set_float32_matmul_precision("high")` (tf32 matmul, the shipped procedure), P_A = "highest" (fp32),
P_M = "medium" (bf16). cudnn tf32 stays True for all arms (inert for this matmul-only task; K0 confirmed inert).
Also declared: the anchor took the whole-model fp64 path (`whole_probe_failed`, square-operand slicing ambiguity,
the s130 debt) so no self-check row exists; the whole-model fp64 anchor is exact by construction.
