# ATLAS_A44 — construction grammar: the pair-coordinate join (s174 / s174b, 2026-12-06)

Status: **the grammar's decisive prediction is confirmed on two exceeding tuples and holds as a null on two
reference-clean controls.** Scope: one draw, one seed, one GPU (GB10 sm_120, rev 423217d), 1e-4 (axis gate) and
1e-2 (the benchmark's shipped fp32 gate). Not a rate, not a law.

## Design (prereg frozen pre-run, commit 0a1e641; mechanical path fix 1 commit later, declared pre-run)

Four arms on the same model instance and the same inputs: A0 the shipped default reference, A1 `torch.compile`,
A2 fp64-accumulated-then-rounded (alpha ~ 0 by construction), A3 a declared chunked interior (conv split into four
input-channel groups summed in fp32; matmul K split four ways; cudnn-disabled fallback where the construction does
not apply, recorded per row). Quantities: alpha = ||C-X||₂/||A0-X||₂ against an fp64 anchor X, the evaluator-exact
over-budget fraction at both gates, tail overlap (fraction of the arm's over-budget set that is also the
reference's), and rho_max. Registered prediction: A2 inherits A0's verdict — fails where the reference fails.
Kill: A2 passing T1 with frac_over 0 at both gates ⇒ accuracy suffices and the grammar collapses to a tolerance
statement. Controls K1/K2 (same-process repeat, anchor self-equality) passed on all four tasks.

## Results

**T1 — 55_conv_standard_2D__asymmetric_input__square_kernel, N = 533,729,280.** The reference dispatches
`sm80_xmma_fprop_implicit_gemm_tf32f32_..._alignc4` (cudnn) and is **19.78% over budget against the fp64 anchor**
(105,565,185 elements), rho_max 5.004. A2 (alpha 8.62e-5) fails at 1e-4 on 19.78% of elements with tail overlap
**0.99996** — it is charged for exactly the reference's error. A1 (compile, alpha 1.00007) and A3 (chunked, alpha
1.00024) both pass; A3 keeps the same engine class (xmma tf32 kernel plus elementwise adds). At 1e-2 all four pass
(rho 0.050).

**T2 — 17_Matmul_with_transposed_B, N = 8,388,608.** Reference `magma_sgemmEx` FP32_SIMT, rho_max 0.064, clean:
every arm passes at 1e-4 (A2 alpha 0.023). A3 fell back to cudnn-disabled and is numerically identical to A0 here,
so T2's A3 is not an independent arithmetic arm (declared).

**T3 — 57_conv_transposed_2D__square_input__square_kernel, N = 538,970,112 (declared post-hoc extension).**
Reference rho_max 4.687, 17.93% over budget against the anchor (96,643,449 elements). A2 (alpha 8.60e-5) fails
17.93% with overlap 0.99996; **A3's cudnn-disabled fallback is itself near-exact (alpha 5.69e-4) and fails the same
17.93% with overlap 0.99962** — two independently realized near-exact arms inherit the same verdict. This was not
designed: the fallback was meant to be an engine contrast and turned out to be an accuracy contrast (recorded as
observed, not as a registered arm).

**T4 — 10_3D_tensor_matrix_multiplication, N = 12,582,912 (clean control).** Reference `cutlass_80_simt_sgemm`,
rho_max 0.032, clean: every arm passes at 1e-4 (A2 alpha 0.045).

Frozen verdicts: s174 A2_INHERITS = true, KILL_ACCURACY_SUFFICES = false.

## What this establishes

At the strict gate, admission is a pair property: an arm with alpha ~ 0 fails wherever the reference's own error
exceeds the budget, and its failure set is the reference's failure set to four decimal places. The candidate-only
reading is not wrong at the shipped 1e-2 gate — nothing fails there on any of the four tasks — but at 1e-4 it is
measurably wrong, and the mechanism is the gate's elementwise form on |e_c − e_r|, not any property of the
candidate. The engine class pins the alignment: where A0 and A3 share a class, A3 passes with alpha ~ 1; where A3's
realization leaves the class and lands near-exact, it inherits.

Non-claims: two conv-family exceedances and two clean controls, single draw; alpha and tail overlap are measured
per task, not predicted; nothing here locates a boundary — the coordinates compose with s100/s103's depth term and
s91/s92's extremum and population boundaries, which were measured on different tuples.

## Debts this opens

1. A second draw at T1/T3 so the inheritance is stated over draws rather than one (cheap; the s169 protocol exists).
2. The chunked arm's accidental accuracy on T3 deserves its own probe: is the cudnn-disabled convT engine
   systematically more accurate than TF32 convT (s78's bit-identical 7/7 finding is adjacent)?
3. The gate-indexed refereeability count (1e-4/1e-3/1e-2/1e-1) remains unrun; s174 gives it a concrete anchor.
