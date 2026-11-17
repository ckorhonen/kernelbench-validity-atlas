# s120 prereg — tail falsifier on the 23 boundary rows (FROZEN before run)

Frozen at 2026-11-17T10:20Z. Committed before the runner is executed; verdicts are read off the
frozen clauses below with no post-hoc adjustment.

## Object

frac_1e-4 for the 23 map rows whose procedure-B elementwise extremum ratio rho_ew lies in [0.5, 2]
(extracted from results/s107_rekey_map.jsonl + results/s107b_rekey_rest.jsonl; exact count 23,
19 labelled TF32_TENSOROP and 4 labelled OTHER). These are the boundary rows: rho near the gate
means the row sits at the pass/fail edge, and s109b established their frac is a rate, not a point.

Target quantity is the recorded s107 procedure-B frac (rtol = atol = 1e-4), measured on the GPU
reference's own realization. The prediction is produced independently, from a CPU run at seed 0,
so the test is a genuine transfer rather than a reconstruction of the same tensors.

## Prediction (no fitted parameter, no shape regression)

TF32 input-rounding emulation on CPU. TF32 keeps 10 explicit mantissa bits; round every input and
weight tensor to TF32 with round-to-nearest-even on the 13 discarded bits, then evaluate the task's
own Model in fp32 accumulate twice: once on the rounded tensors (X_tf) and once on the original
tensors (X_ref). d = |X_tf - X_ref|. Predicted fraction:

    frac_pred = mean_i [ |d_i| > 1e-4 + 1e-4 * |X_ref_i| ]

This is the composition of two distributions with zero free parameters: the error distribution comes
from TF32 input rounding (the dominant error term; fp32 accumulate contributes ~1e-7*sqrt(K), two
orders below the gate and declared as neglected), and the output-magnitude distribution is measured
per row from the task's own fp64/fp32 output at seed 0. No coefficient is fitted to frac.

Declared modelling assumptions, recorded up front:
  A1 input rounding dominates accumulate rounding for every row (checked by reporting max|d| scale
     against the gate scale);
  A2 the CPU fp32 accumulation order differs from the GPU kernel's, so |d| carries an accumulation-
     order term that is not modelled;
  A3 the prediction targets a different draw (seed 0 CPU) than the measured frac (GPU reference
     realization), so a pass means the composition transfers across draws, not that the predicate
     was reconstructed.

## Domain

In-domain: the 19 rows labelled TF32_TENSOROP, because input rounding to TF32 is the mechanism that
produces their error. The 4 OTHER rows (winograd / SIMT engines, where the multiply is not TF32
tensor-core) are out of domain: reported in the table, excluded from the kill count, and their
outcome is stated separately as an observation.

## Frozen kill clauses

Scored on the 19 in-domain rows.
  K1 RANK: Spearman rank agreement between frac_pred and measured frac, with tied measured zeros
     given average ranks, is below 0.5 => TAIL_FAILS_RANK.
  K2 RATIO: for rows with measured frac > 0, the ratio frac_pred / frac_measured falls outside
     [0.5, 2] on more than a third of those rows (i.e. 4 or more of the 11 such rows)
     => TAIL_FAILS_RATIO. Rows with measured frac = 0 are scored separately: they pass if
     frac_pred <= 1e-4 (predicted fraction below the visible scale for tensors of 1e6-1e9 elements),
     and are excluded from the ratio count because the ratio is undefined.
  K3 (no extra clause is added post hoc; a failure of either K1 or K2 fires the kill.)

## Verdicts

TAIL_COMPOSES  both K1 and K2 pass => frac_1e-4 ships as a computed column with the domain
               "TF32-input-rounding rows"; the tail law returns as a distributional model.
TAIL_FAILS     either fires => the certificate keeps per-row measured rates and carries no tail
               claim at all; the shape-level tail search is closed.

## Cost

CPU only, on spark (no GPU context, CUDA_VISIBLE_DEVICES=""). 23 tasks, two forward passes each.
Recorded per row: problem_id, level, op_class, label_B, measured frac, frac_pred, maxabs_d,
ref_max_abs, |X| quantiles, n_elems, wall time, status.
