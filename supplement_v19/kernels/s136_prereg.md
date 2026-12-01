# s136 prereg — per-(task, procedure) reference budget share on benchmark gemm rows

Frozen before any run. Commit this file and the runner before executing on spark. Do not edit after the run.

## Question

The certificate's missing connection (reflection gqqJt, 2026-11-29 23:51Z): the s94/s95 share is a
population statistic on synthetic tuples (M=1024, K=1024..8192, chunked partial-carrier candidate), and the
s135 procedure column borrows that band [0.25,0.75] with `share_mean 0.5024` for 27 benchmark gemm rows it
never measured. Measure the share on benchmark tasks instead: for a declared procedure on a benchmark gemm
task, what fraction of the elements where a clean-precision realization and the shipped realization disagree
beyond the 1e-4 gate is attributable to the reference realization being out of budget against the fp64 anchor?

This is a reference-attribution statistic, not the s94 partial-carrier statistic. The candidate stand-in is
the strict-precision arm (P_A), i.e. a kernel that does not consume the flag budget; that arm carries ~0
error, so the direction of attribution is the measurement, not a foregone constant.

## Task selection (frozen rule, no cherry-picking)

The 27 gemm rows of results/s135_procedure_column.json sorted by (level, problem_id) ascending, take
indices 0,3,6,9,12,15,18,21 (every third row): L1-6, L1-15, L2-28, L2-33, L2-53, L2-63, L2-75, L2-88.
No overlap with the s133/s134 tuples (L1-14, L2-39, L2-62).

## Design

8 draws per task under the s110 protocol (kb_draw.build, protocol="s110", seeds 0..7 — the same seeds as
s134), three declared procedures per draw:
- P_B  shipped: cudnn.allow_tf32=True, float32_matmul_precision="high"
- P_A  strict: cudnn.allow_tf32=True, float32_matmul_precision="highest"
- P_M  medium: cudnn.allow_tf32=True, float32_matmul_precision="medium"

One chunked fp64 anchor per draw (kb_draw.fp64_anchor_ex, chunk=16). Per (task, procedure, draw) record
rho (max_elements |arm - anchor| / (1e-4 + 1e-4|anchor|)) and frac_over at 1e-4 and 1e-2, max_abs.
Attribution at 1e-4, computed in row chunks:
- n_fail = count(|P_A - P_B| > thr)
- share_B = count(|P_B - anchor| > thr AND |P_A - P_B| > thr) / n_fail   (reference = shipped P_B)
- share_A = count(|P_A - anchor| > thr AND |P_A - P_B| > thr) / n_fail   (reference = strict P_A; control)
- share_M = same construction with reference P_M vs candidate P_A (secondary)
Row-level share = mean over the 8 draws (per-draw values kept); a draw with n_fail = 0 contributes no share
(recorded as no_fail_set, excluded from the row mean, counted).

Rate (the s135 column's declared gap): per (task, procedure), the fraction of the 8 draws with rho > 1 at
1e-4 (draw-exceedance rate). This turns 8 of the 27 rows from `unmeasured_rate` to `measured_rate`.

## Kill clauses (coded, fire verbatim, no verdict if fired)

K1 instrument: a repeat of draw 0 for L1-6 under P_B must reproduce rho and the output bit-identically;
otherwise INSTRUMENT_FAILED and no branch verdict is issued.
K2 anchor: every draw's anchor self-check rel must be < 1e-6 and the anchor path recorded; a draw failing
this is dropped and declared, and a task with < 6 usable draws is excluded and declared.
K3 vacuous: if no row has a non-empty fail set at 1e-4, the attribution statistic is INSTRUMENT_FAILED
(there is nothing to attribute) and only the rho/frac columns are reported.

## Branches (predeclared, exclusive on share_B)

ONE_SIDED_ATTRIBUTION: share_B > 0.75 on >= 5 of the 8 rows => on benchmark gemm tasks the shipped
procedure's disagreement with a clean realization is the reference's own budget consumption; the borrowed
synthetic band does not transfer, and the column carries measured per-task values.
BAND_TRANSFERS: share_B inside [0.25,0.75] on >= 5 of the 8 rows => the s95 band is a transferable constant
for benchmark tasks; the column may keep the band and now also carries per-row measurements.
MIXED: otherwise => report per-task values, claim no population constant.

Prediction (predeclared, not a claim): ONE_SIDED_ATTRIBUTION, because the candidate stand-in is near-exact;
falsified by BAND_TRANSFERS. Control prediction: share_A <= 0.25 on the same rows (mirror direction).

## Declared limits

GB10 sm_120 only; one arch. The candidate stand-in is the strict arm, not a submitted kernel and not the s94
chunked partial carrier, so share_B is a reference-attribution share and is NOT numerically comparable to
s94's 0.5675 except as an order-of-magnitude contrast. 8 draws resolve a rate, not a tail. Level-2 tasks are
composite (gemm + elementwise), so the disagreement set mixes the matmul flag effect with elementwise
arithmetic; the s134 K0 control showed the cudnn flag is inert on conv, and no conv row is in this selection.
P_M was bit-identical to P_B on both s134 tuples; if that repeats here, the mantissa is not separated and the
three arms are two effective procedures (declared, not a defect to repair this tick).
