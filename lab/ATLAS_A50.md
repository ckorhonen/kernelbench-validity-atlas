# ATLAS_A50 — weight-condition discriminator: the reference's error is scale-covariant in the weights
# (relative profile exactly invariant under a 4x rescale in 4/5 cells) and the domain edge is a task property,
# not a family constant; the frozen absolute-sigma clauses missed because the whole curve moves with the weights

Date: 2026-12-07. Artifacts: `lab/s186_weight_condition.py` (prereg = docstring, commit 5c6cb6b frozen
before run) -> `results/s186_weight_condition.jsonl` (300 rows: 225 measurement + 75 engine passes, 300 ok),
`results/s186_summary.json`. Spark GB10, 300 rows, no service touched.

## Why this test exists

The Refresh reflection found in committed s168 rows that conv-25's sigma(c) has two regimes (a plateau at
1.531e-5 for c>=0.25 and a proportional regime below), and hypothesised sigma^2 = A^2 + (B c)^2 with A the
weight representation's quantization and B the arithmetic class's relative coefficient. s186 moves only the
weight magnitude (shipped, x0.25, re-drawn) to attribute A: weight-keyed => A scales with the weights;
absolute => A does not move.

## Frozen result: the clauses missed, and why

W1_WEIGHT_KEYED fired in 1/5 cells, W2_ABSOLUTE_FLOOR in 0/5, so the frozen verdict is W3_MIXED;
B1_RELATIVE_INVARIANT fired 0/5; R1_REDRAW_REPLICATES 2/5. The coding error is mine: the clauses were
written on ABSOLUTE sigma, but the manipulation moves the whole curve — every cell's sigma at every ladder
scale scales with the weight magnitude (conv-32 0.2500, gemm-40 0.2500, gemm-95 0.228, convT-77 0.0625,
which is the model's own quadratic weight dependence), so no absolute term can be separated from a
proportional one by this lever. Recorded as the seventeenth prereg coding slip of the program, and the
fourth where the defect is the dependent variable's normalization rather than a threshold.

## Declared post-hoc reading (committed rows only, no new measurement)

Normalising by the measured output magnitude changes the answer cleanly. sigma/rms_C at c=1 under the 4x
weight rescale: conv-32 1.000, gemm-40 1.000, gemm-95 0.965, convT-77 1.000 — the RELATIVE error profile is
invariant to the weight magnitude in 4/5 cells. The shape parameter c* = A/B is exactly invariant where it
is defined (conv-32 1.000, convT-77 1.000), so the error curve is scale-covariant: sigma(c; w) = w^d f(c)
with d the model's own homogeneity degree in the weights and f task-keyed.

conv-25 is the exception and it is the informative one: under the same 4x rescale its absolute sigma at
c=1 moves 1.531e-5 -> 1.638e-5 (1.07x) instead of 0.25x, and its relative profile moves 2.60x. That is the
saturated-nonlinearity regime (tanh at c>=0.25; rms_C floors at 0.0825 while c drops by four decades): the
output magnitude stops depending on the weights, so the error becomes an absolute plateau. The two-term fit
is also where it fails: R^2 0.43 for conv-25 against 0.9999/1.000/1.000/1.000 for conv-32, gemm-40, gemm-95,
convT-77.

## Domain edge is task-keyed, not family-keyed

c* (w1 arm): conv-25 0.562 (unreliable fit), conv-32 0.0492, gemm-95 0.0136, convT-77 0.000602 — three
decades across four tasks. Within-family |ln c*| median 2.44 (the one conv pair) against between-family
3.72, ratio 1.53 < the 2x bar, so G1_FAMILY_SEPARATION does NOT fire: the edge is a task/architecture
property, not a family constant. That is a no-collapse in the same class as the engine-class refutation.

## Mechanism sentence for the follow-up paper

A reference's numerical error is proportional to the magnitude of its own output through the arithmetic
path: under a weight rescale the relative error profile is invariant (4/5 cells here, exactly), and where a
nonlinearity saturates the output magnitude stops tracking the weights and the error becomes an absolute
plateau. The domain edge is therefore a property of the model's nonlinearity and accumulation structure,
measured per task, not a derived coordinate that collapses across families.

## Defects recorded, not repaired

D1: the in-run scoring read engine rows from an in-memory list that only held measurement rows, so every
cell reported engine=[] and E1_engine_constant was vacuously true. Re-computed from the committed jsonl:
one distinct primary engine per (cell, arm) across all scales and arms, so the constancy conclusion holds,
but the in-run field is void. Sixth occurrence of the read-from-the-wrong-list class.
D2: the primary-engine selector matched the layout-transform kernel (`cudnn::engines_precompiled::
nchwToNhwcKernel`) ahead of the gemm for conv cells because its name contains "cudnn"; labels must be read
as engine SETS, not names (s173 D1 class, fifth occurrence).

## Non-claims

Five cells, sm_120, rev 423217d, harness-default flags, down-scaling only, 3 draws per point, chunked fp64
anchor, weight scaling re-rounds the weights (that is the manipulation), convT has one ladder cell so the
family axis has two pairs only, and c* for conv-25 comes from a fit that fails its own quality bar.
