# ATLAS A28 — class key audit (s141/s141b), 2026-11-30

Question from the debt list: does a profiled engine class predict the realization cluster on the 191 cards
without a per-draw hash, and does the realization then determine the gate verdict?

Artifacts: `results/s141_class_key.json` (leg A), `results/s141_blind_profile.jsonl` + `_summary.json` (leg B,
46 cells, sha256 8e06bc0b…), `results/s141b_k1.json` (instrument control, amendment 1), `results/s141_analysis.json`
(recomputation of every number below).

## Leg A — realization is not a verdict key

The 105 cards whose profiled top-1 is a TF32 tensorop engine exceed the strict gate on **76** (72.4%). The frozen
kill (fraction < 0.90 => the realization does not determine the verdict) **fired**. The 29 counterexamples are
within budget at 1e-4 with frac_over exactly 0.0: 18 gemm (rho 0.0-0.81, small-K shapes), 5 conv_transpose
(0.0-0.48), 4 elementwise (0.39-0.69), 2 conv (0.09-0.30). So a TF32 realization is necessary but not sufficient
for a strict-gate failure: magnitude stays a per-shape measurement, exactly as the s92/s93 frac-boundary work
implies. A class-alone gate rule scores 0.8115 against a base-rate rule's 0.5654 — better than nothing, but the
29 false positives are the reason the certificate carries measured magnitude rather than a class lookup.

## Leg B — the class field completes, and the dominance label is blind only on helper-dominated rows

46 dominance-blind cards (label OTHER, no s114 restricted profile) were re-profiled under the shipped default with
a whole-model fp64 anchor. All 46 ok; instrument control (amendment 1: leg B's K1 selector was a set of one tuple,
so the repeat never fired) supplied by s141b: bit-identical repeats 3/3, anchor repeat rel 0.0. The restricted
extract finds **0** hidden tf32/fp32 compute engines under the frozen definition (share >= 1%), i.e. these rows
genuinely run pointwise/reduction/pool/depthwise kernels, and their reference rho at 1e-4 is 0.0005-0.006 with one
exception. Completed field: 112 TF32_TENSOROP, 16 FP32_SIMT, 11 FP64-labelled, 1 CUTLASS, 36 OTHER, 15 NO_COMPUTE.

Declared residual: **L2/34** (conv_transpose) has rho 18.33 at 1e-4 while the restricted extract picks a layer_norm
kernel (share 0.277) as its compute candidate, so the conv engine is below it in the event list. The class field is
blind to that row's tf32 realization; one row in 46, recorded rather than patched.

Contrast with s114: on the 13 rows selected *because* their whole-model top-1 was blind, restricted profiling found
8 compute engines hidden by dominance (7 TF32 tensorop, 1 FP32_SIMT). So the dominance label's defect is confined
to rows where a layout or norm kernel dominates the profile, and it is rare in the remaining population (0/46).

## Consequence

The class field is now complete on all 191 cards (112 tf32-engine, 16 fp32-SIMT, 11 near-anchor FP64-labelled, 36
other arithmetic, 15 no-compute). It is a **realization key**, not a verdict key: it says which arithmetic the
reference installed, while the magnitude that decides the gate remains per-shape. The certificate therefore keeps
(task, measured realization) as its key with measured per-task rho/frac, and the class column is the cheap way to
report the realization where a reader does not want a per-draw hash.
