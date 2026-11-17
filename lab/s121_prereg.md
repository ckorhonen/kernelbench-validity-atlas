# s121 prereg — component decomposition of the s120 magnitude failures (FROZEN before run)

Frozen at 2026-11-17T16:55Z. Committed before the runner executes. Verdicts read off the clauses below,
no post-hoc adjustment.

## Object

s120 shipped TAIL_COMPOSES at its frozen bars (rank 0.952, 3/11 ratios outside [0.5,2] against a
4-of-11 kill, 8/8 zero rows correct). The three ratio failures are L2/95 (pred 0.0485 vs meas
0.00231, ratio 21.0), L2/25 (pred 3.63e-7 vs meas 4.52e-4, ratio 0.001), L2/77 (pred 0.0078 vs
meas 0.0313 on n=2048, ratio 0.25).

This leg asks WHERE the prediction error lives: in the activation-rounding term, in the
weight-rounding term, or in neither. It is a decomposition of the same quantity s120 predicted, not a
new prediction; no parameter is fitted.

## Variants (all CPU, seed 0, fp32 accumulate, no CUDA context)

  V_w  round only the model's parameters/buffers to TF32 (10 explicit mantissa bits, RNE)
  V_x  round only the forward inputs to TF32
  V_b  round both (reproduces s120's construction exactly; this is the K1 tie-out)

Per row and variant: frac_pred = mean[ |x_v - x_ref| > 1e-4 + 1e-4|x_ref| ], maxabs_d, max_ratio,
n_elems, plus the count of over-gate elements.

## Population

Six rows, all carried from s120_rows.json with their recorded frac_meas unchanged:
  failing in-domain: L2/95, L2/25, L2/77
  passing in-domain controls: L2/81, L1/81
  out-of-domain control: L2/26 (winograd pipeline, TF32 input rounding is not its mechanism)

## Frozen clauses

K1 TIE-OUT: V_b must reproduce s120's frac_pred for every row to within 1e-6 relative, else
INSTRUMENT_FAILED and no verdict is read (the variant code changed the shared path).

K2 LOCALISATION: for each failing row, a variant is "explanatory" if its frac_pred / frac_meas lies in
[0.5, 2]. COMPONENT_LOCALISED means at least one failing row has exactly one explanatory variant while
the other variant is non-explanatory. COMPONENT_MIXED means no failing row has a single explanatory
variant. COMPONENT_UNEXPLAINED means no variant is explanatory on any failing row.

K3 CONTROLS: L2/81 and L1/81 must stay inside [0.5,2] under V_b (they did in s120); L2/26 must stay
non-explanatory under V_b (out-of-domain, ratio 3861 in s120). A control breach is reported, not
repaired.

## Verdicts and what ships

COMPONENT_LOCALISED => the column carries an operand-scoped error model: the named operand term is the
model, the other term is declared negligible for that row, and the domain narrows accordingly.
COMPONENT_MIXED => the column keeps s120's rank-composing statement with a measured per-row magnitude
error (worst 21x) and no operand attribution.
COMPONENT_UNEXPLAINED => the GPU reference carries an error term that neither operand's rounding
produces; every failing row ships as measured-only and the tail model is restricted to rows where V_b
already lands in [0.5,2].

No further modelling this cycle beyond the verdict above: the reflection's next-tick instruction is to
score the same 23 rows against the same frozen clauses before extending to fresh out-of-family tasks.

## Cost

CPU only on spark (CUDA_VISIBLE_DEVICES=""), 6 rows x 3 variants = 18 forward passes, ~3 min.
