# ATLAS A15 — the shared-draw rescore passes: the tail model reproduces 10 of 11 boundary-row fracs at 0.93-1.00x, and its one miss is a tail-hypersensitivity case, not a missing term

Date: 2026-11-18 (tick #s123). Artifacts: lab/s123_prereg.md (frozen pre-run, commit 3f8af73),
lab/s123_shared_draw.py, lab/s123_analysis.py, results/s123_shared_draw.jsonl (23/23 ok), results/s123_component.jsonl
(6/6 ok), results/s123_summary.json. CPU only on spark (torch 2.14.1+cu130, GB10 host, no GPU context), 118.8 s
leg A + 40.3 s leg B, `kb_draw.build(protocol="s110")` as the only draw constructor.

## Q1 — TAIL_COMPOSES_SHARED_DRAW at the frozen s120 clauses

Population: the 23 boundary rows of lab/s120_rows.json (19 TF32_TENSOROP, 4 OTHER), built under the map producer's
own draw protocol (one seed, get_init_inputs -> get_inputs -> Model(*init)), so prediction and recorded frac share
one (weights, inputs) pair.

- rank(frac_pred, frac_meas) over the 19 in-domain rows = 0.9943 (s120's cross-protocol figure was 0.952).
- 10 of 11 positive-frac in-domain rows land inside the frozen [0.5, 2] band: L2/25 0.932, L2/53 0.948, L2/35 0.957,
  L1/11 0.966, L2/68 0.979, L2/15 0.983, L2/81 0.990, L1/81 1.000, L2/77 1.000, L2/10 1.000.
- 1 miss: L2/95 at 20.0729x (predicted 4.6395e-2 against 2.3113e-3).
- Zero-frac clause: 8/8 in-domain rows with frac_meas == 0 predict exactly 0.0.
- Out-of-domain, predeclared non-explanatory: L2/26 0.2166 vs 5.6546e-5 (3831x), L2/48 5.353e-7 vs 1.8146e-8
  (29.5x), L2/93 1.770e-7 vs 2.311e-7 (0.77x), L2/100 0.0 vs 0.0.

Reading: the model that scored 3-of-11 misses against the map's recorded fracs scores 1-of-11 when both sides are
computed on one draw. The earlier magnitude failure was the protocol defect s122d located, not a missing term in the
model. The conv rows — which s122's prose left "measured-only pending the depth-indexed eps version" — now carry a
same-draw computed value inside the band (L2/25 0.932, L2/77 1.000, L2/10 1.000, L2/15 0.983, L2/35 0.957).

## Q2 — component decomposition on the shared draw: one localised, two not

K1 tie-out V_b vs Q1's prediction: 0.0 relative on 6/6 rows (exact). Frozen s121 coding returns COMPONENT_LOCALISED,
but the composition of that verdict is the honest part: L2/77 localises (V_w 1.000 — the weight round alone carries
its 64 crossings), while L2/95 (V_w 17.0, V_x 0.0067, V_b 20.07) and L2/25 (V_w 0.0139, V_x 0.0104, V_b 0.932) are
unexplained by any single operand. L2/25's joint term is again superlinear: neither operand alone crosses the gate
meaningfully while the pair lands at 0.932 of the measured value. Controls behave: L2/81 V_b 0.990, L1/81 V_b 1.000,
L2/26 V_b 3830.8 (out of domain as predeclared).

## Q3 (declared diagnostic, no verdict) — frac_pred is a knife-edge in eps, and 10 bits is the measurement's eps

At 12 and 14 explicit mantissa bits the model produces ZERO crossings on all 11 scored rows (n_over 0, max_ratio
0.312-0.849). At 10 bits it lands 0.93-1.00x on ten of them. So the recorded fracs are not "a 10-bit round with a
coarse constant": they are the 10-bit effect, reproduced to within 7% on the rows where the reference rounds operands
to TF32. The consequence for L2/95 is sharper than the s122 prose: its measured frac (2.3113e-3) lies between the
b=10 prediction (4.6395e-2) and b=12 (0), so no uniform mantissa reproduces it — because frac is a tail count, two
extra bits of operand precision drop it from 20x over to zero. s122b's effective mantissa of 14.01 bits is therefore
an aggregate of the reference's error, not a grid the model can adopt: the depth-indexed eps branch as a GLOBAL
rescale is unnecessary, and the right object is a per-row eps-sensitivity band (measured), which this leg now has.

## Consequence for the column

The tail column ships as a same-draw computed prediction for all 19 in-domain rows, 10 of 11 inside [0.5,2], one named
miss (L2/95, 20.07x, TF32 tensorop GEMM with a finer effective mantissa and tail hypersensitivity), 8/8 zero rows
exact, with the eps-sensitivity band (b=10 vs b=12/14) stated per row. The reconsider-if clause from the 02:11Z
reflection (">1/3 of rows outside the frozen clauses => per-shape, no law") did not fire: 1/11. GB10/sm_120,
torch 2.14.1+cu130, CPU model vs GPU-measured fracs.
