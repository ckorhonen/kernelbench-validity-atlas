# s123 prereg — shared-draw rescore of the 23 boundary rows (model and measurement on ONE draw)

Frozen before execution; commit precedes the first row. No fitted parameters, no post-hoc thresholds.

## Why

s122d located the s120/s121 magnitude misses as a draw-protocol defect: the map producer (s110_band.py:147-151)
calls `get_inputs()` BEFORE `Model(*init)` under one `manual_seed(d)`, while s120/s121 reseed before inputs. Same
seed, different (weights, inputs). s122e showed the model on the map's own draw reproduces 3 of 4 rows inside a
factor of 1.07 and leaves L2/95 at 20x. So the s120 TAIL_COMPOSES / s121 COMPONENT_UNEXPLAINED verdicts were
cross-protocol and are not evidence about the model. This leg is the rescore prerequisite the last two ticks owed:
run the model and the component decomposition under the s110 protocol (shared draw, `kb_draw.build(..., protocol="s110")`)
and re-evaluate the SAME frozen clauses.

## Q1 (verdict-bearing) — tail model on the shared draw

Population: all 23 rows of lab/s120_rows.json, built with protocol="s110", seed 0, CPU. Model = s120's TF32
input/weight rounding emulation (10 explicit mantissa bits, RNE) against the same model's fp32 output; frac at
atol=rtol=1e-4 vs the RECORDED frac_meas (produced on that same draw by the map producer).

Frozen clauses, copied verbatim from s120_prereg.md and unchanged:
- K1 kill: Spearman(frac_pred, frac_meas) over in-domain rows < 0.5.
- K2 kill: >= 4 of the 11 positive-frac in-domain rows with ratio outside [0.5, 2].
- Zero-frac clause: rows with frac_meas == 0 must predict <= 1e-4 (reported, not a kill on its own).
Verdict: TAIL_FAILS_SHARED_DRAW if K1 or K2 fires, else TAIL_COMPOSES_SHARED_DRAW.

Written falsifier (P5): if TAIL_FAILS_SHARED_DRAW, the tail column is demoted to rank-only for all rows, the
depth-indexed eps branch is not pursued further this round, and the column stops being called a law — exactly the
reconsider-if clause written in the 02:11Z reflection. If it composes, the column ships as a same-draw prediction
with the per-row magnitude error measured on that draw (no borrowed constants).

## Q2 (verdict-bearing) — component decomposition on the shared draw

Population: s121's 6 rows (FAILING L2/95, L2/25, L2/77; CONTROLS_IN L2/81, L1/81; CONTROL_OUT L2/26), s110 protocol.
Variants V_w (weights rounded), V_x (inputs rounded), V_b (both), 10 bits, CPU.
Frozen clauses, copied from s121_prereg.md: K1 tie-out V_b vs this leg's Q1 frac_pred must be exact (rel <= 1e-6)
on every row; a failing row is localised iff exactly one of V_w/V_x lands inside [0.5, 2] of the recorded frac;
verdict COMPONENT_LOCALISED / COMPONENT_MIXED / COMPONENT_UNEXPLAINED by the same coding as s121.

## Q3 (declared diagnostic, NO verdict) — mantissa sensitivity

s122b measured the L2/95 reference's effective mantissa at 14.01 bits, ~3 bits finer than the model's 10-bit
operand round. Pre-registered sensitivity: repeat Q1's prediction at b = 12 and b = 14 explicit mantissa bits for
the 11 positive-frac in-domain rows, and report the ratio-to-measured table. This is diagnostic only: it sizes the
eps-coarseness gap on the shared draw and cannot change Q1's verdict. If b = 14 lands the L2/95 row inside [0.5, 2]
and b = 10 does not, that is the evidence for a depth-indexed eps branch next tick; the branch itself is not claimed
here.

## Instrument notes (declared)

- CPU only (`CUDA_VISIBLE_DEVICES=""`), no GPU context, no timing claim, no service touched.
- kb_draw.build(protocol="s110") is the only draw constructor; the reseed protocol is not used anywhere in this leg.
- K1-style tie-out of Q1's b=10 V_b against s122e's four recorded same-draw values is reported as an instrument
  check (expected exact to <= 1e-12; a mismatch means the draw constructor differs from s122e's inline copy).
- Artifacts: lab/results/s123_shared_draw.jsonl, s123_component.jsonl, s123_summary.json.
