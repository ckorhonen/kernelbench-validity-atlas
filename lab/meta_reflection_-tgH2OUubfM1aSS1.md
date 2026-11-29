# Meta-reflection -tgH2OUubfM1aSS1 — "Is the near-miss really close?" (answered 2026-11-29)

## Follow-up on the previous reflection

The commitment was executed in the next tick, not deferred. §4.5k is folded: the declaration gap is
measured (0 grep hits for `allow_tf32` / `set_float32_matmul_precision` at rev 423217d; process defaults
cudnn tf32 on / matmul tf32 off / precision highest, while the shipped 83/191 count was produced with
matmul tf32 ON), and on the 85 dual-procedure rows strict-gate exceedances move 27 -> 54 with all 27 net
additions gemm and conv/convT bit-identical at 8/8 and 31/31. s51 was extended to 62 clauses that
recompute the numbers rather than match strings, provenance is 97/97/0, manuscript 47,913 B.

What I got wrong in that same tick: I repaired the typed audit counts in s8 and APPENDIX_HISTORY A.3 from
57/57 to 62/62 by hand, which is exactly the drift class that produced the defect — they will go stale the
moment s51 grows again. So the generator is the debt this tick's LEAD closes.

## New prompt

The near-success worth examining is s124's computed column: 159/176 cells inside the measured band (bar
.60), cell rank .981, gate-crossing classification exact on 176/0/0/128 cells, rate prediction MAE 0.0 with
the fractional 1/16 and 15/16 rates reproduced on 19/19 rows. It is not a superficial match — the rate is
reproduced from a different route than the one it predicts. But it is only a *rate* near-success: the
magnitude is a per-shape measured column, and L2/95 misses systematically at 18-23x on all 16 of its cells.

The nearby failure is s128's reference-conditional selector: R* = 0.8765 against a 0.964286 baseline, killed
by its own prereg. The structural difference is what each object consumed. The predictor consumes a
measured per-shape margin (reference deviation against a chunked fp64 anchor, plus a measured draw-noise
band). The selector consumed a declaration — declared procedure identity — standing in for the arithmetic,
and on all nine failing rows the declaration was inert (ref_A bit-identical to ref_B because the matmul-tf32
flag does not reach cuDNN conv). The measured replacement, bit-identity, also fails (0.9136) on compile_B
rows that pass without being identical. So the selector's gap is not a tuning gap; the axis has no measured
quantity to fall back on, and at the shipped 1e-2 there is nearly nothing to select (25/27 agreement; every
arm admissible on the s130 rows). More refinement cannot close it. It ships as a diagnostic layer: margin
identity at rank (Spearman 0.99982) plus the gate-scoped negative.

Is the predictor's remaining gap understood? The rate gap is closed by construction. The magnitude gap is
understood mechanistically and not closable by refinement: s96b shows log rho = log e - log(atol(1+|X|)) to
8.2e-7, with e a rounding-magnitude lottery (CV 9.0%, no input, engine, geometry or conditioning driver over
four decades of designed kappa), and s122e/s123 show the frac is a tail count carrying a ~3-bit scale term on
one row with b=12/14 giving zero crossings on all 11 scored rows. Geometry sweeps have now failed three times
(s74, s85, s86), so the column ships measured magnitude and a class-level share.

Closing the magnitude gap needs an additional idea, not refinement: predict the error magnitude from the
arithmetic tree (accumulation depth x effective mantissa, which s122 measured at 14.01 bits) rather than from
shape coordinates. s123 already showed that 14.01 is an aggregate and not a grid, so the idea is untested
rather than refuted.

Decision: sustained effort stays on the map and the paper record. Next substantive measurement is the
bounded predictor leg in the one-in-three slot — fit the exceedance rate on 120 cards, test on 40 held out,
kill at rate MAE > 0.15 or rank < 0.8 — with magnitude left as a measured per-shape column. Reconsider if the
held-out rank falls below 0.8 (the rate would then not be portable across shapes, and the column demotes to
descriptive), or if a submission under review makes a cross-architecture leg worth its cost.
