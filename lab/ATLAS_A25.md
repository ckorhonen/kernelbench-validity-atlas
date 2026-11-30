# ATLAS_A25 — s136: per-(task, procedure) budget share measured on 8 benchmark gemm rows; the synthetic share band does not transfer, and the reason is structural

Prereg lab/s136_prereg.md and runner lab/s136_benchmark_share.py committed at 766e3c8 before the run.
Artifacts: results/s136_benchmark_share.jsonl (sha256 9e76e23b…, 64 draws, 64 ok), s136_summary.json,
s136_analysis.json, s136_column_patch.json. Frozen branch: ONE_SIDED_ATTRIBUTION (8/8 rows, threshold >=5).

## What was measured

8 of the 27 gemm rows (frozen every-third rule over the s135 column: L1/6, L1/15, L2/28, L2/33, L2/53,
L2/63, L2/75, L2/88), 8 s110 draws each, three declared procedures (P_B shipped tf32, P_A strict fp32,
P_M medium), one fp64 anchor per draw. Instrument green: K1 repeat bit-identical 8/8 tasks; 48 anchors
carry a row self-check at rel 0.0; 16 anchors are whole-model (L1/15 probe-failed, L2/75 chunk-mismatch),
declared, with no row self-check available.

## Result: the shipped procedure exceeds on every draw, and the attribution is one-sided

P_B exceeds the 1e-4 gate on 8/8 draws on every one of the 8 tasks: rho median 1.54 (L2/53) to 15.06
(L2/88), full range 1.38-21.10. P_A is admissible on 8/8 draws everywhere, rho max 0.148. P_M is
bit-identical to P_B on all 8 tasks, so the three declared procedures are two effective realizations —
the mantissa is not separated by `medium` on this arch (s134's declaration repeats).

The attribution share (fraction of elements where P_A and P_B disagree beyond the gate that are
attributable to P_B being out of budget against the anchor) is 0.9888-1.0000 on all 8 rows, and the
mirror share with P_A as reference is 0.0 on all 8. So on benchmark gemm tasks under the shipped
procedure, a clean-precision realization is denied admission entirely by the reference's own budget:
there is no element where the disagreement is the candidate's fault.

## Why this kills the band transfer, and what it means

The s94/s95 band [0.25,0.75] was measured with a *partial-carrier* candidate (a chunked fp32 tree whose
error is comparable to the reference's). On benchmark tasks the candidate stand-in is the strict arm, whose
error is ~0, so the split is near-tautological: if |P_A - P_B| > thr and P_A ≈ anchor, then P_B must be
over budget at that element. The prereg declared that risk; the measurement confirms it rather than
discovering it. The transferable statement is therefore not a share constant but the per-task budget
consumption, which is what the certificate needs: frac_over at 1e-4 under P_B spans 1.19e-4 (L2/53) to
1.0 (L1/6), four decades, so no population band on frac survives either. Every arm is admissible at the
benchmark's own 1e-2 gate (rho max 0.211), so the strict-gate cost exists only for the strict claim.

## What the column gains

8 of the 27 rows move from `unmeasured_rate` to measured: rate 1.0 under P_B and 0.0 under P_A on all
eight, with per-task rho, frac and the measured attribution (s136_column_patch.json, s135 column schema).
The other 19 rows keep `unmeasured_rate`; the borrowed band is retired for these 8 and remains a declared
population statistic for the synthetic family only.

## Instrument repair (declared)

kb_draw._anchor_impl raised on reduction-style outputs whose dim0 collapses (L2/75: block 0:16 has dim0
1 != 16). Added a declared whole-model fp64 fallback (`whole_chunk_mismatch`) that fires only where the
old code raised, so no previously shipped artifact changes. `anchor_rho_stream` keeps the old raising
behaviour — debt.

## Limits

One arch; gemm only; composite level-2 tasks mix the matmul flag effect with elementwise arithmetic; the
candidate stand-in is a procedure arm, not a submitted kernel; 8 draws resolve a rate, not a tail; the
share statistic is degenerate under a clean candidate, so it is reported as a direction, not a magnitude.
