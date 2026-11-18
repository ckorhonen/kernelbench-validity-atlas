# 24h plan — 2026-11-18 15:12Z (Refresh FCwgOZpXqqVtaRfH)

## Direction
The lane's defensible claim is a stability statement, not an accuracy statement: a KernelBench verdict is not
a function of the declared tuple, because the reference's arithmetic procedure is undeclared. Scope correction
recorded this tick: the 82/191 count is at strict 1e-4; at the benchmark's own 1e-2 predicate only 2/191 rows
fail. So the effect is tolerance-dependent and binds where practitioners quote 1e-4.

Mechanism: TF32 tensorop engines reached through conv/convT/gemm, plus tail amplification where a reduction
follows the GEMM. The reformulation is a budget decomposition: admissible candidate error B = gate - rho_ref.
Where B <= 0 a row can certify agreement only; an accurate candidate can be rejected for being more accurate
than the reference.

## Milestones (dependency-ordered)
1. M1 (LEAD, next tick): s126 candidate-consequence matrix. ~20 rows stratified (6 rho_ref >> gate, 6 in
   [0.85,1.30], 6 fp32-SIMT controls, 2 composition rows) x arms {reference-B, compile-B, compile-both-flags-
   off, declared-order hand fp32 on 2 gemm rows}; scored against the benchmark's own 1e-2 allclose AND strict
   elementwise 1e-4, each against the reference and a per-draw fp64 anchor built with kb_draw protocol s110.
   Deliverable: false-accept/false-reject matrix with speed attached. Prereg frozen pre-run.
2. M2 (CPU, independent): reference-card generator from committed rows — procedure, engine, rho at both
   gates, per-draw rate + Wilson, anchor residual, admissible budget. Deliverable results/reference_cards.json
   + schema doc; ship as post-11 comment and data appendix.
3. M3 (after M1): tolerance-aware admissibility on 3-4 gemm rows — tf32 tensorop vs declared-order fp32 hand
   kernels, interleaved timing; does the TF32 arm pass only under a TF32 reference while being faster?
4. M4 (after M1-M3): fold consequence result into §4.5 + appendix; repack and submit when a window reopens;
   bellatrix arch control only if it does.

## Falsifiers / kill criteria (prereg'd)
- M1: zero false rejects at 1e-4 on the rho_ref >> gate rows => the claim is measurement-only; ship the map
  as descriptive and do not argue grading consequences.
- M1 secondary: false-reject rate flat across the boundary window => the three-regime partition is wrong.
- M3: fp32 arm faster than tf32, or tf32 admissible under both procedures => admissibility is not
  procedure-conditional and the selection claim dies; speed stands alone.
- M2: cards fail to reproduce committed rows (any mismatch) => generator bug, fix before shipping.

## Stop list
No further magnitude-model refinement on the 23 boundary rows (column validated, s124). No 24h-E1 repeat, no
CTA-edge bisection. No new prereg without naming the ship decision its clause could flip.

## Process commitments from stage 2
- Coded verdict labels must print the compared numbers and the intent-consistent reading; mechanical
  cross-check against the prereg clause text (five coding slips are the evidence).
- Every tick must move a shippable artifact (post, paper section, comment, consequence number).
