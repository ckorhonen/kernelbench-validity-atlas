# ATLAS_A30 — Refereeability predicate with instructions (s151)

Date: 2026-12-03. Script: `lab/s151_refereeability_predicate.py` (prereg = docstring, commit `ad610b9`,
frozen before the run). Artifacts: `results/s151_predicate.json`, `results/s151_instruction_column.csv`.
CPU only, no GPU leg, no new measurement — every field is read from `results/s135_reference_cards_v2.jsonl`.

## What the predicate is

A decision procedure, not a taxonomy. For each task the output tuple is
(gate, procedure, engine class, rho, frac, class) plus an **instruction** that says which object the
verdict should be judged against. The gate is 1e-4 (the shipped fp32 gate at rev 423217d,
`eval.py:83-95`); exceedance is `rho_1e-4 > 1`, the anchor-normalised diagnostic, and the two
predicates (reference-scaled vs candidate-scaled) agreed on 2,016/2,016 cells (s63), so the label
does not depend on predicate orientation.

## Measured split (P_dual = 85 cards with both procedures measured)

| class | n | op classes | instruction |
|---|---|---|---|
| C1 REF_JUDGEABLE_SHIPPED | 31 | convT 7, gemm 18, conv 6 | judge against the shipped reference; agreement is bounded, not invariant (see "C1, demoted" below) |
| C2 UNDECLARED_FLAG | 27 | gemm 27 | judge against an accuracy anchor: exceedance exists only under an undeclared flag |
| C3 REF_OUT_OF_BUDGET | 27 | convT 24, conv 2, gemm 1 | judge against an accuracy anchor: shipped reference is out of budget under both procedures |
| C4 DEFAULT_ONLY | 0 | — | (expected empty; the producer procedure adds TF32 permission, it does not remove it) |
| C5 UNMEASURED_A | 106 | conv 42, elementwise 16, convT 16, reduction 12, other 9, pool 5, norm 2, softmax 2, gemm 1, attention 1 | judge against the anchor; class provisional |

Prereg counts were C1 31 / C2 27 / C3 27 / C4 0 / C5 106 / P_dual 85 and the run reproduced all six
exactly (`prereg_drift: {}`). The reference-side gate-failure count on the same 85 tasks is 27 under
the environment default and 54 under the producer-chosen procedure — a factor of two from a flag the
harness never declares (0 grep hits at rev 423217d).

## C1, demoted after the round-25 review (measured, not argued)

The v2 revision was rejected for one substantive reason: s151's C1 rationale reasoned from REFERENCE accuracy
to CANDIDATE agreement ("both procedures' references are inside the anchor budget, so the verdict is not
reference-conditional at this gate"). That implication is false. With anchor $H=0$, $R_A=-9\times10^{-5}$,
$R_B=+9\times10^{-5}$ and $C=+9\times10^{-5}$, both references sit at $\rho=0.9$ (C1 by construction) while
$C$ passes against $R_B$ and fails against $R_A$, since $|C-R_A|=1.8\times10^{-4}$ exceeds the candidate-scaled
budget $10^{-4}+10^{-4}|C|$. Sixteen of the 31 C1 cards record nonidentical A/B reference outputs, and s151
contained no candidate-margin test on them.

That gap is now measured rather than conceded (`lab/s155_c1_candidate_margin.py`, prereg in its docstring,
frozen pre-run; `results/s155_summary.json`, `results/s155_c1_candidate_margin.jsonl`). On the 16
non-identical C1 rows at the s110 draw, with R_A, R_B, the chunked fp64 anchor and three candidate arms
(compile_B, compile_off, ref_A):

- **Zero element-level verdict flips** on 134,584,749 elements per arm: no tested candidate passes against one
  reference and fails against the other at either 1e-4 or 1e-2 (flip counts 0/0 for all three arms).
- **The reference pair is separated by up to 0.8138 gate-units** ($\rho_{AB}=\max_x|R_A-R_B|/(g+g|R_B|)$), so a
  candidate whose own margin to the shipped reference sits inside that band can flip. The measured bound is
  printed per row, not asserted.
- Controls: K1 repeat bit-identical 16/16, K4 A/B non-identical 16/16 (the population definition), K3 tie-out
  to the cards 3.2e-10, anchor self-check <=5.8e-15 where recorded.
- The 15 bit-identical C1 rows are invariant by construction ($\rho_{AB}=0$).

So C1's instruction ships as a descriptive summary: judge against the shipped reference, with the reference
pair's measured separation stated as the bound, and **no invariance claim**. The reviewer's second point is
also accepted: instructing the other classes to use an accuracy anchor changes the evaluation contract, and
the diagnostic counts do not validate that policy — the anchor instruction is a declared remedy for an
out-of-budget or undeclared-flag reference, not a demonstration that it reproduces benchmark agreement.
The C3 limitation is corrected to its measured composition: 26 conv/conv_transpose rows and one gemm row
(L2/14), which is what the flag-inertness test covers (`results/s156_summary.json`, assertion A2).

## Mechanism test — supported, with its scope stated

Prereg falsifier: if more than 1/5 of the C3 conv rows were not flag-inert, the single-realization
account would be incomplete and the split would ship as an observation with the mechanism open.

Measured: 26 of 26 C3 conv/conv_transpose rows are `bit_identical_A_B == True` and
`procedure_effect == "inert"` (frac 1.0 against a 0.8 bar) => **MECHANISM_SUPPORTED**. The differing
flag between procedures is matmul TF32, which is inert on the cuDNN conv path, so both procedures land
in one effective realization and the deviation is reference-induced, not flag-removable.

Scope, printed rather than assumed: engine labels inside C3 conv are TF32_TENSOROP 23 and OTHER 3
(two conv rows and one convT row whose top-1 profiled kernel is an elementwise kernel — a
dominance observation, declared as such since s105c). The class is a claim about one effective
realization at this rev, not a claim that no flag can move conv: s139 shows `cudnn.allow_tf32` does.

One exception inside C3 is not conv and not flag-inert: **L2/14** (`Gemm_Divide_Sum_Scaling`) exceeds
under BOTH procedures (rho 6.03 default, 1647.79 producer, frac 0.0049 / 0.8662). That row is out of
budget at the environment default, so it is the one task in the population where the anchor remedy
is required for a reason other than the undeclared flag.

## What this is not

- Class-alone accuracy is descriptive and modest: predicting "TF32 label => exceeds" on the 85 dual
  rows gives 0.694 (74 TF32-labelled rows, 51 exceeding), against a 0.6 all-exceed baseline. The
  label column is a profiler observation, not a verdict rule (s148 audited census: 0.8168 on 200
  labels).
- C5's 106 rows are provisional. Their instruction is the anchor, and the class may change when
  procedure A is measured.
- Nothing here is a speed statement. The predicate is about which object a correctness verdict is
  judged against.

## Limits (ship with the predicate)

L1 106/191 cards have no procedure-A measurement; class provisional.
L2 the chunked fp64 anchor is an approximation (self-check rel 0.0 where recorded; whole-model
fallback declared per card).
L3 sm_120, repo rev 423217d, one draw per task for the card population.
L4 the 26 conv/conv_transpose C3 rows rest on one effective realization; the 27th C3 row is gemm (L2/14);
   `cudnn.allow_tf32` does move conv (s139).
L5 "unrefereeable" means the shipped reference is out of the benchmark's own budget; the anchor
remedy is the instruction, not a claim that no correct verdict exists.
