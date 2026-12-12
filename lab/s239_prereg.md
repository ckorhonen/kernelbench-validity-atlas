# s239 PREREG — engine alternation at n>6 on the strict stratum (D18)

Committed BEFORE lab/s239_engine_alternation.py exists (separate prereg file, docstring-not-applicable).

## Provenance
- Debt D18 from s236: "the engine-alternation observation on T1/C needs n>6 before it is called a mechanism,
  and the prereg's cand_draw definition should carry the engine criterion in future legs."
- Reflection 4yObUit0_bGIxpvt (this tick) named this leg the only remaining route to real realization
  variance after s238's within-process null, and named the escape route from the four failed magnitude keys.
- s236 observed, on T1 = L2/34 compiled arm, 3 triton / 3 cudnn engine strings over 6 calls with
  bit-identical outputs. s226 established the engine-key instrument debt: argmax must be
  compute-filtered (plumbing kernels win raw argmax).

## Question
At fixed shape, seed and flags, over N=8 fresh processes per arm, is the compiled arm's compute engine a
DRAW (>=2 distinct compute_argmax_name) on the tasks where s236 saw alternation, and does any engine change
propagate to output bits?

## Design (declared, frozen)
Tasks: T1 = L2/34 (the s236 alternation observation), T2 = L1/68 (gemm flag-inert control), T3 = L1/79
(negative control). Same declared population as s236 so this is an extension, not a redefinition.
Arms:
  R  = reference model, fp32, N=8 fresh processes, 1 call each.
  C  = torch.compile reference model, N=8 fresh processes, 1 call each.
N=8 exceeds D18's n>6 bar. Every call records: engine key (compute-filtered argmax per s226), full ranked
compute-name census, output sha256, output shape, finite flag, live cudnn/matmul flags, torch/cudnn build.
Inputs fixed seed 1234 via the task's own get_inputs (s236 K3 convention).

## Frozen decision rule (declared before measurement)
Per task and arm: D = number of distinct compute_argmax_name over the 8 calls; H = number of distinct
output hashes.
  ENGINE_DRAW_REPRODUCED if any task has D_C >= 2.
  ENGINE_STABLE if all tasks have D_C == 1.
  if KILL_INSTRUMENT_FIRED: no verdict.
  elif ENGINE_DRAW_REPRODUCED and any task has D_C>=2 and H_C==1: ENGINE_DRAW_NO_BIT_PROPAGATION —
       engine selection is a genuine draw that does not reach output bits; the draw hypothesis gains its
       mechanism and magnitude must be draw-conditioned.
  elif ENGINE_DRAW_REPRODUCED and any task has H_C>1: ENGINE_DRAW_PROPAGATES — the draw reaches bits; the
       pair-stability construction is non-degenerate and repeats-to-stability becomes the deliverable.
  else: ENGINE_STABLE — engine selection was noise on a 6-call sample; the draw hypothesis loses its only
       mechanism; the residual returns to unattributed structure and the interval column ships as decided.

## Kill / instrument clauses
KILL_INSTRUMENT_FIRED if <44 of 48 rows ok, or any task fails to produce a finite output on any arm.
K1: T1/T2/T3 resolution by exact filename (s193 rule); IDENTITY_MISMATCH recorded not repaired.
K2: engine key must be compute-filtered; if any arm's compute_argmax_name is NONE, the census is written out
    so the filter can be audited (s226 defect class).
K3: tie-out to s236 — T1/C's engine set in s236 was {triton_per_fused_convolution_gelu_mul_native_layer_norm_0,
    sm80_xmma_dgrad_implicit_gemm_indexed_*}; this leg reports whether both reappear and at what share.
K4: declared scope limit — torch.compile on GB10 may pin a different engine mix than s236's 6-call sample
    simply because n differs; a change in the MIX is not a verdict change unless D crosses 2.

## Non-claims
One arch, one torch build, fp32 only; torch.compile measured as the reference-model path; no timing claim;
a stable engine on three tasks does not prove stability on the population.

## Writes
results/s239_engine_alternation.jsonl, results/s239_engine_alternation_summary.json, results/s239_rows/*.json,
lab/ATLAS_S239.md. Runs on spark in ~/kb-lab.
