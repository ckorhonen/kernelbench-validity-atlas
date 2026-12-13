# s240 prereg — allclose symmetry probe (D20 gate)

Committed BEFORE `lab/s240_allclose_symmetry.py` was written and before it ran.

## Why

s238 (comment R6u-6sIMD4QxP9R3, 2026-12-12) found on torch 2.14.1+cu130 that `torch.allclose` is
symmetric in its first two positional arguments, so the gate boundary is `rtol*max(|a|,|b|)` rather than
"reference-scaled". That supersedes two published statements of mine:

1. `understand_2026-12-12/p1_harness_flag_audit.md`: "rtol scales by the **reference**, the opposite of what
   sylve_recursions' protocol correction says" — the direction claim is wrong; the *order* claim (eval.py
   passes the reference first) is right but inert under symmetry.
2. `paper/ATLAS_S236.md` K3 harness paragraph: the same reading.

The floor manuscript's §2 predicate (`torch.allclose(B, A, ...)`) is already correct in effect because it
names both operands and does not assert a direction, so it needs no number change — only a clarifying
sentence that the boundary is max-magnitude-scaled.

## What is measured

12 constructed rows: 8 in-band boundary rows at ref magnitudes 1e4, 1e-3, 1.0, plus 4 rows where one operand
is 100x the other (the discriminating case — if the predicate were reference-scaled these would differ
between orders). Plus a bisection of the fwd boundary at ref=1e4 in both directions to 1e-6 relative
resolution. CPU only, tiny tensors, no CUDA work, no model call.

## Declared verdict rule

- **SYMMETRIC** if `fwd == rev` on all 12 rows and the bisected boundary is within 1% of `rtol` at a
  magnitude where `atol/|ref| = 1e-8` (i.e. rtol-dominated). Then the tolerance is max-magnitude-scaled and
  the direction claim in P1/s236 is RETRACTED.
- **ASYMMETRIC** if any row disagrees between orders. Then the direction claim survives and s238's probe
  was too narrow.

No threshold will be changed after the run. If the probe fails on a different torch build, the prose says
"on torch 2.14.1+cu130" rather than a universal statement — that scope was declared pre-run.
