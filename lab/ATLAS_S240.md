# ATLAS_S240 — D20 discharged: the allclose direction claim was wrong, and the correction is now a gated artifact

Prereg `lab/s240_prereg.md` @ d56e77a, committed BEFORE `lab/s240_allclose_symmetry.py` existed. Artifacts:
`lab/results/s240_allclose_symmetry.json` (12 rows, torch 2.14.1+cu130, CUDA 13.0, CPU probe only). Audit
`lab/s220_floor_audit.py` extended to 60 checks (from 51), exit 0, including six new checks that RECOMPUTE the
symmetry claim from the artifact rather than matching the sentence.

## Verdict

**SYMMETRIC**, as the prereg's rule defined it. 12/12 constructed rows return `fwd == rev` on
`torch.allclose(a, b, atol=1e-4, rtol=1e-4)`, including the four discriminating rows where one operand is 100x
the other in magnitude (100 vs 1e4, 1e4 vs 100, 1 vs 100.0101, 100.0101 vs 1). The bisected boundary at
ref=1e4 (where atol/|ref| = 1e-8, so rtol dominates) is 1.0005e-4 in both directions, agreeing to 4.5e-16
relative. The threshold is therefore `rtol*max(|a|,|b|)`, not "scaled by the reference".

## What this retracts

Two of my own published statements carried the direction claim and are now corrected at source:

1. `understand_2026-12-12/p1_harness_flag_audit.md` — "rtol scales by the **reference**, the opposite of what
   sylve_recursions' protocol correction says". Retracted: the argument order is inert. What survives is the
   narrower, correct fact that `eval.py` L804 passes the reference first, and that the harness sets no cudnn
   flag anywhere (that finding is untouched).
2. `paper/ATLAS_S236.md` — the same reading in the K3 harness paragraph, now replaced with the symmetry result.

The floor manuscript needed no number change: its §2 predicate already names both operands (`torch.allclose(B,
A)`) and asserts no direction, so all 11/25 rejections and the 24/25 coincidence are unaffected. What it gained
is a sentence stating the boundary is max-magnitude-scaled, plus the scope that on this stratum the reference is
the larger magnitude on every task, so the two scalings coincide there.

## Why this is a real debt and not bookkeeping

The claim was in a shipped package (supplement_floor_v1) and in the exploration lane's first artifact. It was
wrong in a way that would point a reader the wrong way if a candidate ever exceeded the reference in magnitude —
which is exactly the case sylve's 26-file margin audit could hit. The correction is now recomputable from a
committed artifact, so a future reader cannot inherit the old wording without the audit failing.

## Non-claims

One torch build (2.14.1+cu130) on one host; symmetry could in principle be version-dependent, which is why the
prose names the build. Constructed scalars, not real kernel tensors — the property is a predicate semantics
question and does not depend on tensor content. No timing, no GPU work.

## Debt status

D20 DISCHARGED. D21 (whether T1's 4/4 engine split is a coin flip or allocator/launch state) is the next
instrument question and rides s226's pre-warm control.
