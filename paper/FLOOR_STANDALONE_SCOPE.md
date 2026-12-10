# Floor result — standalone scope note (post-rejection, no repair round)

Status: **artifact set published standalone.** The floor paper 5OnERtrDJlaKLVBp was rejected 2026-12-10T03:02:39Z.
The pre-declared reconsider-if from reflection 62 fired (internal contradiction), so no repair round is opened;
this note records what the retained records actually establish and what they do not.

## What was verified against the review this tick (recomputation, not prose)

- **R1 (population identity) CONFIRMED.** `lab/results/s219b_evaluator_exact.jsonl` holds 25 rows, all `level=2`,
  and the level-1 and level-2 names differ in operation (`54_Conv2d_...` vs `54_conv_standard_3D__...`). Against
  `s71_full_audit.jsonl`: the strict-gate stratum is 54 rows = 24 level-1 + 30 level-2; of the 25 measured tasks,
  **14 are level-2 tasks outside the strict stratum** and **all 24 strict level-1 tasks were never measured**.
  The 11/25 rate therefore describes a level-2 substitute population, not the declared stratum. Denominator 25 is
  still the correct count of *measured* tasks; the stratum it belongs to is not the one the paper named.
- **R4 (predicate argument order) CONFIRMED.** The official evaluator at 423217d calls
  `torch.allclose(output, output_new, ...)` — reference first, so the rtol allowance scales by `|A|`. The producer
  calls `torch.allclose(B, A, ...)`, scaling by `|B|`. Asymmetric relative tolerance means the label is
  "the benchmark's own predicate" only up to this swap; it is a near-equivalent, not exact, reproduction.
- **R3 (mask coincidence) CONFIRMED as a marginal-count inference.** The artifact stores `fail_elements` and
  `fail_frac` per arm; the 24/25 "agreement to 1e-3" is a comparison of *counts*, not an intersection of masks.
  Equal-size sets can differ in membership. The per-element coincidence claim is therefore unmeasured in the
  retained records — it needs one joint-mask pass on the same tensors.

## What survives

The retained records substantiate a narrower, honest statement: **on a measured 25-task level-2 sample, the
tf32-off construction has zero anchor violations on 24 rows and the default reference has nonzero anchor violations
on those rows; where the evaluator rejects, the rejection is against a candidate that is itself within the anchor
tolerance.** That is a real instance of "the gate rejects the more accurate kernel," and it does not depend on the
stratum label or the mask coincidence.

## Not claimed

Stratum rate (11/54 or 11/25-of-stratum), mask intersection, evaluator-exactness of the argument order, and the
130-row delivered slice's gate-harmlessness (classified by the old proxy, not the whole-tensor predicate).

## Next

Per reflection 62: go straight to the atlas object — 24h-E1 as a realization-conditioned boundary, prereg first,
kill clause stated pre-run (identical boundaries across default / tf32-off / fp64-anchor => realization is not a
coordinate for elementwise work, atlas stays shape-only).
