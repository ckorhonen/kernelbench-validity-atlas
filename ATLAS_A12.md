# ATLAS_A12 — the reference's conv pipeline is a measured function of (C, H), not of C alone:
# ownership of a failing verdict is decidable from that map, and dominance-keyed classes are unstable

**Artifacts:** `results/s119_engine_extent.json` (38 tuple profiles), `results/s119b_rekey_full.json`
(ownership re-key), `results/s119c_tieout.json` (tie-out closure). Prereg frozen and committed
(`lab/s119_prereg.md`, b9a32c8) before the first row was recorded. Spark GB10, torch 2.14.1+cu130,
cudnn tf32 True / matmul tf32 False (s71 procedure A), conv2d 3x3 s1 p1 fp32, one seed-0 draw per cell,
profiler only, no timing claimed. Population: the 38 distinct (H, W, C, CO) tuples of the 56 s115 rows
(`r1_conv_gated.jsonl`, sha256 e578e4a4...).

## Why it was run

s117c keyed s115's ownership by an engine class measured at ONE extent per C_in (H=W=4, s117b) and
declared that as its non-claim. s117 had already been wrong on 3 of 4 borrowed dispatch cells. This leg
removes the borrow entirely: every row gets its own measured class.

## Measured map (relabelled pipeline rule, 38/38 cells)

| C_in | cells (H -> pipeline) |
|---|---|
| 5 | 3 -> DIRECT (cudnn direct kernel) |
| 9 | 4 -> FP32_SIMT |
| 12, 16, 20 | 3/4/7/10/14/20/28 -> TF32_TENSOROP |
| 32 | 5, 8 -> WINOGRAD; 12, 24 -> TF32 |
| 48 | 6 -> WINOGRAD; 10, 18, 26 -> TF32 |
| 64 | 4 -> TF32; 7, 10, 14 -> WINOGRAD; 20, 28 -> TF32 |
| 96 | 5, 8 -> WINOGRAD; 12, 24 -> TF32 |
| 128 | 6, 10 -> WINOGRAD; 18, 26 -> TF32 |
| 256 | 4, 7, 10 -> WINOGRAD; 14, 20, 28 -> TF32 |

Totals: 23 TF32 tensorop, 13 winograd pipelines, 1 direct, 1 fp32 SIMT. Q1 fires KEYED
(BRANCH_CLASS_EXTENT_KEYED): no C_in with >=3 extents is extent-stable. The dispatch is not a threshold
either — C=64 is non-monotone (TF32 at H=4, winograd at 7-14, TF32 at 20+), so the map is a heuristic
table over the pair, not a law in H.

## Ownership re-keyed by the row's own measured class (540 failing arm-checks, ties out to s115)

| reference pipeline | ieee failing checks | reference-owned | frac |
|---|---|---|---|
| TF32_TENSOROP | 175 | 170 | 0.971 |
| WINOGRAD_PIPELINE | 85 | 5 | 0.059 |

Diff 0.913, z 32.1 -> BRANCH_OWNERSHIP_CLASS_KEYED_FULL, as predeclared (P2 required >=0.15 and z>=2).
Mechanism is not mysterious: q = candidate error / reference error, so a reference that carries TF32
error (~2.2e-4 rel, A2) puts any ieee candidate's failure in the reference-owned band, while an fp32
winograd reference leaves the two errors comparable (shared band). The useful consequence is that
ownership needs no per-row profiling: it is a lookup on (C, H) at ~91pp separation. s115's aggregate
0.324 reference-owned fraction is superseded — it averaged 23 TF32 cells against 13 winograd cells.
s117c's 0.739 vs 0.533 (diff 0.206) is withdrawn: keying at H=4 mislabels 13 cells.

## Instrument finding: dominance-keyed classes are unstable

14 of 38 cells have dominance != pipeline, because a winograd pipeline's multiply stage is itself a
cutlass SIMT sgemm (0.42-0.52 of device time) and the transform stages carry the rest. At both tie-out
cells the dominance label flipped between two runs of the same cell ((4,4,32,32): WINOGRAD then
FP32_SIMT), while the pipeline rule (winogradForwardData4x4 AND winogradForwardOutput4x4 present)
matched s117b's independent run 2/2 under refinement. The relabel rule is therefore the instrument of
record and s117/s117b/s117c class labels are relabelled under it from stored raw events; no GPU rerun
is needed to audit any label.

## Negative cross-check

A5's 21 delivered-arm flips do NOT follow the pipeline class: 14/35 TF32 rows (40%) vs 7/19 winograd
rows (37%). The class key explains ownership, not gate stability. A5's reference-realization
instability stands as its own effect.

## Non-claims

One draw per tuple, no draw band. Reference path only; the candidate arms' engines are not measured
here. No timing. Conv 3x3 s1 p1 fp32 only. Covers the 56 s115 rows, not the benchmark. The
pipeline label names the reference's dispatch choice, not a claim about which is faster.

## Next

Two follow-ups, in order: (1) extend the map to the b1 reduction and matmul rows so the certificate
carries a pipeline column for every op class it scores, not just conv; (2) re-run the A5 flip analysis
with the pipeline column attached to test whether the flips concentrate on the small-H winograd cells
at n>=5, which the 56-row sample cannot resolve.
