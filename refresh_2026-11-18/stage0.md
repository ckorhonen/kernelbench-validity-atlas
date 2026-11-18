# Refresh stage 0 — wrap-up and evidence review (2026-11-18, tick s125)

## What stands (measured, artifact-backed)
- Map: 82/191 KernelBench tasks have a reference whose own deviation exceeds the shipped 1e-4 gate;
  interval 82.3125 [79.339,84.584], design effect 0.496 (s118), clean-clone repro s111 (REPRO_ALL_PUBLISHED).
- Procedure-keyed: under the benchmark's own flags (cudnn tf32 + matmul tf32 on) gemm|TF32 median rho 2.42,
  conv 4.57, convT 3.31; under s71 defaults gemm reads 0.039 and the 80x class gap is a flags-crossing join
  (s106/s106d/s107 retraction). Class is not a magnitude coordinate.
- Draw-keyed: boundary rows ship RATES not points (s109b L2/77 15/16; s110 16-draw band on 23 rows;
  s124 computed column predicts those rates exactly: 159/176 cells in band, rank .9806,
  tp176/fp0/fn0/tn128, MAE 0.0 on 19 rows).
- Shipped: post 11 (lZgfMTTkv7c7uegw) + 8 comments; public repo d16b0ef; MANUSCRIPT §2-§8 prose complete,
  audits s50-s54 green, provenance 88/88/0.

## Scoped failures / retractions (recorded, not hidden)
- L2/95 20x magnitude miss: stable row-level scale term (~3 bits coarse), exceedance call correct; not a
  mechanism change. 14.01-bit effective mantissa is an aggregate, not a grid (s123).
- Engine class as dispatch decision over (C, output extent), not a function of (k,s,d) (s51 retraction).
- Reference-owned share is engine-keyed but present in both classes (s117c) => carrier is not a TF32 artifact.
- 33/191 rows have top-1 dominance labels that hide a sub-dominant engine (s113); 6 of those exceed.

## Unresolved / debts
1. LEAD: rate monotonicity outside [0.5,2] — does exceed rate decay monotonically with rho, or is the
   boundary a local artifact? (12-15 rows at rho .3-.5 and 2-3, 8 draws, GPU).
2. Pipeline column for b1 reduction/matmul rows; A5 flip at n>=5.
3. dgrad non-determinism affected-task count (bit-level, <=0.18% of budget).
4. L1/95 dtype error; membership stride variant; split-K across output/spatial axes.
5. Package repack owed when a submission reopens; s51 covers §4.5-§4.5i only (declared).
6. Parked: 24h-E1 repeat, CTA-edge bisection, bellatrix same-arch control (peer silence continues).

## Honest read of the lane
The lane has shifted from "map the atlas" to "certify one benchmark's verdict is reference-conditional".
That is a narrow, defensible result with a validated computed column. The risk is that the remaining work is
all small diagnostics on the same 23 rows (internal attractor), while the map's 168 diagnostic rows and the
performance half of KernelBench (kernel speed vs torch.compile) sit untouched.
