# ATLAS_A49 — duplicate-id repair and the workspace-ceiling axis (s184/s184b/s185)

Date: 2026-12-06 (tick opened 22:52 EST / 03:52Z 12-07). Preregs committed pre-run at de5d7f1
(`lab/s184_arm.py`, `lab/s184_dupid_repair.py`, `lab/s185_workspace_axis.py`).

## 1. The 53-cell population was 51 distinct tasks with two duplicated cells (s184/s184b)

The defect declared in s183/s183b is now measured rather than asserted. s183b's committed row stream contains
TWO ok rows for problem_id 74 and two for 79, each pair identical in rho_pe to <1e-12 and in n_over_pe exactly
(74: 3.2247916867561637 twice, 17,664,490 twice; 79: 3.1065382097912924 twice, 8,100,384 twice). The arm
resolved `sorted(glob("level*/<pid>_*.py"))[0]`, i.e. the level1 file, so the level2 population rows were
measured against their level1 twins.

Re-measured with a level-aware key and per-key anchors (fp64, seed 1234):

| key | task | n_total | rho_pe 1e-4 | frac | n_over | verdict |
|---|---|---|---|---|---|---|
| L2/74 | ConvTranspose3d_LeakyReLU_Multiply_LeakyReLU_Max | 8,388,608 | 2.785280 | 1.4462e-3 | 12,132 | exceeds |
| L2/79 | Conv3d_Multiply_InstanceNorm_Clamp_Multiply_Max | 1,612,800 | 17.696029 | 0.23666 | 381,691 | exceeds |
| L1/74 | conv_transposed_1D_dilated | 268,460,032 | 3.2247916867561637 | 0.065799 | 17,664,490 | exceeds (tie-out exact) |
| L1/79 | conv_transposed_1D_asymmetric_input_square_kernel | 268,436,480 | 3.1065382097912924 | 0.030176 | 8,100,384 | exceeds (tie-out exact) |

Both level1 twins reproduce their s183b cells exactly (relative difference 0.0), so the key repair did not
disturb the measurement. Both level2 tasks exceed on their own anchors, so the corrected count is
**27 of 51 distinct tasks** (rate 0.5294, Wilson 95% [0.3952, 0.6595]) against the previous "27 of 53 cells".
The headline integer does not move — the two duplicated cells happened to be exceedances — but the denominator
was wrong by two and the two level2 composites are now measured, not inherited. Engine candidates: L2/74 four
conv engines; L2/79 none (composite whose top-1 is an elementwise kernel, declared).

Scoring defect recorded, not repaired in place: s184's frozen c1/c2 dictionaries keyed by the short tag instead
of (level, problem_id), so the two L2 cells collapsed onto one key and the duplicate clause compared across
processes. s184b (`lab/s184b_dupid_score.py`, declared post-hoc, CPU, no new measurement) recomputes the scoring
from the committed artifacts with the corrected keying; the frozen s184 summary is left untouched.

## 2. The workspace-ceiling axis is inert (s185)

s183 left the per-task October dispatch flip unattributed after draw, seed order, construction order, allocator
alignment, deterministic mode and process repeat were all measured-inert. The last plausible cuDNN heuristic input
was workspace/free-memory. PyTorch 2.14.1 exposes no workspace-limit API (checked: no `CUDNN_WORKSPACE_LIMIT`
token in `libtorch_cuda.so`), so the manipulation is the free-memory ceiling visible to the plan query: a dummy
allocated after model and inputs, sized to leave ~8 GiB and ~2 GiB free.

24/24 cells ok (8 FLIP rows x 3 arms, fresh process each, 120.0 s). Manipulation verified: measured free memory
7.85-7.87 GiB and 1.77-1.79 GiB on 8/8 rows for each arm (baseline 18.9-19.3 GiB). Result: **0/8 engine changes,
0/8 verdict flips, rho_pe spread exactly 1.000 on every row** — bit-identical values across baseline, 8 GiB and
2 GiB ceilings. Frozen verdict WORKSPACE_INERT; no kill clause fired.

## 3. Reading and scope

The count survives the repair, and the workspace axis is closed. With one arch (GB10, sm_120) and one venv, the
remaining explanation for eight conv/convT shapes dispatching TF32 in October and fp32 today is environment-level
cuDNN dispatch (build or driver heuristic state) — not reachable by any local manipulation now measured. That is
the collaboration ask: peers' process-repeat behaviour on their own 1e-4 failing tasks plus CUPTI counters.

Non-claims: two level2 cells, one draw each; the level2 tasks are composites (ConvTranspose3d+LeakyReLU+...,
Conv3d+InstanceNorm+...), so the reference call is not a single conv; the workspace ceiling manipulates the
free-memory query, not a `cudnnSetLimit` call; 8 rows, level1 only, one draw.
