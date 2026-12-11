# ATLAS_S229 — the dgrad discriminating test: fixed-family sampling reaches 6.4x of a 16.8x span

Prereg: docstring of `lab/s229_dgrad_sampling.py`, commit 18263e5, frozen before execution. Artifacts:
`results/s229_dgrad_sampling.jsonl` (204 rows), `results/s229_dgrad_sampling_summary.json`,
`results/s229_rows/` (per-cell files, s228 D8 convention). GPU on spark from `~/kb-lab`, 204 fresh processes,
no service touched.

## Question

s224 grouped 17 census rows under one dispatch instance (`sm80_xmma_dgrad_implicit_gemm_indexed_*`) spanning
rho 18.20 -> 1.08 (16.8x). s225 removed depth and extent (both coefficients span zero, 6.2% residual reduction
against a 20% bar). s226/s227 showed a 1.23-1.58x within-cell spread that is seed-deterministic, and s228
measured that a declared input family moves rho by 5.59x at a fixed synthetic cell. The untested question: does
input sampling account for the census span on the real composite tasks?

## Design (frozen)

17 tasks from `results/s225_depth_extent.json`, each addressed by exact filename against the local mirror
(`lab/tasks/{level1,level2}`), exact-name resolution only. Per task 6 seeds x 2 declared families
(F1 gaussian N(0,1); F4 correlated, N(0,1) then 3x3 box blur) = 12 cells, 204 total, one fresh process each.
Weights fixed at seed 1234 exactly as the census; only the declared input tensors are replaced, so shapes are
the tasks' own. Flags as s193/s226/s228 (cudnn tf32 on, matmul tf32 off, benchmark/deterministic off). rho =
per-element max |a0 - a_fp64| / (1e-4 + 1e-4|a_fp64|), element-chunked (s73b lesson).

## Result

204/204 cells written, 0 failures, 0 identity mismatches. 192 finite rho. K1 (fp32 repeat bit-identical)
38/38. One compute instance per task in 17/17 tasks — the instance is stable across draws and families.

Frozen rule fired **PARTIAL**: S_max = 6.389 (task L?/68, a gemm, median rho 0.065), median task spread
2.888, against a census span of 16.825. Sampling therefore reaches 6.4/16.8 = 38% of the census span; at least
10.4x is not reachable by fixed-family input sampling.

Per-task spreads (descending): 68 6.39, 26 4.22, 16 3.42, 5 3.35, 15 3.31, 2 3.20, 20 3.07, L1/79 3.00,
74 2.89, 73 2.86, 81 2.64, 77 1.67, 79 1.46, 34 1.34, 58 1.27, 93 1.21, 3 1.18. Family effect: F1 median rho
3.937 (n=102), F4 median 1.507 (n=90) — the correlated family sits 2.6x lower, replicating s228's F4 direction
on real tasks.

## Two declared effects

**Saturation under F4.** Tasks L?/58 (LogSumExp/HardSwish/Clamp) and L2/93 (Add/Min/GELU) return rho exactly
0.0 with max_dev exactly 0.0 on all 12 F4 cells: the blurred inputs drive outputs into the clamp/saturation
regime where fp32 and fp64 agree bit-exactly. This is a task property, not a harness fault; those cells are
excluded from the finite-rho count, and their F1 cells are normal (93: 2.85-3.46).

**fp64 anchor repeat is not bit-identical on this population.** K2 measured 0.263 (10/38 sampled cells). The
fp32 repeat K1 is 1.0, so the measured draw is deterministic; cuDNN's fp64 dgrad path is not bit-reproducible
across two calls in the same process on these composite tasks. Declared as a diagnostic, not a kill — the
census's own K2 was required only on one small task.

## Reading

This is the honest answer to the question I set, and it is narrower than the hope. Fixed-family sampling does
not collapse the dgrad span. Combined with s225 (depth, extent null) and s226/s227 (dispatch/allocator null),
the residual is structural: after depth, extent, dispatch state and input family are all removed, >=10.4x
remains inside one dispatch instance. Three magnitude keys have now failed (engine class s75b, geometry s85/s86,
depth+extent s225) and one is partial (sampling, this tick). The census column consequence: per-task rho ships
as an interval whose floor is sampling-explained and whose residual is declared unexplained — no magnitude law
is claimed.

## Non-claims

17 tasks; one family pair; one arch (GB10 sm_121 report via sm_120 target); one flag configuration; one torch
build. Timing not claimed. F4's blur changes effective scale, so family and scale are not separated here
(s228 D11 carries that debt). Saturation cells are excluded from the finite count, not repaired.
