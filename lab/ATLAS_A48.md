# ATLAS_A48 — the mode axis is narrow: benchmark mode flips exactly one verdict, deterministic mode and process repeat are inert, and no arm recovers October's dispatch

Session 2026-12-06 23:26Z -> (s183, s183b). Prereg commits: 93ab094 (both parents + arm frozen before any cell),
d727a27 (amendment A1, mechanical, after all 40 leg-A cells died at the environment record — the `%d.%d` format
string was given one argument; values unchanged, no cell had produced a number).

## What was asked

The s181 debt: after alignment (10/10 bit-identical), workspace (6/6 inert), seed order, construction order and
protocol replay were eliminated, the only remaining candidate for the October->December per-task dispatch flip was
cuDNN *mode* state. This run manipulates that axis on the same 10 tasks, with the environment fingerprint recorded.

Environment at measurement (unchanged since the 2026-10-21 record): torch 2.14.1+cu130, CUDA 13.0, cuDNN 92400,
driver 580.159.03, NVIDIA GB10 reporting compute capability 12.1. So the binary stack is the same as the one that
produced the recorded map; the difference is not a version bump.

## s183 — 40/40 cells, 164.8 s

Population re-derived by the s181 rule (8 FLIP + 2 CTRL). Arms per task, fresh process each: b0 (benchmark off,
deterministic off — the s180/s181 baseline), b1 (benchmark on, one warm call to run cuDNN's exhaustive search, then
the measured call), b0d (deterministic on), b0r (b0 repeated in a separate process).

- R1 REPRODUCES: b0 is bit-identical to s181's off0 on 9/10 tasks (relative difference 0.0; task 52 is rho 0.0 so the
  ratio is undefined). The harness and the anchors are sound.
- P1 PROCESS_STABLE: b0 vs b0r spread 1.000 on 10/10, zero verdict flips. A fresh process reproduces the previous
  fresh process exactly, so the per-task value is a stable property of the binary, not of process state.
- D1 DETERMINISTIC_INERT: 0/10 moving; deterministic=True changes no engine candidate and no rho.
- B1 BENCHMARK_AMBIGUOUS by the frozen clause (1 moving task, bar was >=2), and the one moving task is decisive in
  kind: task 54 (conv, 244.0M elements, CTRL) goes 4.655214 -> 0.004114 under benchmark mode, a 1125x move and a
  fail->pass verdict flip, with the engine changing to `implicit_convolveNd_sgemm<float,3,128,5,5,3,3,3,1,...>` — an
  fp32 SIMT realization. On the other nine tasks benchmark mode is bit-identical to the default heuristic.
- R2 NO_SINGLE_MODE_EXPLAINS: no arm recovers the recorded class on any FLIP row (0/8 for b0, b1, b0d and b0r). The
  eight FLIP rows stay at 0.000-0.064 in every configuration, against recorded 0.906-3.277.

## The definition finding (instrument)

The same run measures both statistics s71 wrote under one name. On the two CTRL rows the recorded numbers (1.9345,
1.9398) sit on the aggregate-proxy scale — this run's proxy values are 1.8711 / 1.8592 (3.4% / 4.2% apart, the gap
being the s71 construction protocol, which s182 reproduced bit-exactly) — while the per-element statistic is
4.6552 / 4.7693, i.e. 2.4x the recorded number. So the recorded map is on the aggregate statistic, s180 compared its
per-element statistic against it, and the "27/53 vs 55/55" headline is definition-mixed. This does not overturn the
flip finding (the FLIP rows are far below the recorded value under *both* statistics), but it means the count needs to
be reported as a pair, which s183b does.

## s183b — the definition-matched 53-row repeat: 27/53 reproduces exactly, on both statistics

Population: the s180 summary's 53 ok rows, by rule, no reselection; anchors computed fp64 at seed 1234 into
/tmp/s183_anchors; arm b0, one fresh process per row. 53/53 ok. Wall 1973.5 s, dominated by fp64 anchors for the
1.6e9-element rows (the arm cells themselves are ~5 s each).

- R1 REPRODUCES: every row with a positive s180 value reproduces it within 5% (46/46; seven rows have s180 rho 0.0
  and are excluded from the ratio). P1 PROCESS_STABLE: spread median 1.000, max 1.035, zero rows moving >1.5x, zero
  verdict flips. So the 27/53 count is a two-process measurement with a measured band of <=3.5%, not a single-process
  artifact.
- D1 DEFINITION_ROBUST: per-element exceed 27 cells, aggregate-proxy exceed 26 cells, difference 1 (task 81 exceeds
  per-element only). The s180 headline survives the definition question — which is the outcome that had to be
  established, because the recorded map is on the aggregate statistic (see above) and s180 measured per-element.
- D0 IDENTIFICATION: 0/53 rows match the recorded number to 1e-9 under either statistic, because the recorded map was
  produced under s71's construction protocol (seed 0 twice) and this run uses the s180/s181 protocol (seed 1234). The
  definition is established by scale instead: proxy values on the CTRL rows (1.65-2.2) bracket the recorded 1.94-2.2
  within a few percent, while per-element values are 2.4x larger; combined with s182's bit-exact proxy reproduction
  under the s71 protocol, the recorded statistic is the aggregate proxy.

## Defects recorded, not repaired

D1 (mechanical, repaired): leg A's environment record used a two-spec format string with one argument and killed all
40 cells at 4.7 s each; amended under A1 before any number existed. D2 (not repaired, sixth occurrence of the class):
the population contains duplicate problem_ids 74 and 79 — level1/74 `conv_transposed_1D_dilated` vs level2/74
`ConvTranspose3d_LeakyReLU_Multiply_LeakyReLU_Max`, and level1/79 vs level2/79 `Conv3d_Multiply_InstanceNorm_...` — and
this harness keys anchors and task files by problem_id, so the two level2 cells were measured against their level1
twins. Both twins exceed, so the count is unchanged at 27 cells, but it is 25 distinct tasks of 51 distinct tasks plus
two duplicated cells; the level2 values are invalid and are declared as such. D3 (declared): leg B's wall clock was
1973.5 s because the anchors were recomputed rather than cached; /tmp/s183_anchors now holds them.

## Reading

The dispatch flip is not mode-keyed, not deterministic-keyed and not process-state-keyed: with the same binary, same
driver and same cuDNN build as the October record, eight conv/convT shapes that dispatched TF32 then dispatch fp32
now, reproducibly. What remains is the heuristic's own decision over shape inputs, which is stable per binary but
differs from the October record for those shapes — i.e. the reference's realization is not portable across
environments even at fixed versions, and the accepted paper's reference-conditional claim is stronger than stated:
the verdict is conditional on the *process*, not only on the implementation.

Benchmark mode is a real but narrow axis: it can move a verdict (1/10 here, on the largest conv), so any reported
1e-4 verdict must declare the mode. Deterministic mode is inert on this population.

## Non-claims

One draw per cell; ten tasks, not 200; engine names are top-k profiler observations; the b1 arm's search is cuDNN's,
so its selection is not controlled, only observed; the mode result is a property of the heuristic call, not of a kernel.

## Status correction (s184/s184b, 2026-12-06)

The 53-cell population was 51 distinct tasks with two duplicated cells (level2/74 and level2/79 were measured against
their level1 twins because the arm keyed by problem_id and resolved level1 first). Re-measured with per-key anchors,
both level2 tasks independently exceed at 1e-4 (L2/74 rho 2.785280 frac 1.4462e-3 n_over 12,132; L2/79 rho 17.696029
frac .23666 n_over 381,691), so the corrected statement is **27 of 51 distinct tasks** (Wilson 95% [.3952,.6595]).
The integer is unchanged; the denominator is not. See ATLAS_A49.md.

