# ATLAS_A47 — the alignment-controlled count: allocation alignment and workspace pressure are INERT, and the s180 flip is per-task, not protocol- or allocator-keyed

Date: 2026-12-06 ~20:3xZ. Prereg: lab/s181_alignment_controlled.py + lab/s181_arm.py, commit 617306b frozen
pre-run (amendment A1 mechanical, commit after 30 error cells, scoring unchanged, v0 kept as
results/s181_v0_alignment.jsonl). s182 is a declared post-hoc extension (lab/s182_protocol_replay.py).

## What was measured

s180 found that 26 of 53 previously-exceeding tasks are clean on a fresh process (rho_max 0.0-0.064,
fp32-accurate) while 27 stay TF32-scale (1.29-6.39). The conjecture under test was that the reference's
dispatch is a function of ALLOCATION ALIGNMENT, which would make the unrefereeable population an allocator
artifact. Population by rule from the s180 summary joined to the s105c map: 8 FLIP rows (s180 rho<0.10,
recorded rho>=0.9, s180 frac 0) and 2 CTRL rows (s180 rho>1, frac>0) — the controls carry the test's power,
because if misalignment installs an fp32 path a TF32-exceeding control should go clean at offset != 0.

Arms, one FRESH PROCESS per cell (torch caches the cuDNN algo per shape, so in-process arms cannot see
alignment): input data_ptr mod 16 B = 0/4/8/12 (element offsets 0/1/2/3 into a fresh 512B-aligned buffer,
weights untouched), plus a workspace arm holding a dummy of ~50% of free device memory across the call.

## Result

46/46 cells ok, 210.5 s, no errors. Pointer manipulation verified: recorded mod16 = 0/4/8/12 as declared.

- **A1 ALIGNMENT_INERT.** All ten tasks give the same rho_max at all four offsets to every printed digit
  (spread 1.000; e.g. task 47 0.002016 / 0.002016 / 0.002016 / 0.002016; CTRL 54 4.655214 at all four).
  Zero verdict flips, zero engine-candidate changes (a2_engine_varies 0). FLIP rows stay clean at every
  offset, CTRL rows stay TF32-scale at every offset: misalignment neither creates nor destroys the TF32 path
  on this population.
- **M1 WORKSPACE_INERT.** mem arm vs off0 identical on 6/6 cells (4.7693/4.7693 and 4.6552/4.6552 for the
  controls, 0.0016/0.0016 etc. for the flips). Free-memory pressure does not move the dispatch either.
- **R1 REPRODUCES.** off0 reproduces s180 within 5% on 9/10 rows (the tenth is task 52 at rho 0.0, where the
  relative test is undefined). The harness is stable; this is not instrument noise.
- **s182 (declared post-hoc) — the recorded values are per-task reproducible, not globally drifted.** Replaying
  s71's exact construction sequence (seed 0 -> get_init_inputs -> get_inputs -> seed 0 -> Model, reference as
  the first CUDA op) on 4 FLIP + 1 CTRL row, and reporting BOTH statistics: CTRL 54 reproduces its recorded
  global proxy bit-exactly (measured 1.9345441561522443 vs recorded 1.9345441561522443), while the four FLIP
  rows land at 0.0021/0.0251/0.0597/0.0327 (per-element) and 0.0020/0.0238/0.0559/0.0310 (proxy) against
  recorded 2.086/1.660/3.277/0.906. So the flip is neither seed order nor construction order: the same task,
  same inputs, same flags, same first-call position now dispatches fp32 where the October run dispatched TF32.

## Reading

The s180 flip is a per-task dispatch realization that is stable within this stack (all fresh processes agree)
and drifted for some tasks between the October recording and today. Alignment and free memory are ruled out by
manipulation, not by argument. The venv is unchanged (torch/version.py and pyvenv.cfg both dated Oct 16, torch
2.14.1+cu130, cuDNN 92400), so the surviving candidate is environment-level cuDNN dispatch (driver/build state
or a heuristic input not covered by the two arms). That is the next tick's discriminator, and it is cheap: the
same 10 tasks under an explicit `torch.backends.cudnn.benchmark` toggle and a driver-version record.

## Non-claims

One draw per cell; engine names are top-k observations (the CTRL rows' candidates are empty because the top
kernel is an elementwise copy, so their arithmetic class is established by rho, not by label); weights were
held at allocator alignment; the population is the 55-row exceeding set, not all 200 tasks; s181 measured
verdicts, not rates, so a boundary row's draw-conditional status is untouched.

## Debts

(1) the benchmark-mode / driver discriminator above; (2) a cross-process repeat of the full 53-row count so
27/53 itself carries a process band; (3) reseed-protocol replication on T1/T3 (now six ticks); (4) the
scaling/spatial follow-up as ONE paper.
