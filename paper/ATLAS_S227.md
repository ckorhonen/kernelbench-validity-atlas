# ATLAS_S227 — pre-warm and allocator-state controls on the draw-unstable cells: both null, and the draw is a pure function of the seed

Prereg: `lab/s227_prewarm_control.py` docstring, commit f1d1eec before execution. Artifacts:
`lab/results/s227_prewarm.jsonl` (110 lines), `s227_prewarm_summary.json`, `s227_analyze2.py`, `s227_k3.py`.
GPU leg on spark, 144 fresh processes, 0 subprocess failures. No service touched.

## Verdict (frozen rule)

RESIDUAL_SURVIVES_CONTROLS. W_A = 1.582 (R-C1ps211), W_B = 1.582, W_C = 1.582 — the pre-warm arm and the
allocator-order arm reproduce ARM_A's spread exactly, not merely within noise. So neither warming the layout path
nor fixing allocation order owns the draw spread. The ~10.6x residual inside one compute instance stays unmodelled
and moves to the workspace-size sweep the reflection planned.

## The stronger result this tick: the draw is seed-deterministic

- Cross-arm check: for every (cell, seed) present in more than one arm, the rho values are IDENTICAL to the last
  printed digit (max diff 0.0 across the 48 fully present A rows and all shared B/C seeds).
- Tie-out K3: s227 ARM_A's 48 rows equal s226's 48 rows exactly, seed by seed, across all three cells (max diff 0.0).
  So two separate 144-process runs, a day-part apart in the same session, reproduce the same 16-point rho ladder per
  cell. The spread is not run-to-run noise in the ordinary sense; it is a deterministic function of the seed.

This forces a correction to s226's reading. s226's K3 established that a same-seed repeat in a second fresh process
is bit-identical, and s226 concluded the spread was "dispatch-path/run-order noise at fixed inputs". With the
s227 tie-out that conclusion overstates: the path is reproducible, so the variation is carried by the seed — i.e.
by the random input tensor — not by process or launch state. Reading (A) "the reference is run-dependent" survives
in the narrow sense that rho varies with the draw; it does not survive as "dispatch is unstable".

## Consequence for the census column

If rho is a deterministic function of the input draw, then the within-instance interval is an INPUT-SAMPLING
interval, not a dispatch interval. That reframes the frontier: the 16.8x span inside one dgrad instance (s224) is
a statement about how far the reference's arithmetic error can move across input tensors of the same shape, which
is a well-posed quantity and is measurable by design (many inputs, fixed shape) rather than by redraw. It also
means the s226 draw interval 1.23-1.58x is a lower bound on input-driven variation, since 16 seeds sample a small
corner of the input distribution.

## Instrument defects (recorded, not repaired)

D8 (new, serious): the child prints one `ROWJSON` line, and the line is being truncated/interleaved under the
parent's pipe — 6 of 110 lines are unparseable, and the tail of each corrupted line shows a SECOND row's JSON
appended mid-record. 144 children all exited 0, so no draw was lost; the file simply lost 6 rows. Cause not
identified this tick (single `print` per child, `capture_output` on the parent side). Consequence: the summary's
per-arm n is wrong for arms B/C (B R-C1ps211 n=7, C R-C1s210 n=4, C R-C1ps211 n=2), and the C arm's 1.068 spread
at n=2 is meaningless. The verdict does not depend on it — W_B and W_C are identical to W_A on the rows that did
parse, and the A arm (the control) is complete at 16/16/16.

D9 (carried from s226, now discharged): the compute-filtered argmax key ran on all 104 parseable rows and returned
the same cutlass s1688fprop instance in every one — compute_engine_stable True in all 9 cells. s226's
plumbing-argmax artifact does not recur under the corrected key.

## Non-claims

3 cells, one arch, one flag config, one torch build; timing not claimed; only rho stability is. The seed-determinism
statement covers seeds 4321-4336 in one family; nothing is claimed about other seed families or other shapes.

## Next

(1) LEAD: input-sampling sweep — fixed shape, N=48 seeds drawn from a declared wider family, measure the rho
distribution; if the distribution's spread is much larger than 1.58x, the census column ships as an input-sampling
interval and the dgrad 16.8x span gets a sampling explanation candidate. Prereg first, CPU-side analysis on the
committed rows plus one GPU leg. (2) Fix D8 (write rows to a file from the child, or one row per line without
pipe buffering) before the next multi-arm run. (3) joint-mask pass for the floor (still unrun). (4) reseed T1/T3
(27th deferral). (5) standing list unchanged. CTA-edge/bt parked.
