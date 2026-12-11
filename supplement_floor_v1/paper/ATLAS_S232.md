# ATLAS_S232 — the per-task interval column, packaged

Lane: realization-conditioned atlas. Prereg `lab/s232_prereg.md` @ 20f1d1e, frozen before the script was written.
Artifacts: `lab/results/s232_interval_column.json` (17 rows + residual block, verdict COLUMN_PACKAGEABLE, 22/22 checks);
audit extension in `lab/s220_floor_audit.py` (39 checks, exit 0); provenance `lab/s220_floor_provenance.py` (20/20);
floor package `supplement_floor_v1` (49 files, verified from a fresh unpack, build-from-inside green). CPU only.

## What ships

A per-task interval column over the 17 s229 conv-transpose/gemm composite tasks, carrying for each: the census rho, the
measured draw interval [min,max] over 12 declared draws, its width, a family effect where s230 measured it, a
log-log magnitude slope where measured, the single compute-kernel instance observed, and either a null or a named
exclusion reason. Two tasks carry a declared exclusion (L2/93, L?/58 — F4 saturation cells at rho exactly 0.0 under
clamp/LogSumExp saturation, s229 effect a / D12), so their interval is F1-only and the reason is printed in the row.
Five tasks never exceed the gate in any draw and are flagged `below_gate_all_draws`.

The residual block states, as recomputed numbers rather than prose: census span 16.825x, sampling reaches 0.3798 of
it, unexplained >= 10.436x, with the four failed magnitude keys named (engine class s75b, geometry s85/s86,
depth+extent s225, dispatch/allocator state s226/s227). No magnitude law is claimed — this is s229's recorded decision.

## The packaging was where the defects were

Three defects were caught only by running the package from inside a fresh unpack, which is why that step is now part
of the build rather than an afterthought: the build's path resolver mapped `lab/results/x` to `results/x` but fell
through for `results/x` entries; a source that exists only as `.gz` matched the resolver and then failed the plain
`os.path.exists` check, reporting MISSING for a file that was present; and the in-package `verify()` pointed at
`kernels/` instead of the package root, and the in-package build wrote a nested `supplement_floor_v1/` inside the
package. All three are fixed and the build-from-inside run is now a green gate.

## Audit debt D14 discharged

The floor audit previously covered §3.1/§3.3/§3.4 but not §3.2's s231 sentences. It now RECOMPUTES them: Jaccard_BA_R
median 0.997313, range 0.699686–0.999481, frac_BA_and_R median 0.998652, residue 0.002461 of 615,135,849 failing
elements, 24 vacuous candidate sets, 11 finite tasks, and it checks that the "Set identity is unverifiable rather than
asserted" correction is present and that no set-identity overclaim survives. A whitespace-normalising match was needed
because the manuscript wraps the sentence across a newline — a plain substring test failed on a correct document.

## Non-claims

17 conv-transpose composite tasks, one flag configuration, one arch, one torch build. The interval is a draw
distribution, not a confidence interval over shapes. The scale term is measured on two tasks only. The residual is a
bound, not an explanation. Timing is not claimed anywhere in the column.
