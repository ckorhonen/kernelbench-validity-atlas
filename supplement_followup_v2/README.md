# Follow-up v2: reference error census at correct task identity

This package ships the artifacts behind `paper/FOLLOWUP_MANUSCRIPT_V2.md` and the audit that regenerates
every number in it. It is curated: see DROPPED.md for what is not here and why.

## One-command check
From the unpacked package root:

    python3 kernels/s195_census_audit.py

It exits 0 only if all 21 checks pass, each of which recomputes a cited number from `results/` and asserts
the manuscript cites it. `python3 kernels/s196_followup_provenance.py` regenerates the provenance table.

## Entry points
- `kernels/s195_census_audit.py` — the manuscript audit (21/21 at build).
- `kernels/s196_followup_provenance.py` — provenance table.
- `kernels/kb_probe.py` — regenerates one task's certificate from the committed row-streams.
- `kernels/kb_draw.py` — input-draw and chunked fp64 anchor helper imported by the producers.
- `kernels/s180b_gate_cpu.py`, `kernels/s192_review_verify.py`, `kernels/s194_log_refit.py`,
  `kernels/s194b_deep_floor.py` — CPU analyses of committed rows.

## GPU legs (shipped as producers; each artifact is in results/)
- `s191_level_identity.py`, `s193_level_census.py` -> identity manifest and the 55-row re-census.
- `s183b_definition_count.py`, `s184_dupid_repair.py` -> the level-1 and repaired level-2 cells.
- `s186_weight_condition.py` -> parameter-scale ladders and the two-term fits.
- `s174_pair_coordinate.py`, `s174b_pair_coordinate_ext.py`, `s179_draw_inheritance.py`,
  `s179_analysis.py` -> inheritance rows and their analysis.
- `s183_benchmark_discriminator.py` -> benchmark-mode axis.

Environment: torch 2.14.1+cu130, CUDA 13.0, cuDNN 92400, driver 580.159.03, NVIDIA GB10, sm 12.1.
