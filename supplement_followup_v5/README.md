# Follow-up v5: reference error structure, dispatch-keyed gate statement, instance-addressable column

This package ships the artifacts behind `paper/FOLLOWUP_MANUSCRIPT_v5.md` and the audit that regenerates
every number in it. It is curated: see DROPPED.md for what is not here and why.

## One-command check
From the unpacked package root:

    python3 kernels/s215_foldin_audit_v5.py

It exits 0 only if all 45 checks pass, each of which recomputes a cited number from `results/` and asserts
the manuscript cites it. `python3 kernels/s216_v5_provenance.py` regenerates the provenance table.

## Entry points
- `kernels/s215_foldin_audit_v5.py` — the manuscript audit (45/45 at build).
- `kernels/s216_v5_provenance.py` — provenance table.
- `kernels/kb_probe.py` — regenerates one task's certificate from the committed row-streams.
- `kernels/kb_draw.py` — input-draw and chunked fp64 anchor helper imported by the producers.
- `kernels/s180b_gate_cpu.py`, `kernels/s192_review_verify.py`, `kernels/s194_log_refit.py`,
  `kernels/s194b_deep_floor.py`, `kernels/s200_f4_floor_check.py` — CPU analyses of committed rows.

## GPU legs (shipped as producers; each artifact is in results/)
- `s191_level_identity.py`, `s193_level_census.py` -> identity manifest and the 55-row re-census.
- `s183b_definition_count.py`, `s184_dupid_repair.py` -> the level-1 and repaired level-2 cells.
- `s186_weight_condition.py` -> parameter-scale ladders and the two-term fits.
- `s174_pair_coordinate.py`, `s174b_pair_coordinate_ext.py`, `s179_draw_inheritance.py`,
  `s179_analysis.py` -> inheritance rows and their analysis.
- `s183_benchmark_discriminator.py` -> benchmark-mode axis.
- `s199_orientation_census.py` -> the 55-row statistic-operand orientation census.
- `s210_matched_k_mechanism.py`, `s211_second_shape_replication.py`, `s212_engine_instrument.py`,
  `s214_instance_share.py` -> the dispatch-keyed gate statement and the instance-addressable column.

Environment: torch 2.14.1+cu130, CUDA 13.0, cuDNN 92400, driver 580.159.03, NVIDIA GB10, sm 12.1.
