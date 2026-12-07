# Follow-up: reference error structure and environment locality

This package ships the artifacts behind the follow-up manuscript (`paper/FOLLOWUP_MANUSCRIPT.md`) and the
audit that regenerates every number in it. It is curated: see DROPPED.md for what is not here and why.

## One-command check
From the unpacked package root:

    python3 kernels/s187_followup_audit.py

It exits 0 only if all 21 checks pass, each of which regenerates a cited number from `results/` and asserts
the manuscript cites it. `python3 kernels/s188_followup_provenance.py` regenerates the provenance table.

## CPU legs
- `kernels/s187_followup_audit.py` — the manuscript audit (21/21 at build).
- `kernels/s188_followup_provenance.py` — provenance table.
- `kernels/s180b_gate_cpu.py`, `kernels/s184b_dupid_score.py` — CPU scoring from committed rows (run from the
  repository tree; they read `lab/results/`).

## GPU legs (shipped as producers; each artifact is in results/)
- `s173_second_n.py` -> s173_summary.json (batch-invariance control)
- `s174_pair_coordinate.py`, `s174b_pair_coordinate_ext.py` -> pair-coordinate rows (inheritance)
- `s179_draw_inheritance.py`, `s179_analysis.py` -> draw-stable inheritance
- `s180_gate_indexed_count.py` -> gate-indexed count
- `s181_alignment_controlled.py`, `s181_arm.py` -> alignment / workspace-pressure axes
- `s182_protocol_replay.py` -> protocol replay
- `s183_benchmark_discriminator.py`, `s183_arm.py`, `s183b_definition_count.py` -> mode axis and count
- `s184_dupid_repair.py`, `s184_arm.py` -> duplicate-id repair
- `s185_workspace_axis.py` -> workspace ceiling
- `s186_weight_condition.py` -> weight-condition ladder and two-term fits

Environment: torch 2.14.1+cu130, CUDA 13.0, cuDNN 92400, driver 580.159.03, NVIDIA GB10, sm 12.1.
