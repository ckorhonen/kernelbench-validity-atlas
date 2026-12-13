#!/usr/bin/env python3
"""s220 provenance generator: hard-fail on any missing cited artifact."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

CITED = [
    "results/s219b_evaluator_exact_summary.json",
    "results/s219b_evaluator_exact.jsonl",
    "results/s219b_analysis.json",
    "results/s219_floor_direction.json",
    "lab/s219_prereg.md",
    "lab/s219b_prereg.md",
    "lab/s219b_amendment_v1.md",
    "lab/s219_floor_direction.py",
    "lab/s219b_evaluator_exact.py",
    "lab/s219b_analysis.py",
    "lab/s220_floor_audit.py",
    "results/s71_full_audit.jsonl",
    "paper/ATLAS_S219B.md",
    "results/s231_joint_mask_summary.json",
    "results/s231_joint_mask.jsonl",
    "results/s231_rows",
    "lab/s231_prereg.md",
    "lab/s231_joint_mask.py",
    "lab/s231_analysis.py",
    "paper/ATLAS_S231.md",
    "results/s232_interval_column.json",
    "lab/s232_prereg.md",
    "lab/s232_interval_column.py",
    "paper/ATLAS_S232.md",
    "results/s235_composition_residual.json",
    "lab/s235_prereg.md",
    "lab/s235_composition_residual.py",
    "lab/s235_k2_check.py",
    "paper/ATLAS_S235.md",
    "results/s240_allclose_symmetry.json",
    "lab/s240_prereg.md",
    "lab/s240_allclose_symmetry.py",
]


def resolve(rel):
    # rel is repo-relative (lab/..., results/..., paper/...); the package remaps lab->kernels
    bases = (REPO, HERE, os.path.join(REPO, "lab"), os.path.join(HERE, "kernels"),
             os.path.join(os.path.dirname(HERE), "kernels"), os.path.join(os.path.dirname(HERE), "results"))
    tail = rel.split("/", 1)[1] if "/" in rel else rel
    for base in bases:
        for cand in (os.path.join(base, rel), os.path.join(base, tail)):
            if os.path.exists(cand) or os.path.exists(cand + ".gz"):
                return cand
    return None


found = 0
missing = []
for rel in CITED:
    p = resolve(rel)
    if p:
        found += 1
    else:
        missing.append(rel)

print(f"cited {len(CITED)} found {found} missing {len(missing)}")
if missing:
    for m in missing:
        print("  MISSING:", m)
    sys.exit(1)
print("s220 provenance: OK")
