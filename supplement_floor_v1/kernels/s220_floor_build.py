#!/usr/bin/env python3
"""s220 floor-paper package builder.

Builds supplement_floor_v1/ with the manuscript, provenance, audit + provenance gates, the producers,
preregs and the artifacts the audit reads. Safety: never recursively deletes outside a git work tree or
over a marked build dir; when run from inside the package it verifies MANIFEST.sha256 instead.
"""
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT = os.path.join(REPO, "supplement_floor_v1")
MARKER = ".build_output"

IN_GIT = os.path.isdir(os.path.join(REPO, ".git"))
IN_PACKAGE = os.path.exists(os.path.join(REPO, "MANIFEST.sha256")) and os.path.basename(
    os.path.dirname(os.path.abspath(__file__))) == "kernels"

FILES = [
    ("paper/FLOOR_MANUSCRIPT.md", "paper/FLOOR_MANUSCRIPT.md"),
    ("paper/FLOOR_PROVENANCE.md", "paper/FLOOR_PROVENANCE.md"),
    ("paper/ATLAS_S219B.md", "paper/ATLAS_S219B.md"),
    ("lab/s219_prereg.md", "kernels/s219_prereg.md"),
    ("lab/s219b_prereg.md", "kernels/s219b_prereg.md"),
    ("lab/s219b_amendment_v1.md", "kernels/s219b_amendment_v1.md"),
    ("lab/s219_floor_direction.py", "kernels/s219_floor_direction.py"),
    ("lab/s219b_evaluator_exact.py", "kernels/s219b_evaluator_exact.py"),
    ("lab/s219b_analysis.py", "kernels/s219b_analysis.py"),
    ("lab/s220_floor_audit.py", "kernels/s220_floor_audit.py"),
    ("lab/s220_floor_provenance.py", "kernels/s220_floor_provenance.py"),
    ("lab/s220_floor_build.py", "kernels/s220_floor_build.py"),
    ("lab/results/s219b_evaluator_exact_summary.json", "results/s219b_evaluator_exact_summary.json"),
    ("lab/results/s219b_analysis.json", "results/s219b_analysis.json"),
    ("lab/results/s219_floor_direction.json", "results/s219_floor_direction.json"),
    ("lab/results/s71_full_audit.jsonl", "results/s71_full_audit.jsonl"),
    ("lab/results/s219b_evaluator_exact.jsonl", "results/s219b_evaluator_exact.jsonl"),
    # s231 element-set leg: the audit now regenerates §3.2's numbers from these
    ("lab/results/s231_joint_mask_summary.json", "results/s231_joint_mask_summary.json"),
    ("lab/results/s231_joint_mask.jsonl", "results/s231_joint_mask.jsonl"),
    ("lab/s231_prereg.md", "kernels/s231_prereg.md"),
    ("lab/s231_joint_mask.py", "kernels/s231_joint_mask.py"),
    ("lab/s231_analysis.py", "kernels/s231_analysis.py"),
    ("paper/ATLAS_S231.md", "paper/ATLAS_S231.md"),
    ("paper/ATLAS_S232.md", "paper/ATLAS_S232.md"),
    ("lab/ATLAS_S235.md", "paper/ATLAS_S235.md"),
    # s232/s235 interval-column chain: the audit regenerates §3.6 from these artifacts
    ("lab/results/s232_interval_column.json", "results/s232_interval_column.json"),
    ("lab/results/s235_composition_residual.json", "results/s235_composition_residual.json"),
    ("lab/s232_prereg.md", "kernels/s232_prereg.md"),
    ("lab/s232_interval_column.py", "kernels/s232_interval_column.py"),
    ("lab/s235_prereg.md", "kernels/s235_prereg.md"),
    ("lab/s235_composition_residual.py", "kernels/s235_composition_residual.py"),
    ("lab/s235_k2_check.py", "kernels/s235_k2_check.py"),
    # D20 s240 allclose-symmetry leg: the audit's six recompute checks read this artifact and its producer
    ("lab/results/s240_allclose_symmetry.json", "results/s240_allclose_symmetry.json"),
    ("lab/s240_prereg.md", "kernels/s240_prereg.md"),
    ("lab/s240_allclose_symmetry.py", "kernels/s240_allclose_symmetry.py"),
]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if IN_PACKAGE:
        # Running from inside the package: verify, do not rebuild.
        return verify(REPO)

    if os.path.exists(OUT):
        if IN_GIT or os.path.exists(os.path.join(OUT, MARKER)):
            shutil.rmtree(OUT)
        else:
            print(f"refusing to delete {OUT}: not a git work tree and no {MARKER}")
            sys.exit(1)

    os.makedirs(OUT)
    open(os.path.join(OUT, MARKER), "w").write("s220 floor package build\n")

    missing = []
    # In the package the sources live under kernels/ and results/ (the build lists are repo-relative).
    bases = [REPO]
    if os.path.basename(HERE) == "kernels":
        bases = [os.path.dirname(HERE), HERE]
    for src_rel, dst_rel in FILES:
        src = None
        # repo-relative "lab/x" -> package "kernels/x"; "lab/results/y" -> "results/y"; "results/y" unchanged
        if src_rel.startswith("lab/results/"):
            tail = src_rel[len("lab/"):]
        elif src_rel.startswith("lab/"):
            tail = src_rel[len("lab/"):]
        elif "/" in src_rel:
            tail = src_rel
        else:
            tail = src_rel
        for base in bases:
            for cand in (os.path.join(base, src_rel), os.path.join(base, tail),
                         os.path.join(base, tail) + ".gz"):
                if os.path.exists(cand):
                    src = cand
                    break
            if src:
                break
        if src is None:
            src = os.path.join(REPO, src_rel)
        if src.endswith(".gz") and os.path.exists(src):
            gz_rel = dst_rel + ".gz" if not dst_rel.endswith(".jsonl") else dst_rel[:-6] + ".jsonl.gz"
            dst = os.path.join(OUT, gz_rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            continue
        if not os.path.exists(src):
            missing.append(src_rel)
            continue
        dst = os.path.join(OUT, dst_rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
    if missing:
        print("MISSING:", missing)
        sys.exit(1)

    # s231 per-task mask rows (s228 D8 convention: one file per cell)
    src_rows = os.path.join(REPO, "lab", "results", "s231_rows")
    for cand in (os.path.join(os.path.dirname(HERE), "results", "s231_rows"),
                 os.path.join(HERE, "results", "s231_rows")):
        if not os.path.isdir(src_rows) and os.path.isdir(cand):
            src_rows = cand
    if os.path.isdir(src_rows):
        dst_rows = os.path.join(OUT, "results", "s231_rows")
        os.makedirs(dst_rows, exist_ok=True)
        for n in sorted(os.listdir(src_rows)):
            if n.endswith(".json"):
                shutil.copy2(os.path.join(src_rows, n), os.path.join(dst_rows, n))
    else:
        print("MISSING: lab/results/s231_rows")
        sys.exit(1)

    # gzip the large row stream (already gzipped when built from inside the package)
    jl = os.path.join(OUT, "results/s219b_evaluator_exact.jsonl")
    if os.path.exists(jl):
        with open(jl, "rb") as f, gzip.open(jl + ".gz", "wb") as g:
            g.write(f.read())
        os.remove(jl)

    # manifest
    entries = []
    for root, _, names in os.walk(OUT):
        for n in sorted(names):
            p = os.path.join(root, n)
            rel = os.path.relpath(p, OUT)
            if rel in ("MANIFEST.sha256", "PACKAGE_MANIFEST.json"):
                continue
            entries.append({"path": rel, "sha256": sha(p), "bytes": os.path.getsize(p)})
    entries.sort(key=lambda e: e["path"])
    with open(os.path.join(OUT, "MANIFEST.sha256"), "w") as f:
        for e in entries:
            f.write(f"{e['sha256']}  {e['path']}\n")
    json.dump({"files": entries, "count": len(entries)},
              open(os.path.join(OUT, "PACKAGE_MANIFEST.json"), "w"), indent=1)

    # README
    open(os.path.join(OUT, "README.md"), "w").write(
        "# Supplement — floor paper (s219b)\n\n"
        "Manuscript: paper/FLOOR_MANUSCRIPT.md\n"
        "Audit gate: `python kernels/s220_floor_audit.py` (exit 0 required)\n"
        "Provenance gate: `python kernels/s220_floor_provenance.py` (exit 0 required)\n"
        "The audit resolves results/ relative to the package root; both gates run from inside the unpacked zip.\n")

    print(f"built {OUT}: {len(entries)} files")
    return verify(OUT)


def verify(root):
    man = os.path.join(root, "MANIFEST.sha256")
    bad = 0
    n = 0
    with open(man) as f:
        for line in f:
            want, rel = line.strip().split("  ", 1)
            p = os.path.join(root, rel)
            n += 1
            if not os.path.exists(p) or sha(p) != want:
                bad += 1
                print("  MISMATCH:", rel)
    print(f"manifest {n}/{n - bad} verified")
    for gate in ("kernels/s220_floor_audit.py", "kernels/s220_floor_provenance.py"):
        r = subprocess.run([sys.executable, os.path.join(root, gate)], cwd=root,
                           capture_output=True, text=True)
        print(f"{gate}: exit {r.returncode} :: {r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ''}")
        if r.returncode != 0:
            print(r.stdout[-2000:])
            bad += 1
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
