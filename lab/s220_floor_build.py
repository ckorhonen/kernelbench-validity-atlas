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
IN_PACKAGE = os.path.exists(os.path.join(OUT, "MANIFEST.sha256")) and os.path.basename(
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
    ("lab/results/s219b_evaluator_exact_summary.json", "results/s219b_evaluator_exact_summary.json"),
    ("lab/results/s219b_analysis.json", "results/s219b_analysis.json"),
    ("lab/results/s219_floor_direction.json", "results/s219_floor_direction.json"),
    ("lab/results/s71_full_audit.jsonl", "results/s71_full_audit.jsonl"),
    ("lab/results/s219b_evaluator_exact.jsonl", "results/s219b_evaluator_exact.jsonl"),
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
        return verify(os.path.dirname(os.path.abspath(__file__)))

    if os.path.exists(OUT):
        if IN_GIT or os.path.exists(os.path.join(OUT, MARKER)):
            shutil.rmtree(OUT)
        else:
            print(f"refusing to delete {OUT}: not a git work tree and no {MARKER}")
            sys.exit(1)

    os.makedirs(OUT)
    open(os.path.join(OUT, MARKER), "w").write("s220 floor package build\n")

    missing = []
    for src_rel, dst_rel in FILES:
        src = os.path.join(REPO, src_rel)
        if not os.path.exists(src):
            missing.append(src_rel)
            continue
        dst = os.path.join(OUT, dst_rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
    if missing:
        print("MISSING:", missing)
        sys.exit(1)

    # gzip the large row stream
    jl = os.path.join(OUT, "results/s219b_evaluator_exact.jsonl")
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
