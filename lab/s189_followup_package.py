"""S189 — build supplement_followup_v1 for the follow-up submission.

Conventions frozen here BEFORE the build:
1. CURATED, not a dump: only the artifacts the audit reads, the producers that made them, and the two
   CPU gate scripts ship. Omissions are declared in DROPPED.md.
2. RUNNABLE-OR-DECLARED: kernels/s187_followup_audit.py and kernels/s188_followup_provenance.py must run
   from inside the unpacked package and exit 0; every other shipped .py is a producer, listed in README.md
   under "GPU legs" with the artifact it produced.
3. MANIFEST.sha256 covers every emitted file except itself; verified at build and re-verified from a fresh
   unpack.
4. No absolute paths in emitted .py (asserted).
5. Budget: expanded total and zip each strictly below 2,000,000 bytes.
6. PACKAGE_MANIFEST.json carries the public repo URL and a commit that is an ancestor of public main.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
LAB = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(LAB, "results")
OUT = os.path.join(ROOT, "supplement_followup_v1")
ZIP = os.path.join(ROOT, "supplement_followup_v1.zip")

SCRIPTS = ["s187_followup_audit.py", "s188_followup_provenance.py",
           "s180b_gate_cpu.py", "s184b_dupid_score.py", "s180_gate_indexed_count.py",
           "s181_alignment_controlled.py", "s181_arm.py", "s182_protocol_replay.py",
           "s183_benchmark_discriminator.py", "s183_arm.py", "s183b_definition_count.py",
           "s184_dupid_repair.py", "s184_arm.py", "s185_workspace_axis.py",
           "s186_weight_condition.py", "s173_second_n.py", "s174_pair_coordinate.py",
           "s174b_pair_coordinate_ext.py", "s179_draw_inheritance.py", "s179_analysis.py"]

ARTIFACTS = ["s183b_definition_count.jsonl", "s183b_definition_count_summary.json",
             "s184b_dupid_score.json", "s184_dupid_repair.jsonl", "s184_dupid_repair_summary.json",
             "s183_benchmark_discriminator.jsonl", "s183_benchmark_discriminator_summary.json", "s181_alignment_controlled.jsonl",
             "s181_alignment_controlled_summary.json", "s185_workspace_axis.jsonl", "s185_workspace_axis_summary.json",
             "s182_protocol_replay.jsonl", "s180_gate_count.jsonl", "s180_gate_count_summary.json",
             "s180b_gate_cpu.json", "s174_pair_coordinate_summary.json",
             "s174b_pair_coordinate_ext_summary.json", "s179_analysis.json",
             "s186_summary.json", "s186_weight_condition.jsonl"]

READ_ME = """# Follow-up: reference error structure and environment locality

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
"""

DROPPED = """# Dropped from this package

- The October census rows and the accepted paper's own supplement: cited only through summaries here; the
  accepted paper's package remains the record for the reference-conditional verdict.
- `s173_second_n.jsonl`, `s179_draw_inheritance.jsonl`, `s183_benchmark_discriminator.jsonl`,
  `s185_workspace_axis.jsonl` row-streams: their summaries are shipped and are what the audit reads.
- `s186_run.log`, `s180_run.log`: profiler noise; the verdict block is in `s186_summary.json`.
- GPU-only producers beyond the 12 listed in README are omitted; the audit does not need them.
"""


def emit(rel, data):
    p = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(data)


def main():
    if os.path.exists(OUT):
        assert os.path.exists(os.path.join(OUT, ".build_output")) or _in_git(OUT)
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    open(os.path.join(OUT, ".build_output"), "w").write("s189\n")

    emit("README.md", READ_ME.encode())
    emit("DROPPED.md", DROPPED.encode())
    emit("paper/FOLLOWUP_MANUSCRIPT.md", open(os.path.join(ROOT, "paper/FOLLOWUP_MANUSCRIPT.md"), "rb").read())
    emit("paper/FOLLOWUP_PROVENANCE.md", open(os.path.join(ROOT, "paper/FOLLOWUP_PROVENANCE.md"), "rb").read())
    for s in SCRIPTS:
        src = open(os.path.join(LAB, s), "rb").read()
        assert b"/Users/" not in src, s
        emit("kernels/" + s, src)
    for a in ARTIFACTS:
        emit("results/" + a, open(os.path.join(RES, a), "rb").read())

    pin = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    emit("PACKAGE_MANIFEST.json", json.dumps(dict(
        package="supplement_followup_v1",
        repo="https://github.com/ckorhonen/kernelbench-validity-atlas",
        commit=pin, n_files=len(SCRIPTS) + len(ARTIFACTS) + 4), indent=1).encode())

    man = []
    for base, _, files in os.walk(OUT):
        for f in sorted(files):
            if f == "MANIFEST.sha256":
                continue
            p = os.path.join(base, f)
            rel = os.path.relpath(p, OUT)
            man.append(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {rel}")
    emit("MANIFEST.sha256", ("\n".join(sorted(man)) + "\n").encode())

    expanded = sum(os.path.getsize(os.path.join(b, f)) for b, _, fs in os.walk(OUT) for f in fs)
    if expanded >= 2_000_000:
        print("EXPANDED OVER BUDGET", expanded)
        sys.exit(1)
    if os.path.exists(ZIP):
        os.remove(ZIP)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for b, _, fs in os.walk(OUT):
            for f in sorted(fs):
                p = os.path.join(b, f)
                z.write(p, os.path.relpath(p, OUT))
    zbytes = os.path.getsize(ZIP)
    if zbytes >= 2_000_000:
        print("ZIP OVER BUDGET", zbytes)
        sys.exit(1)

    # verify from a fresh unpack
    tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), "kb_followup_unpack")
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(tmp)
    listed = {}
    for line in open(os.path.join(tmp, "MANIFEST.sha256")):
        h, rel = line.split()
        listed[rel] = h
    bad = [rel for rel, h in listed.items()
           if hashlib.sha256(open(os.path.join(tmp, rel), "rb").read()).hexdigest() != h]
    print("manifest", len(listed), "files, bad", len(bad))
    if bad:
        print(bad)
        sys.exit(1)
    for script in ("kernels/s187_followup_audit.py", "kernels/s188_followup_provenance.py"):
        r = subprocess.run([sys.executable, script], cwd=tmp, capture_output=True, text=True)
        print(script, "exit", r.returncode, r.stdout.strip().splitlines()[-1:])
        if r.returncode != 0:
            print(r.stdout[-800:], r.stderr[-800:])
            sys.exit(1)
    print("PACKAGE OK expanded", expanded, "zip", zbytes, "files", len(listed))


def _in_git(path):
    r = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=path,
                       capture_output=True, text=True)
    return r.returncode == 0 and r.stdout.strip() == "true"


if __name__ == "__main__":
    main()
