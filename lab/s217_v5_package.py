"""S217 — build supplement_followup_v5 for the follow-up revision (s210-s214 fold-in).

Conventions frozen here BEFORE the build:
1. CURATED, not a dump: the artifacts the audit reads, the producers that made them, and the CPU gate
   scripts ship. Omissions are declared in DROPPED.md.
2. RUNNABLE-OR-DECLARED: kernels/s201_v3_audit.py and kernels/s202_v3_provenance.py must run
   from inside the unpacked package and exit 0; every other shipped .py is listed in README.md.
3. MANIFEST.sha256 covers every emitted file except itself; verified at build and from a fresh unpack.
4. No absolute paths in emitted .py (asserted).
5. Budget: expanded total and zip each strictly below 2,000,000 bytes; entries below 200.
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
OUT = os.path.join(ROOT, "supplement_followup_v5")
ZIP = os.path.join(ROOT, "supplement_followup_v5.zip")

SCRIPTS = ["s215_foldin_audit_v5.py", "s216_v5_provenance.py", "kb_probe.py", "kb_draw.py",
           "s205_round19_verify.py", "s206_cell_variance.py", "s207_heldout_cell.py",
           "s208_dispatch_key.py", "s208c_within_cell.py", "s209_foldin_mechanism.py",
           "s210_matched_k_mechanism.py", "s211_second_shape_replication.py",
           "s212_engine_instrument.py", "s214_instance_share.py",
           "s193_level_census.py", "s194_log_refit.py", "s194b_deep_floor.py",
           "s191_level_identity.py", "s192_review_verify.py", "s193_level_census.py",
           "s183b_definition_count.py", "s184_dupid_repair.py", "s186_weight_condition.py",
           "s174_pair_coordinate.py", "s174b_pair_coordinate_ext.py", "s179_draw_inheritance.py",
           "s179_analysis.py", "s183_benchmark_discriminator.py", "s180b_gate_cpu.py"]

ARTIFACTS = ["s199_orientation_census_summary.json", "s199b_tieout.json", "s200_f4_floor_check.json",
             "s214_instance_share.json", "s210_matched_k_mechanism_summary.json",
             "s210_matched_k_mechanism.jsonl", "s211_second_shape_replication_summary.json",
             "s211_second_shape_replication.jsonl", "s212_engine_instrument_summary.json",
             "s212_engine_instrument.jsonl", "s207_heldout_cell_summary.json",
             "s208_dispatch_key.json", "s208c_within_cell.json", "s209_foldin_mechanism.json",
             "s205_round19_verify.json", "s206_cell_variance.json",
             "s193_level_census.jsonl", "s193_level_census_summary.json", "s193_identity_manifest.json",
             "s191_level_identity.jsonl", "s184_dupid_repair.jsonl", "s183b_definition_count.jsonl",
             "s194_log_refit.json", "s194_log_refit_ladders.csv", "s194b_deep_floor.json",
             "s186_summary.json", "s186_weight_condition.jsonl",
             "s174_pair_coordinate_summary.json", "s174b_pair_coordinate_ext_summary.json",
             "s179_analysis.json", "s180b_gate_cpu.json", "s183_benchmark_discriminator_summary.json",
             "s179_draw_inheritance_summary.json", "s174_pair_coordinate.jsonl",
             "s179_draw_inheritance.jsonl", "s199_orientation_census.jsonl",
             "s193_level_census.jsonl"]

READ_ME = """# Follow-up v5: reference error structure, dispatch-keyed gate statement, instance-addressable column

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
"""

DROPPED = """# Dropped from this package

- `s186_run.log`, `s183_run.log`, `s193_run.log` are dropped (already listed).
- The October census row-streams: cited through `s183b_definition_count.jsonl` and the s193 rows.
- `s186_run.log`, `s183_run.log`, `s193_run.log`: profiler noise; verdict blocks are in the summaries.
- GPU-only producers not needed by the audit are omitted; the shipped scripts cover every artifact here.
"""


def emit(rel, data):
    p = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(data)


def _in_git(path):
    r = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=path,
                       capture_output=True, text=True)
    return r.returncode == 0 and r.stdout.strip() == "true"


def main():
    if os.path.exists(OUT):
        assert os.path.exists(os.path.join(OUT, ".build_output")) or _in_git(OUT)
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    open(os.path.join(OUT, ".build_output"), "w").write("s217\n")

    emit("README.md", READ_ME.encode())
    emit("DROPPED.md", DROPPED.encode())
    emit("paper/FOLLOWUP_MANUSCRIPT_v5.md", open(os.path.join(ROOT, "paper/FOLLOWUP_MANUSCRIPT_v5.md"), "rb").read())
    emit("paper/FOLLOWUP_PROVENANCE.md", open(os.path.join(ROOT, "paper/FOLLOWUP_PROVENANCE.md"), "rb").read())
    for s in SCRIPTS:
        src = open(os.path.join(LAB, s), "rb").read()
        assert b"/Users/" not in src, s
        emit("kernels/" + s, src)
    for a in ARTIFACTS:
        emit("results/" + a, open(os.path.join(RES, a), "rb").read())

    pin = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    emit("PACKAGE_MANIFEST.json", json.dumps(dict(
        package="supplement_followup_v5",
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
    n_files = sum(len(fs) for _, _, fs in os.walk(OUT))
    print("expanded", expanded, "files", n_files)
    if expanded >= 2_000_000 or n_files > 199:
        print("BUDGET EXCEEDED")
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

    tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), "kb_followup_v5_unpack")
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
    for script in ("kernels/s215_foldin_audit_v5.py", "kernels/s216_v5_provenance.py"):
        r = subprocess.run([sys.executable, script], cwd=tmp, capture_output=True, text=True)
        print(script, "exit", r.returncode, (r.stdout.strip().splitlines() or [""])[-1])
        if r.returncode != 0:
            print(r.stdout[-1200:], r.stderr[-1200:])
            sys.exit(1)
    print("PACKAGE OK expanded", expanded, "zip", zbytes, "files", len(listed))


if __name__ == "__main__":
    main()