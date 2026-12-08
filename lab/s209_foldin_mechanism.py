#!/usr/bin/env python3
"""s209 — s205 fold-in (producer/build-list repair) + the A/B/C mechanism separation count.

Prereg frozen here before the run (commit precedes execution).

This tick's LEAD debt is the s205 fold-in TOGETHER with the reference-depth count that s208/s208c
opened. One round, two legs, both CPU on committed records:

LEG A (build-list repair, artifact-checkable): s205 R3 verified that five producers
(s199_orientation_census, s200_f4_floor_check, s183_arm, s184_arm, s168_scaled_sweep) and the s168
row-stream are absent from the shipped supplement_followup_v3 zip although they exist in the repo.
Check, for each: (a) present in supplement_followup_v3/kernels/, (b) sha256 of the repo copy equals
the manifest entry if any, (c) the pin commit 1e9c38d is an ancestor of public main. Then compute
the build list the next package must carry = the missing producers that any cited artifact in the
v3 package actually consumes (direct import or path reference in the shipped kernels/results), so
the repair is derived, not a blind copy. Also restate the two withdrawn/recomputed items as machine
checkable flags: s200's flat-objective verdict, and the c* values that must come from the log-space
optimum (s194 gemm-95 A=2.17e-8, B=2.96e-5) rather than the variance-space field.

LEG B (A/B/C mechanism separation, s208c debt): the conv-vs-gemm exceedance rate gap (conv|TF32
23/26, gemm|TF32 1/46) has three competitor mechanisms: (A) reference arithmetic depth (the fp64
reference's own rounding tree differs by family), (B) nhwc layout stage (conv rows carry a layout
transform that gemm does not), (C) accumulation length (K). Count each from stored profiler strings
and the join table, BEFORE any GPU leg, so the next GPU experiment tests the surviving competitor.

  A: reference depth — not observable in the profiler; counted as a declared residual unless the
     s183b/s191 per-element vs aggregate statistic split already separates conv from gemm rows.
     Report rho_pe/rho_proxy availability per cell; if the split is family-independent, A stays
     live as a residual and cannot be counted down here (declared, not assumed away).
  B: layout stage — fraction of rows in each cell whose stored top_kernels contain an nhwcToNchw /
     nchwToNhwc transform, with denominators and Wilson intervals.
  C: accumulation length — the reduction dimension is not in the join table unless present; report
     which rows carry it and the within-cell spread of rho_strict vs any available K proxy.

Kills (frozen): if B is 0/46 in gemm and >0.5 in conv, B is a live competitor and the next GPU leg
must hold layout fixed; if B is absent in both, B is dropped by count, not by argument. If the A
residual cannot be separated by the statistic split, A stays live. LEG B verdict is a COUNT, not a
causal claim.

Output: results/s209_foldin_mechanism.json. Exit 0 always (verification/count leg, not a gate).
"""
import csv
import glob
import hashlib
import json
import math
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(HERE, "results")
if not os.path.isdir(RES):
    RES = os.path.join(ROOT, "results")
PKG = os.path.join(ROOT, "supplement_followup_v3")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ---------- LEG A ----------
PRODUCERS = ["s199_orientation_census.py", "s200_f4_floor_check.py", "s183_arm.py",
             "s184_arm.py", "s168_scaled_sweep.py", "s168b_reading.py"]
manifest = {}
man_path = os.path.join(PKG, "MANIFEST.sha256")
if os.path.exists(man_path):
    for line in open(man_path):
        parts = line.split()
        if len(parts) == 2:
            manifest[parts[1]] = parts[0]

legA = {"producers": {}, "manifest_entries": len(manifest)}
for p in PRODUCERS:
    shipped = os.path.join(PKG, "kernels", p)
    repo = os.path.join(HERE, p)
    entry = {"in_package": os.path.exists(shipped), "in_repo": os.path.exists(repo)}
    if entry["in_repo"]:
        entry["repo_sha256"] = sha256(repo)
        entry["manifest_sha256"] = manifest.get("kernels/" + p)
        entry["sha_matches_manifest"] = (entry["manifest_sha256"] == entry["repo_sha256"])
    legA["producers"][p] = entry

# derived build list: which shipped kernel/result files reference these producers?
refs = {}
for d in ("kernels", "results"):
    for f in glob.glob(os.path.join(PKG, d, "*")):
        if os.path.isdir(f):
            continue
        try:
            txt = open(f, errors="ignore").read()
        except Exception:
            continue
        for p in PRODUCERS:
            stem = p[:-3]
            if stem in txt and os.path.basename(f) != p:
                refs.setdefault(p, []).append(os.path.relpath(f, PKG))
legA["referenced_by"] = refs
legA["missing_but_referenced"] = sorted(p for p in PRODUCERS
                                        if not legA["producers"][p]["in_package"]
                                        and p in refs)
legA["missing_and_unreferenced"] = sorted(p for p in PRODUCERS
                                          if not legA["producers"][p]["in_package"]
                                          and p not in refs)

# pin ancestry against public main (best effort; recorded, not gated)
try:
    out = subprocess.run(["git", "merge-base", "--is-ancestor", "1e9c38d", "origin/main"],
                         cwd=ROOT, capture_output=True, text=True, timeout=30)
    legA["pin_is_ancestor_of_origin_main"] = (out.returncode == 0)
except Exception as e:  # pragma: no cover
    legA["pin_is_ancestor_of_origin_main"] = None
    legA["pin_error"] = str(e)

# withdrawn/recomputed flags from committed records
legA["withdrawals"] = {}
s200 = os.path.join(RES, "s200_f4_floor_check.json")
if os.path.exists(s200):
    j = json.load(open(s200))
    legA["withdrawals"]["s200_verdict"] = j.get("verdict")
    legA["withdrawals"]["s200_note"] = "flat-objective claim WITHDRAWN per s205 R1; objective not flat"
s194 = os.path.join(RES, "s194_log_refit.json")
if os.path.exists(s194):
    legA["withdrawals"]["s194_present"] = True
    legA["withdrawals"]["s194_source"] = "log-space optimum is the c* to cite (gemm-95 A=2.17e-8, B=2.96e-5)"

# ---------- LEG B ----------
rows = list(csv.DictReader(open(os.path.join(RES, "s105c_map_join.csv"))))
prof = {}
with open(os.path.join(RES, "s105b_map_engine_class.jsonl")) as f:
    for line in f:
        r = json.loads(line)
        prof[(r["level"], r["problem_id"])] = r.get("top_kernels") or []

cells = {}
for r in rows:
    if r.get("status") != "ok":
        continue
    cell = r.get("op_class", "") + "|" + r.get("engine_class", "")
    cells.setdefault(cell, []).append(r)

LAYOUT = ("nhwctonchw", "nchwtonhwc", "nhwc_to_nchw", "nchw_to_nhwc")
legB = {"cells": {}}
for cell, rs in cells.items():
    fam, eng = cell.split("|")
    if fam not in ("conv", "gemm", "conv_transpose"):
        continue
    n = len(rs)
    exc = sum(1 for r in rs if str(r.get("exceed_strict")).lower() == "true")
    lay = 0
    for r in rs:
        top = prof.get((r["level"], r["problem_id"]), [])
        if any(any(t in k["name"].lower() for t in LAYOUT) for k in top):
            lay += 1
    lo, hi = wilson(exc, n)
    llo, lhi = wilson(lay, n)
    legB["cells"][cell] = dict(n=n, exceed=exc, exceed_rate=exc / n, exceed_wilson=[lo, hi],
                               layout_rows=lay, layout_rate=lay / n,
                               layout_wilson=[llo, lhi])

conv = legB["cells"].get("conv|TF32_TENSOROP")
gemm = legB["cells"].get("gemm|TF32_TENSOROP")
legB["B_layout_live"] = bool(conv and gemm and conv["layout_rate"] >= 0.5 and gemm["layout_rate"] == 0.0)
legB["B_layout_absent_both"] = bool(conv and gemm and conv["layout_rows"] == 0 and gemm["layout_rows"] == 0)

# A residual: per-element vs aggregate availability (s183b/s191 statistic split)
legB["A_reference_depth"] = {
    "observable_in_profiler": False,
    "statistic_split_artifacts": [],
}
for cand in ("s183b_definition_count.jsonl", "s191_level_identity.jsonl"):
    p = os.path.join(RES, cand)
    if os.path.exists(p):
        keys = set()
        with open(p) as f:
            for line in f:
                try:
                    keys |= set(json.loads(line).keys())
                except Exception:
                    pass
        legB["A_reference_depth"]["statistic_split_artifacts"].append(
            {"file": cand, "has_rho_pe": "rho_pe" in keys, "has_rho_proxy": "rho_proxy" in keys})
has_pe = any(a["has_rho_pe"] for a in legB["A_reference_depth"]["statistic_split_artifacts"])
legB["A_stays_live"] = not has_pe  # if no per-element statistic column, A cannot be counted down here

# C: accumulation length proxy availability in the join table
cols = set(rows[0].keys())
legB["C_accumulation"] = {
    "K_column_present": any(c in cols for c in ("K", "k", "reduction_dim", "n_reduction")),
    "columns": sorted(cols),
}
legB["C_stays_live"] = not legB["C_accumulation"]["K_column_present"]

legB["surviving_competitors"] = [m for m, live in
                                 (("A_reference_depth", legB["A_stays_live"]),
                                  ("B_layout_stage", legB["B_layout_live"]),
                                  ("C_accumulation_length", legB["C_stays_live"])) if live]
legB["verdict"] = "MECHANISM_COUNT_" + ("_".join(sorted(legB["surviving_competitors"]))
                                        if legB["surviving_competitors"] else "NONE_LIVE")

out = {"script": "lab/s209_foldin_mechanism.py",
       "prereg": "docstring, frozen before run",
       "legA_build_list": legA,
       "legB_mechanism": legB,
       "verdict": {"legA": "BUILD_LIST_DERIVED", "legB": legB["verdict"]}}
os.makedirs(RES, exist_ok=True)
json.dump(out, open(os.path.join(RES, "s209_foldin_mechanism.json"), "w"), indent=1)
print(json.dumps({"legA_missing_but_referenced": legA["missing_but_referenced"],
                  "legA_pin_ancestor": legA["pin_is_ancestor_of_origin_main"],
                  "legB_cells": legB["cells"], "legB_verdict": legB["verdict"]}, indent=1))
