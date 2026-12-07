#!/usr/bin/env python
"""s185_workspace_axis.py — the workspace-ceiling axis on the 8 s183 FLIP rows, the last plausible cuDNN heuristic
input after draw, seed order, construction order, allocator alignment, workspace pressure (50%), deterministic mode
and process repeat were all measured-inert.

PREREG (frozen before any row; commit precedes the run).

Question. s183 found that no arm recovers October's TF32 dispatch on the 8 FLIP rows, and s181 found a ~50%-of-free
dummy held across the call inert on 6 cells. This run applies a STRONGER, verified manipulation of the only
remaining cuDNN input: the free-memory ceiling visible to the workspace query. If plan selection moves under a
2 GiB or 8 GiB ceiling, the per-task flip is workspace-conditional; if it does not, the flip is build-level and
the claim is scoped to the process/environment.

Population (by rule, from the s183 summary): its 8 FLIP rows, all level1. Anchors: the s183b anchors
(/tmp/s183_anchors/<pid>.npy, fp64 seed 1234), copied to /tmp/s184_anchors/L1_<pid>.npy so the same arm script
serves both legs.

Arms, one fresh process per cell: b0 (no dummy), ws8 (dummy sized to leave ~8 GiB free after model+inputs),
ws2 (~2 GiB free). Dummy allocated after model/inputs, released after the measured call.

Frozen scoring (written before any number):
  W0 MANIPULATION APPLIED: per arm, count cells whose recorded free_mem_gb_measured <= ceiling*1.05. If either arm
     fails on >2 of 8 rows => INSTRUMENT_FAILED (no axis claim).
  W1 ENGINE: per row, the engine_candidates list must equal the b0 list from the SAME run (not s183b) for the cell
     to be called unchanged; count rows with any change.
  W2 MAGNITUDE: per row, spread = max/min of rho_pe across the three arms floored at 1e-6, and verdict flips
     against the 1e-4 gate. Report median and max spread.
  VERDICT: WORKSPACE_INERT if 0/8 engine changes and 0/8 verdict flips and max spread <= 1.05;
           WORKSPACE_NARROW if 1-2 rows change engine or verdict;
           WORKSPACE_AXIS if >=3 rows change engine or verdict.

Non-claims: 8 rows, one draw, level1 only; the ceiling manipulates the free-memory query, not a cudnnSetLimit call
(PyTorch 2.14.1 exposes no workspace-limit API; checked: no CUDNN_WORKSPACE_LIMIT string in libtorch_cuda.so).
"""
import glob
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.expanduser("~/kb-lab")
RES = os.path.join(LAB, "results")
S183 = os.path.join(RES, "s183_benchmark_discriminator_summary.json")
OUT = os.path.join(RES, "s185_workspace_axis.jsonl")
SUM = os.path.join(RES, "s185_workspace_axis_summary.json")
ANCHOR_DIR = "/tmp/s184_anchors"
OLD_ANCHORS = "/tmp/s183_anchors"
PY = sys.executable
ARM = os.path.join(HERE, "s184_arm.py")

ARMS = ["b0", "ws8", "ws2"]


def main():
    t0 = time.time()
    prereg_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    arm_sha = hashlib.sha256(open(ARM, "rb").read()).hexdigest()
    os.makedirs(ANCHOR_DIR, exist_ok=True)
    s183 = json.load(open(S183))
    pids = [int(p["problem_id"]) for p in s183["population"] if p["kind"] == "FLIP"]
    summary = {"prereg_sha": prereg_sha, "arm_sha": arm_sha, "pids": pids, "cells": []}
    for pid in pids:
        src = os.path.join(OLD_ANCHORS, "%d.npy" % pid)
        dst = os.path.join(ANCHOR_DIR, "L1_%d.npy" % pid)
        if not os.path.exists(dst):
            if os.path.exists(src):
                shutil.copyfile(src, dst)
            else:
                raise SystemExit("missing anchor %s" % src)
        summary.setdefault("anchors", {})[pid] = int(np.load(dst, mmap_mode="r").shape[0])
    env = dict(os.environ)
    env["S184_ANCHOR_DIR"] = ANCHOR_DIR
    if os.path.exists(OUT):
        os.remove(OUT)
    for pid in pids:
        for arm in ARMS:
            subprocess.run([PY, ARM, "1", str(pid), arm, OUT], capture_output=True, text=True,
                           timeout=1200, env=env)

    rows = [json.loads(l) for l in open(OUT)]
    summary["cells"] = rows
    summary["n_cells"] = len(rows)
    summary["n_ok"] = sum(1 for r in rows if r.get("status") == "ok")
    by = {}
    for r in rows:
        if r.get("status") != "ok":
            continue
        by.setdefault(r["problem_id"], {})[r["arm"]] = r

    w0 = {}
    for arm, ceil in (("ws8", 8 << 30), ("ws2", 2 << 30)):
        n = 0
        for pid in pids:
            c = by.get(pid, {}).get(arm)
            if c and c.get("free_mem_gb_measured") is not None and c["free_mem_gb_measured"] <= ceil / 2**30 * 1.05:
                n += 1
        w0[arm] = n
    summary["w0_applied"] = w0
    summary["w0_verdict"] = "MANIPULATION_APPLIED" if (w0["ws8"] >= 6 and w0["ws2"] >= 6) else "INSTRUMENT_FAILED"

    w1, w2 = {}, {}
    for pid in pids:
        cells = by.get(pid, {})
        if "b0" not in cells:
            continue
        base = cells["b0"].get("engine_candidates") or []
        rec = {}
        for arm in ("ws8", "ws2"):
            c = cells.get(arm)
            if not c:
                rec[arm] = {"status": "missing"}
                continue
            cand = c.get("engine_candidates") or []
            rec[arm] = {"engine_changed": bool(cand != base), "cand": cand,
                        "rho_pe": c["gates"]["0.0001"]["rho_pe"], "frac": c["gates"]["0.0001"]["frac_pe"],
                        "free_gb": c.get("free_mem_gb_measured")}
        rhos = [cells[a]["gates"]["0.0001"]["rho_pe"] for a in ARMS if a in cells]
        lo = max(min(rhos), 1e-6)
        rec["b0_rho"] = cells["b0"]["gates"]["0.0001"]["rho_pe"]
        rec["b0_engine"] = base
        rec["spread"] = max(rhos) / lo if rhos else None
        rec["verdict_flip"] = len({(cells[a]["gates"]["0.0001"]["n_over_pe"] > 0) for a in ARMS if a in cells}) > 1
        w1[pid] = rec
    summary["w1_w2"] = w1
    n_eng = sum(1 for v in w1.values() if v.get("ws8", {}).get("engine_changed") or v.get("ws2", {}).get("engine_changed"))
    n_flip = sum(1 for v in w1.values() if v.get("verdict_flip"))
    spreads = sorted(v["spread"] for v in w1.values() if v.get("spread"))
    summary["w1_engine_changes"] = n_eng
    summary["w2_verdict_flips"] = n_flip
    summary["w2_spread_median"] = spreads[len(spreads) // 2] if spreads else None
    summary["w2_spread_max"] = spreads[-1] if spreads else None
    if summary["w0_verdict"] == "INSTRUMENT_FAILED":
        verdict = "INSTRUMENT_FAILED"
    elif n_eng == 0 and n_flip == 0 and (summary["w2_spread_max"] or 0) <= 1.05:
        verdict = "WORKSPACE_INERT"
    elif n_eng + n_flip <= 2:
        verdict = "WORKSPACE_NARROW"
    else:
        verdict = "WORKSPACE_AXIS"
    summary["verdict"] = verdict
    summary["wall_s"] = round(time.time() - t0, 1)
    json.dump(summary, open(SUM, "w"), indent=1)
    print("SUMMARY", json.dumps({k: summary[k] for k in ("w0_applied", "w0_verdict", "w1_engine_changes",
                                                          "w2_verdict_flips", "w2_spread_median",
                                                          "w2_spread_max", "verdict", "n_ok", "n_cells", "wall_s")}))


if __name__ == "__main__":
    main()
