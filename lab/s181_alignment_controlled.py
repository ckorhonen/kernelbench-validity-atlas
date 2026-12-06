#!/usr/bin/env python
"""s181_alignment_controlled.py — the alignment-controlled count (the s180 discriminating test).

PREREG (frozen before execution; commit precedes the run; do not edit after the first cell is written).

Question. s180 measured 27/53 tasks exceeding at 1e-4 on a fresh process against 55/55 recorded on the s105
draw; the 26 flips were dispatch flips (clean rows fp32-accurate, rho_max 0.0-0.064; exceeding rows
TF32-scale, 1.29-6.39). The conjecture under test (meta-reflection KEI6AIzaPhphwVBv): the reference's dispatch
is a function of ALLOCATION ALIGNMENT, so the unrefereeable population is an allocator artifact that a declared
alignment would pin. The alternative: alignment is inert and the flip is some other process state (cuDNN plan /
workspace / free-memory heuristic).

Population (rule, not outcome), from results/s180_gate_count_summary.json ok rows joined to the s105c map:
  FLIP : s180 rho_max(1e-4) < 0.10 and recorded s105c rho >= 0.9 and s180 frac(1e-4) == 0 -> 8 smallest by n_total.
  CTRL : s180 rho_max(1e-4) > 1.0 and s180 frac(1e-4) > 0 and recorded rho >= 1.0 -> 2 smallest by n_total.
The controls are the ones that carry the test's power: if misalignment installs an fp32 path, a TF32-exceeding
control should go clean at offset != 0.

Arms (per cell, FRESH PROCESS — torch caches the cuDNN algo per shape, so in-process arms cannot see alignment):
  off0/off1/off2/off3 : every float input rebuilt as a slice of a fresh 512B-aligned buffer at element offset
                        0/1/2/3 => data_ptr mod 16 B = 0/4/8/12. Model weights untouched (declared scope).
  mem                 : off0 plus a dummy uint8 allocation of ~50% of free device memory held across the call
                        (workspace / free-memory axis; 4 FLIP + 2 CTRL cells only).
Seed 1234 (the s174/s180 seed), shipped flags cudnn tf32 on / matmul tf32 off, one draw per cell. Anchor = fp64
model output computed once per task in the parent under the same seed and saved as .npy; it is offset-independent.

Frozen scoring (written before any number):
  R1 REPRODUCTION: |rho_off0 - rho_s180|/rho_s180 <= 0.05 on >= 8/10 tasks => the harness reproduces s180. KILL K1:
     failing that bar is an INSTRUMENT_FAILURE and is reported as such, not smoothed.
  A1 ALIGNMENT: per task, spread = max(rho_off0..3)/min(rho_off0..3) with min floored at 1e-6, and gate verdict =
     (n_over(1e-4) > 0). A task MOVES if spread > 1.5 or its verdict differs across offsets.
     >= 2 moving tasks => ALIGNMENT_CONTROLLED; 0 => ALIGNMENT_INERT; 1 => AMBIGUOUS. Reported per class
     (FLIP / CTRL) separately, because the two classes ask different questions.
  A2 ENGINE: count tasks whose engine candidate set differs across offsets (observation, not a claim).
  M1 WORKSPACE: mem arm vs off0 on its 6 cells: spread > 1.5 or verdict differs => WORKSPACE_STATE else inert.
  K2 kill on interpretation: if every CTRL cell is TF32 with the same engine name at all four offsets AND its
     rho stays within 1.5x, then the reference's dispatch is alignment-inert on this population and the s180 flip
     must be attributed elsewhere; that is the outcome to report, not a null to bury.

Non-claims: one draw per cell; engine names are top-k observations (s114: sub-dominant engines are invisible);
weights held at allocator alignment; population is the 55-row exceeding set, not all 200 tasks.
"""
import csv
import glob
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.expanduser("~/kb-lab")
RES = os.path.join(LAB, "results")
S180 = os.path.join(RES, "s180_gate_count_summary.json")
MAP = os.path.join(RES, "s105c_map_join.csv")
KB = os.path.expanduser("~/kernelbench/KernelBench/KernelBench")
ANCHOR_DIR = "/tmp/s181_anchors"
OUT = os.path.join(RES, "s181_alignment_controlled.jsonl")
SUM = os.path.join(RES, "s181_alignment_controlled_summary.json")
PY = sys.executable
ARM = os.path.join(HERE, "s181_arm.py")


def find_task(pid):
    hits = sorted(glob.glob(os.path.join(KB, "level*", "%d_*.py" % pid)))
    return hits[0] if hits else None


def load_task(path):
    name = "kb_" + os.path.basename(path).replace(".py", "").replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def first_tensor(o):
    if isinstance(o, torch.Tensor):
        return o
    if isinstance(o, (list, tuple)):
        for v in o:
            t = first_tensor(v)
            if t is not None:
                return t
    return None


def run64(model, inputs):
    model = model.to(device="cuda", dtype=torch.float64).eval()
    with torch.no_grad():
        xs = [x.to("cuda", torch.float64) if isinstance(x, torch.Tensor) and x.is_floating_point()
              else (x.cuda() if isinstance(x, torch.Tensor) else x) for x in inputs]
        return first_tensor(model(*xs))


def select():
    s = json.load(open(S180))
    ok = [r for r in s["rows"] if r.get("status") == "ok"]
    rec = {int(r["problem_id"]): r for r in csv.DictReader(open(MAP))}
    flip, ctrl = [], []
    for r in ok:
        pid = int(r["problem_id"])
        m = rec.get(pid)
        if m is None:
            continue
        g = r["gates"]["0.0001"]
        rho_rec = float(m["rho_strict"])
        if g["rho_max"] < 0.10 and rho_rec >= 0.9 and g["frac"] == 0.0:
            flip.append(r)
        elif g["rho_max"] > 1.0 and g["frac"] > 0.0 and rho_rec >= 1.0:
            ctrl.append(r)
    flip = sorted(flip, key=lambda r: r["n_total"])[:8]
    ctrl = sorted(ctrl, key=lambda r: r["n_total"])[:2]
    return flip, ctrl


def main():
    torch.cuda.init()
    prereg_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    arm_sha = hashlib.sha256(open(ARM, "rb").read()).hexdigest()
    t0 = time.time()
    flip, ctrl = select()
    pop = [("FLIP", r) for r in flip] + [("CTRL", r) for r in ctrl]
    os.makedirs(ANCHOR_DIR, exist_ok=True)
    summary = {"prereg_sha": prereg_sha, "arm_sha": arm_sha, "population": [],
               "anchors": {}, "cells": [], "wall_s": None}
    for kind, r in pop:
        summary["population"].append({"kind": kind, "problem_id": r["problem_id"], "op_class": r.get("op_class"),
                                      "n_total": r["n_total"], "s180_rho_1e-4": r["gates"]["0.0001"]["rho_max"],
                                      "s180_frac_1e-4": r["gates"]["0.0001"]["frac"],
                                      "recorded_rho_1e-4": r.get("s105c_rho_1e-4")})
    # anchors
    for kind, r in pop:
        pid = int(r["problem_id"])
        ap = os.path.join(ANCHOR_DIR, "%d.npy" % pid)
        if not os.path.exists(ap):
            mod = load_task(find_task(pid))
            torch.manual_seed(1234)
            model = mod.Model(*mod.get_init_inputs()).cuda()
            inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in mod.get_inputs()]
            x64 = run64(model, inputs)
            np.save(ap, x64.reshape(-1).cpu().numpy())
            del model, inputs, x64
            torch.cuda.empty_cache()
        summary["anchors"][pid] = {"path": ap, "n": int(np.load(ap, mmap_mode="r").shape[0])}
        print("anchor", kind, pid, summary["anchors"][pid]["n"], flush=True)
    # cells
    plan = []
    for kind, r in pop:
        for off in range(4):
            plan.append((kind, int(r["problem_id"]), "off%d" % off))
    for kind, r in pop[:4] + pop[-2:]:
        plan.append((kind, int(r["problem_id"]), "mem"))
    for kind, pid, arm in plan:
        proc = subprocess.run([PY, ARM, str(pid), arm, OUT], capture_output=True, text=True, timeout=900)
        print(proc.stdout.strip()[:300], proc.stderr.strip()[-200:] if proc.returncode else "", flush=True)
    rows = [json.loads(l) for l in open(OUT)]
    summary["cells"] = rows
    ok = [x for x in rows if x.get("status") == "ok"]
    summary["n_cells"] = len(rows)
    summary["n_ok"] = len(ok)
    summary["n_error"] = len(rows) - len(ok)
    by = {}
    for x in ok:
        by.setdefault(x["problem_id"], {})[x["arm"]] = x
    # R1 reproduction
    rep = {}
    for p in summary["population"]:
        pid = int(p["problem_id"])
        c = by.get(pid, {}).get("off0")
        if not c:
            continue
        r0 = c["gates"]["0.0001"]["rho_max"]
        s0 = p["s180_rho_1e-4"]
        rep[pid] = {"off0_rho": r0, "s180_rho": s0,
                    "rel": (abs(r0 - s0) / s0) if s0 > 0 else None}
    summary["r1_reproduction"] = rep
    n_rep = sum(1 for v in rep.values() if v["rel"] is not None and v["rel"] <= 0.05)
    summary["r1_pass_n"] = n_rep
    summary["r1_bar"] = ">=8/10 within 5%"
    summary["r1_verdict"] = "REPRODUCES" if n_rep >= 8 else "INSTRUMENT_FAILURE"
    # A1 alignment
    a1 = {}
    for p in summary["population"]:
        pid = int(p["problem_id"])
        cells = by.get(pid, {})
        rhos = [cells["off%d" % o]["gates"]["0.0001"]["rho_max"] for o in range(4) if "off%d" % o in cells]
        verd = [cells["off%d" % o]["gates"]["0.0001"]["n_over"] > 0 for o in range(4) if "off%d" % o in cells]
        if len(rhos) < 4:
            continue
        lo = max(min(rhos), 1e-6)
        spread = max(rhos) / lo
        a1[pid] = {"kind": p["kind"], "rhos": rhos, "spread": spread,
                   "verdict_flip": len(set(verd)) > 1,
                   "moves": bool(spread > 1.5 or len(set(verd)) > 1),
                   "engines": [cells["off%d" % o].get("engine_candidates") for o in range(4)]}
    summary["a1_alignment"] = a1
    for k in ("FLIP", "CTRL"):
        mv = [v for v in a1.values() if v["kind"] == k and v["moves"]]
        summary["a1_%s_moving" % k] = len(mv)
        summary["a1_%s_n" % k] = sum(1 for v in a1.values() if v["kind"] == k)
    tot_move = sum(1 for v in a1.values() if v["moves"])
    summary["a1_verdict"] = ("ALIGNMENT_CONTROLLED" if tot_move >= 2 else
                             ("ALIGNMENT_INERT" if tot_move == 0 else "AMBIGUOUS"))
    summary["a2_engine_varies"] = sum(1 for v in a1.values()
                                      if len({json.dumps(e) for e in v["engines"]}) > 1)
    # M1 workspace
    m1 = {}
    for pid, cells in by.items():
        if "mem" in cells and "off0" in cells:
            r0 = cells["off0"]["gates"]["0.0001"]["rho_max"]
            rm = cells["mem"]["gates"]["0.0001"]["rho_max"]
            lo = max(min(r0, rm), 1e-6)
            m1[pid] = {"off0": r0, "mem": rm, "spread": max(r0, rm) / lo,
                       "verdict_flip": (cells["off0"]["gates"]["0.0001"]["n_over"] > 0) !=
                                       (cells["mem"]["gates"]["0.0001"]["n_over"] > 0)}
    summary["m1_workspace"] = m1
    summary["m1_verdict"] = ("WORKSPACE_STATE" if any(v["spread"] > 1.5 or v["verdict_flip"]
                                                     for v in m1.values()) else "WORKSPACE_INERT")
    summary["wall_s"] = round(time.time() - t0, 1)
    json.dump(summary, open(SUM, "w"), indent=1)
    print("SUMMARY", json.dumps({k: summary[k] for k in ("n_cells", "n_ok", "n_error", "r1_pass_n",
                                                          "r1_verdict", "a1_verdict", "a1_FLIP_moving",
                                                          "a1_CTRL_moving", "a2_engine_varies",
                                                          "m1_verdict", "wall_s")}))


if __name__ == "__main__":
    main()
