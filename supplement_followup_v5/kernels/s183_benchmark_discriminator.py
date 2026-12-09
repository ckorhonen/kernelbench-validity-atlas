#!/usr/bin/env python
"""s183_benchmark_discriminator.py — the benchmark-mode / deterministic-algorithm discriminator (the s181 debt).

PREREG (frozen before execution; commit precedes the run; do not edit after the first cell is written).

Question. s180/s181/s182 eliminated draw, seed order, construction order, allocation alignment, workspace pressure
and protocol replay as the cause of the October->December per-task dispatch flip (8 FLIP rows: recorded rho 0.91-3.28,
today per-element rho 0.000-0.064 at identical flags, seed, task and venv; driver 580.159.03, cuDNN 92400 and torch
2.14.1+cu130 unchanged since 2026-10-21). The remaining candidate named in the diary is cuDNN dispatch *mode* state.
This run manipulates that axis directly on the same 10 tasks.

Population: the s181 population, re-derived by the same frozen rule from results/s180_gate_count_summary.json joined
to results/s105c_map_join.csv (8 FLIP = s180 rho<0.10, recorded rho>=0.9, frac 0; 2 CTRL = s180 rho>1.0, frac>0,
recorded rho>=1.0; smallest n_total). Anchors are reused from /tmp/s181_anchors (seed 1234, fp64, offset-independent,
same protocol as s181) — declared, so no anchor is recomputed.

Arms per task, FRESH PROCESS each (cuDNN caches per shape in-process): b0 (benchmark off, deterministic off — the
s180/s181 baseline), b1 (benchmark ON: one warm call runs cuDNN's exhaustive search, measured call uses the selected
plan), b0d (benchmark off, deterministic ON), b0r (b0 repeated in a separate process = the process band). 40 cells.

Frozen scoring (written before any number):
  R1 REPRODUCTION: b0 rho_pe within 5% of s181's off0 on >=8/10 => harness reproduces; otherwise INSTRUMENT_FAILURE,
     reported as such.
  B1 BENCHMARK: per task, spread = max/min over {b0,b1} rho_pe (min floored 1e-6); MOVES if spread>1.5 or the 1e-4
     verdict differs. >=2 moving => BENCHMARK_KEYED; 0 => BENCHMARK_INERT; 1 => AMBIGUOUS. Per class separately.
  D1 DETERMINISTIC: identical clause over {b0,b0d} => DETERMINISTIC_KEYED / INERT / AMBIGUOUS.
  P1 PROCESS BAND: spread over {b0,b0r}; if any task exceeds 1.5 => PROCESS_NONDETERMINISTIC (and then no environment
     attribution is available); otherwise the count carries a measured band.
  R2 OCTOBER RECOVERY: FLIP tasks whose per-element rho under some arm reaches the recorded class (>=0.9). If b1
     recovers >=5/8 and b0 <=2/8 => BENCHMARK_EXPLAINS_FLIP. Also record, per task, whether rho_proxy or rho_pe
     reproduces the recorded number to 1e-9 (the recorded statistic's definition, identified not assumed).

Non-claims: one draw per cell; engine names are top-k observations (s114); weights untouched; population is the 10-row
s181 set, not all 200 tasks; a benchmark-mode result would be a property of the cuDNN heuristic call, not of the kernel.
"""
import csv
import hashlib
import json
import os
import subprocess
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.expanduser("~/kb-lab")
RES = os.path.join(LAB, "results")
S180 = os.path.join(RES, "s180_gate_count_summary.json")
MAP = os.path.join(RES, "s105c_map_join.csv")
S181 = os.path.join(RES, "s181_alignment_controlled_summary.json")
OUT = os.path.join(RES, "s183_benchmark_discriminator.jsonl")
SUM = os.path.join(RES, "s183_benchmark_discriminator_summary.json")
PY = sys.executable
ARM = os.path.join(HERE, "s183_arm.py")
ARMS = ["b0", "b1", "b0d", "b0r"]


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
    return sorted(flip, key=lambda r: r["n_total"])[:8], sorted(ctrl, key=lambda r: r["n_total"])[:2]


def main():
    torch.cuda.init()
    t0 = time.time()
    prereg_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    arm_sha = hashlib.sha256(open(ARM, "rb").read()).hexdigest()
    flip, ctrl = select()
    pop = [("FLIP", r) for r in flip] + [("CTRL", r) for r in ctrl]
    s181 = json.load(open(S181))
    a1 = s181["a1_alignment"]
    summary = {"prereg_sha": prereg_sha, "arm_sha": arm_sha, "env": {}, "population": [], "cells": []}
    props = torch.cuda.get_device_properties(0)
    summary["env"] = {"torch": torch.__version__, "cuda": torch.version.cuda,
                      "cudnn": torch.backends.cudnn.version(), "device": props.name,
                      "sm": "%d.%d" % (props.major, props.minor),
                      "driver": subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                               capture_output=True, text=True).stdout.strip()}
    for kind, r in pop:
        pid = int(r["problem_id"])
        summary["population"].append({
            "kind": kind, "problem_id": pid, "op_class": r.get("op_class"), "n_total": r["n_total"],
            "s180_rho_1e-4": r["gates"]["0.0001"]["rho_max"], "s180_frac_1e-4": r["gates"]["0.0001"]["frac"],
            "recorded_rho_1e-4": r.get("s105c_rho_1e-4"),
            "s181_off0_rho_pe": (a1.get(str(pid)) or a1.get(pid) or {}).get("rhos", [None])[0]})
    for kind, r in pop:
        for arm in ARMS:
            subprocess.run([PY, ARM, str(int(r["problem_id"])), arm, OUT], capture_output=True, text=True, timeout=900)
    rows = [json.loads(l) for l in open(OUT)]
    summary["cells"] = rows
    ok = [x for x in rows if x.get("status") == "ok"]
    summary["n_cells"], summary["n_ok"], summary["n_error"] = len(rows), len(ok), len(rows) - len(ok)
    by = {}
    for x in ok:
        by.setdefault(x["problem_id"], {})[x["arm"]] = x
    pop_by = {int(p["problem_id"]): p for p in summary["population"]}

    def g1(x):
        return x["gates"]["0.0001"]

    def move(a, b):
        ra, rb = g1(a)["rho_pe"], g1(b)["rho_pe"]
        lo = max(min(ra, rb), 1e-6)
        spread = max(ra, rb) / lo
        flipv = (g1(a)["n_over_pe"] > 0) != (g1(b)["n_over_pe"] > 0)
        return {"rho_a": ra, "rho_b": rb, "spread": spread, "verdict_flip": flipv,
                "moves": bool(spread > 1.5 or flipv)}

    # R1
    rep = {}
    for pid, cells in by.items():
        p = pop_by.get(pid)
        if not p or "b0" not in cells or p["s181_off0_rho_pe"] is None:
            continue
        r0 = g1(cells["b0"])["rho_pe"]
        s0 = p["s181_off0_rho_pe"]
        rep[pid] = {"b0_rho_pe": r0, "s181_off0": s0, "rel": (abs(r0 - s0) / s0) if s0 > 0 else None}
    summary["r1_reproduction"] = rep
    summary["r1_pass_n"] = sum(1 for v in rep.values() if v["rel"] is not None and v["rel"] <= 0.05)
    summary["r1_verdict"] = "REPRODUCES" if summary["r1_pass_n"] >= 8 else "INSTRUMENT_FAILURE"
    # B1 / D1
    b1, d1 = {}, {}
    for pid, cells in by.items():
        if "b0" in cells and "b1" in cells:
            b1[pid] = move(cells["b0"], cells["b1"])
            b1[pid]["kind"] = pop_by[pid]["kind"]
        if "b0" in cells and "b0d" in cells:
            d1[pid] = move(cells["b0"], cells["b0d"])
            d1[pid]["kind"] = pop_by[pid]["kind"]
    summary["b1_benchmark"], summary["d1_deterministic"] = b1, d1

    def verdict(tbl):
        mv = sum(1 for v in tbl.values() if v["moves"])
        return ("KEYED" if mv >= 2 else ("INERT" if mv == 0 else "AMBIGUOUS")), mv
    vb, nb = verdict(b1)
    vd, nd = verdict(d1)
    summary["b1_verdict"] = "BENCHMARK_" + vb
    summary["b1_moving_n"] = nb
    summary["d1_verdict"] = "DETERMINISTIC_" + vd
    summary["d1_moving_n"] = nd
    # P1
    p1 = {}
    for pid, cells in by.items():
        if "b0" in cells and "b0r" in cells:
            p1[pid] = move(cells["b0"], cells["b0r"])
            p1[pid]["kind"] = pop_by[pid]["kind"]
    summary["p1_process_band"] = p1
    maxs = max([v["spread"] for v in p1.values()], default=None)
    summary["p1_max_spread"] = maxs
    summary["p1_verdict"] = ("PROCESS_NONDETERMINISTIC" if (maxs or 0) > 1.5 else "PROCESS_STABLE")
    # R2
    rec2 = {}
    for pid, p in pop_by.items():
        cells = by.get(pid, {})
        rec2[pid] = {"kind": p["kind"], "recorded": p["recorded_rho_1e-4"],
                     "arms": {a: {"rho_pe": g1(c)["rho_pe"], "rho_proxy": g1(c)["rho_proxy"],
                                  "engine": c.get("engine_candidates")} for a, c in cells.items()},
                     "recovers_class": {a: g1(c)["rho_pe"] >= 0.9 for a, c in cells.items()},
                     "definition_match": {a: {"pe": bool(abs(g1(c)["rho_pe"] - p["recorded_rho_1e-4"]) /
                                                       max(p["recorded_rho_1e-4"], 1e-12) < 1e-9),
                                              "proxy": bool(abs(g1(c)["rho_proxy"] - p["recorded_rho_1e-4"]) /
                                                            max(p["recorded_rho_1e-4"], 1e-12) < 1e-9)}
                                          for a, c in cells.items()}}
    summary["r2_october_recovery"] = rec2
    flip_ids = [pid for pid, p in pop_by.items() if p["kind"] == "FLIP"]
    for a in ARMS:
        summary["r2_%s_recovered_flip" % a] = sum(1 for pid in flip_ids
                                                  if g1(by.get(pid, {}).get(a, {"gates": {"0.0001": {"rho_pe": 0}}}))["rho_pe"] >= 0.9)
    summary["r2_verdict"] = ("BENCHMARK_EXPLAINS_FLIP"
                             if summary["r2_b1_recovered_flip"] >= 5 and summary["r2_b0_recovered_flip"] <= 2
                             else "NO_SINGLE_MODE_EXPLAINS")
    summary["wall_s"] = round(time.time() - t0, 1)
    json.dump(summary, open(SUM, "w"), indent=1)
    print("SUMMARY", json.dumps({k: summary[k] for k in ("n_cells", "n_ok", "n_error", "r1_pass_n", "r1_verdict",
                                                          "b1_verdict", "b1_moving_n", "d1_verdict",
                                                          "d1_moving_n", "p1_verdict", "p1_max_spread",
                                                          "r2_b0_recovered_flip", "r2_b1_recovered_flip",
                                                          "r2_b0d_recovered_flip", "r2_verdict", "wall_s")}))


if __name__ == "__main__":
    main()
