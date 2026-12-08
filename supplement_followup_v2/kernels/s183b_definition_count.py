#!/usr/bin/env python
"""s183b_definition_count.py — definition-matched 53-row repeat: is the s180 "27/53" measured on the same statistic
as the recorded "55/55", and does it carry a process band?

PREREG (frozen before execution; commit precedes the run; do not edit after the first cell is written).

Question. s180 reported 27/53 tasks exceeding a 1e-4 gate on a fresh process against 55/55 recorded on the s105 draw.
Two instrument facts surfaced afterwards: (a) s71's producer wrote TWO different rho statistics under one name —
per-element d/(g+g|R|) for elementwise/small paths and the aggregate max|A-R|/(g+g*max|R|) for the chunked path
(line 93 vs line 111 of s71_full_audit.py), and s182 reproduced CTRL 54's recorded 1.9345441561522443 only via the
aggregate statistic; (b) s180 measured the per-element statistic. So the 27-vs-55 comparison may be definition-mixed.
This run measures both statistics on the same 53 rows in a fresh process, identifies per row which statistic the
recorded number reproduces (exact match, not assumption), and repeats s180's per-element measurement to give the count
a process band.

Population: the s180 summary's ok rows (53), by rule, no reselection. Anchors: fp64 model output, seed 1234, computed
once per task in the parent into /tmp/s183_anchors (same protocol as s174/s180/s181); arm b0 (benchmark off,
deterministic off — the s180 configuration), one fresh process per task.

Frozen scoring (written before any number):
  D0 DEFINITION IDENTIFICATION: per row, |rho_stat - recorded|/recorded < 1e-9 for pe or proxy. Reported as counts;
     rows matching neither are labelled UNIDENTIFIED (dispatch changed, so neither statistic can reproduce October).
  D1 DEFINITION-SENSITIVITY: n_pe and n_proxy exceeding at 1e-4 over the 53. If |n_proxy - n_pe| > 5 =>
     DEFINITION_SENSITIVE (the headline must be reported as a pair, not one count); <=5 => DEFINITION_ROBUST.
  P1 PROCESS BAND: per row, spread = max/min of (s180 rho, this run's rho_pe) floored at 1e-6. Median and max
     reported; count of rows with spread > 1.5. If > 2 rows move by >1.5 => the count is process-unstable and is
     reported with that band, not as a fixed number.
  R1 REPRODUCTION: this run's rho_pe within 5% of s180's on >= 40/53 => harness reproduces; else INSTRUMENT_FAILURE.

Non-claims: one fresh process per row; the s180 rows came from a process whose exact state is unrecoverable, so P1 is
a two-process band, not a variance estimate; the recorded number's definition is identified only on rows whose
dispatch is unchanged.
"""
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
OUT = os.path.join(RES, "s183b_definition_count.jsonl")
SUM = os.path.join(RES, "s183b_definition_count_summary.json")
ANCHOR_DIR = "/tmp/s183_anchors"
PY = sys.executable
ARM = os.path.join(HERE, "s183_arm.py")
KB = os.path.expanduser("~/kernelbench/KernelBench/KernelBench")


def find_task(pid):
    hits = sorted(glob.glob(os.path.join(KB, "level*", "%d_*.py" % pid)))
    return hits[0] if hits else None


def load_task(path):
    name = "kb_" + os.path.basename(path).replace(".py", "-").replace("-", "_")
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


def main():
    torch.cuda.init()
    t0 = time.time()
    prereg_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    arm_sha = hashlib.sha256(open(ARM, "rb").read()).hexdigest()
    s = json.load(open(S180))
    pop = [r for r in s["rows"] if r.get("status") == "ok"]
    os.makedirs(ANCHOR_DIR, exist_ok=True)
    summary = {"prereg_sha": prereg_sha, "arm_sha": arm_sha, "population_n": len(pop), "anchors": {}, "cells": []}
    for r in pop:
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
        summary["anchors"][pid] = int(np.load(ap, mmap_mode="r").shape[0])
        print("anchor", pid, summary["anchors"][pid], flush=True)
    env = dict(os.environ)
    env["S183_ANCHOR_DIR"] = ANCHOR_DIR
    for r in pop:
        subprocess.run([PY, ARM, str(int(r["problem_id"])), "b0", OUT], capture_output=True, text=True,
                       timeout=1200, env=env)
    rows = [json.loads(l) for l in open(OUT)]
    summary["cells"] = rows
    ok = [x for x in rows if x.get("status") == "ok"]
    summary["n_cells"], summary["n_ok"], summary["n_error"] = len(rows), len(ok), len(rows) - len(ok)
    s180 = {int(r["problem_id"]): r for r in pop}
    pe_ex, px_ex, ident, band = [], [], {}, {}
    for x in ok:
        pid = x["problem_id"]
        g = x["gates"]["0.0001"]
        rec = float(s180[pid]["s105c_rho_1e-4"])
        if g["n_over_pe"] > 0:
            pe_ex.append(pid)
        if g["rho_proxy"] > 1.0:
            px_ex.append(pid)
        ident[pid] = {"recorded": rec, "rho_pe": g["rho_pe"], "rho_proxy": g["rho_proxy"],
                      "pe_match": abs(g["rho_pe"] - rec) / max(rec, 1e-12) < 1e-9,
                      "proxy_match": abs(g["rho_proxy"] - rec) / max(rec, 1e-12) < 1e-9,
                      "s180_rho": s180[pid]["gates"]["0.0001"]["rho_max"]}
        r_old = s180[pid]["gates"]["0.0001"]["rho_max"]
        lo = max(min(r_old, g["rho_pe"]), 1e-6)
        band[pid] = {"s180": r_old, "now": g["rho_pe"], "spread": max(r_old, g["rho_pe"]) / lo,
                     "verdict_flip": (s180[pid]["gates"]["0.0001"]["n_over"] > 0) != (g["n_over_pe"] > 0)}
    summary["d0_identification"] = ident
    summary["d0_pe_match_n"] = sum(1 for v in ident.values() if v["pe_match"])
    summary["d0_proxy_match_n"] = sum(1 for v in ident.values() if v["proxy_match"])
    summary["d0_unidentified_n"] = sum(1 for v in ident.values() if not (v["pe_match"] or v["proxy_match"]))
    summary["d1_n_pe_exceed"] = len(pe_ex)
    summary["d1_n_proxy_exceed"] = len(px_ex)
    summary["d1_pe_ids"], summary["d1_proxy_ids"] = pe_ex, px_ex
    summary["d1_verdict"] = ("DEFINITION_SENSITIVE" if abs(len(px_ex) - len(pe_ex)) > 5 else "DEFINITION_ROBUST")
    summary["p1_process_band"] = band
    sp = sorted(v["spread"] for v in band.values())
    summary["p1_spread_median"] = sp[len(sp) // 2] if sp else None
    summary["p1_spread_max"] = sp[-1] if sp else None
    summary["p1_n_move_1p5"] = sum(1 for v in band.values() if v["spread"] > 1.5)
    summary["p1_n_verdict_flip"] = sum(1 for v in band.values() if v["verdict_flip"])
    summary["p1_verdict"] = ("PROCESS_UNSTABLE" if summary["p1_n_move_1p5"] > 2 else "PROCESS_STABLE")
    rel = [abs(v["now"] - v["s180"]) / v["s180"] for v in band.values() if v["s180"] > 0]
    summary["r1_reproduce_n"] = sum(1 for x in rel if x <= 0.05)
    summary["r1_verdict"] = "REPRODUCES" if summary["r1_reproduce_n"] >= 40 else "INSTRUMENT_FAILURE"
    summary["wall_s"] = round(time.time() - t0, 1)
    json.dump(summary, open(SUM, "w"), indent=1)
    print("SUMMARY", json.dumps({k: summary[k] for k in ("population_n", "n_ok", "n_error", "d0_pe_match_n",
                                                          "d0_proxy_match_n", "d0_unidentified_n",
                                                          "d1_n_pe_exceed", "d1_n_proxy_exceed", "d1_verdict",
                                                          "p1_spread_median", "p1_spread_max", "p1_n_move_1p5",
                                                          "p1_n_verdict_flip", "p1_verdict", "r1_reproduce_n",
                                                          "r1_verdict", "wall_s")}))


if __name__ == "__main__":
    main()
