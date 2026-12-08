#!/usr/bin/env python
"""s191_level_identity.py — re-measure the s181 FLIP population at its CORRECT (level, task) identity.

PREREG (frozen before execution; commit precedes the run; do not edit after the first cell is written).

Defect being repaired (reviewer finding F1 on t1ItAWDKJaID54zW, verified locally this tick at 28/53 rows):
s180/s181/s182/s183/s183b/s184/s185 resolved a task with find_task(pid) = first sorted match under
level*/<pid>_*.py, which is ALWAYS level1 when a level1 twin exists. The October census (s71) iterated
level1 and level2 explicitly and recorded (level, problem_id, name). All eight rows the December work called
"dispatch flips" are census LEVEL 2 rows whose level-1 twins are unrelated tasks (conv/convT -> matmul,
reduction, argmin). So the environment-locality claim compared different tasks.

Population: the s181 population re-derived by its frozen rule (8 FLIP = s180 rho<0.10, recorded rho>=0.9,
frac 0; 2 CTRL = s180 rho>1.0, frac>0), each resolved to its CENSUS identity (level, task file) by exact
name match against the s180 summary's `name` field and the repository listing at rev 423217d.

Design: for each of the 10 tasks, in a FRESH process per cell, load level{lv}/{name} explicitly, seed 1234,
model then inputs then reference call (s71/s183 order), cudnn tf32 on / matmul tf32 off, benchmark and
deterministic off (arm b0). Compare the reference output against a chunked fp64 anchor of the SAME task
(seed 1234, computed by this script, keyed L{lv}_{pid}) and report both statistics s183_arm defines:
rho_pe (per-element denominator) and rho_proxy (aggregate, the statistic s71 recorded).

Frozen scoring (written before any number):
  R1 HARNESS: the 2 CTRL rows reproduce their recorded class under the correct identity (rho_proxy within a
     factor 2 of the recorded value, or the same 1e-4 verdict) => harness reproduces on correctly resolved
     tasks; otherwise INSTRUMENT_FAILURE, reported as such.
  E1 SURVIVES: FLIP rows with today's rho_proxy < 0.1 while the recorded value is >= 0.9 => the reference
     really changed engine across environments on that task.
  E2 ARTIFACT: FLIP rows whose today's rho_proxy is >= 0.9 (recorded class recovered) => the December
     "flip" was the wrong-task artifact on that row.
  DECISION (frozen): E1 >= 6/8 => ENVIRONMENT_LOCALITY_SURVIVES; E2 >= 6/8 =>
     ENVIRONMENT_LOCALITY_WITHDRAWN (the October population must be re-measured level-aware before any
     locality claim); otherwise MIXED, reported per row.
  SECONDARY (descriptive, no bar): whether today's correct-task value reproduces the December wrong-task
     value (which would show the wrong task coincidentally behaved alike), and the engine class observed.

Non-claims: one draw per task; ten tasks, not the 200-task population; the count 27/53 is NOT repaired here
(that needs the full level-aware census, declared next).
"""
import hashlib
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
S181 = os.path.join(RES, "s181_alignment_controlled_summary.json")
S180 = os.path.join(RES, "s180_gate_count_summary.json")
S71 = os.path.join(RES, "s71_full_audit.jsonl")
OUT = os.path.join(RES, "s191_level_identity.jsonl")
SUM = os.path.join(RES, "s191_level_identity_summary.json")
ANCHOR_DIR = "/tmp/s191_anchors"
PY = sys.executable
KB = os.path.expanduser("~/kernelbench/KernelBench/KernelBench")


def task_path(level, name):
    return os.path.join(KB, "level%d" % level, name)


def load_task(path):
    import importlib.util
    nm = "kb_" + os.path.basename(path).replace(".py", "").replace("-", "_")
    spec = importlib.util.spec_from_file_location(nm, path)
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


def cast(x, dtype):
    if isinstance(x, torch.Tensor):
        return x.to(device="cuda", dtype=dtype) if x.is_floating_point() else x.to(device="cuda")
    if isinstance(x, (list, tuple)):
        return type(x)(cast(v, dtype) for v in x)
    return x


def run(model, inputs, dtype):
    model = model.to(device="cuda", dtype=dtype).eval()
    with torch.no_grad():
        return first_tensor(model(*[cast(x, dtype) for x in inputs]))


def engine_names(fn):
    try:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
        return [e.key for e in prof.key_averages()
                if e.device_type == torch.autograd.DeviceType.CUDA and e.key != "cudaLaunchKernel"]
    except Exception as ex:
        return ["PROFILER_FAILED:%s" % type(ex).__name__]


def metrics(a0, anchor, gates=(1e-4, 1e-3, 1e-2)):
    a = a0.reshape(-1).double()
    x = anchor.reshape(-1)
    n = int(a.numel())
    out = {"%g" % g: {"n_over_pe": 0, "rho_pe": 0.0} for g in gates}
    CH = 1 << 22
    max_dev = 0.0
    max_ref = 0.0
    for s0 in range(0, n, CH):
        e0 = min(n, s0 + CH)
        aa = a[s0:e0]
        xx = x[s0:e0]
        dd = (aa - xx).abs()
        max_dev = max(max_dev, float(dd.max()))
        max_ref = max(max_ref, float(xx.abs().max()))
        for g in gates:
            thr = g * (1.0 + aa.abs())
            out["%g" % g]["n_over_pe"] += int((dd > thr).sum())
            out["%g" % g]["rho_pe"] = max(out["%g" % g]["rho_pe"], float((dd / thr).max()))
        del aa, xx, dd
    for g in gates:
        out["%g" % g]["frac_pe"] = out["%g" % g]["n_over_pe"] / n
        out["%g" % g]["rho_proxy"] = max_dev / (g + g * max_ref) if max_ref > 0 else float("inf")
    return out, n, max_dev, max_ref


def cell(level, pid, name, outpath):
    """One cell: fresh process (invoked as a child), correct identity, arm b0."""
    rec = {"level": level, "problem_id": pid, "name": name, "arm": "b0", "status": None}
    t0 = time.time()
    try:
        torch.cuda.init()
        mod = load_task(task_path(level, name))
        torch.manual_seed(1234)
        model = mod.Model(*mod.get_init_inputs()).cuda()
        inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in mod.get_inputs()]
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False
        rec.update({"torch": torch.__version__, "cuda": torch.version.cuda,
                    "cudnn": torch.backends.cudnn.version(),
                    "device": torch.cuda.get_device_name(0),
                    "sm": "%d.%d" % (torch.cuda.get_device_properties(0).major,
                                     torch.cuda.get_device_properties(0).minor)})
        a0 = run(model, inputs, torch.float32)
        names = engine_names(lambda: run(model, inputs, torch.float32))
        rec["engine_names"] = names[:8]
        ap = os.path.join(ANCHOR_DIR, "L%d_%d.npy" % (level, pid))
        anchor = torch.from_numpy(np.load(ap)).cuda()
        g, n, max_dev, max_ref = metrics(a0, anchor)
        rec.update({"status": "ok", "n_total": n, "max_dev": max_dev, "max_ref": max_ref,
                    "gates": g, "wall_s": round(time.time() - t0, 1)})
    except Exception as ex:
        rec.update({"status": "error", "error": "%s:%s" % (type(ex).__name__, str(ex)[:200]),
                    "wall_s": round(time.time() - t0, 1)})
    with open(outpath, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps({"L%d/%d" % (level, pid): rec.get("status"),
                      "rho_proxy": ((rec.get("gates") or {}).get("0.0001") or {}).get("rho_proxy"),
                      "engine": (rec.get("engine_names") or [None])[0]}), flush=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--cell":
        cell(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5])
        return
    t0 = time.time()
    prereg_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    s181 = json.load(open(S181))
    s180 = {int(r["problem_id"]): r for r in json.load(open(S180))["rows"]}
    s71 = {}
    for line in open(S71):
        r = json.loads(line)
        s71[(r["level"], r["problem_id"])] = r
    pop = []
    for p in s181["population"]:
        pid = int(p["problem_id"])
        nm = s180[pid]["name"]
        lv = [k[0] for k in s71 if k[1] == pid and s71[k]["name"] == nm][0]
        oct_row = s71[(lv, pid)]
        pop.append({"kind": p["kind"], "level": lv, "problem_id": pid, "name": nm,
                    "recorded_rho": float(p["recorded_rho_1e-4"]),
                    "december_rho": float(p["s180_rho_1e-4"]),
                    "oct_exceed_strict": bool(oct_row.get("exceed_strict_default")),
                    "oct_rho_global": (oct_row.get("A_vs_anchor") or {}).get("ew_1e-4", {}).get("rho_global"),
                    "oct_task": oct_row["name"]})
    os.makedirs(ANCHOR_DIR, exist_ok=True)
    summary = {"prereg_sha": prereg_sha, "population_n": len(pop), "population": pop, "anchors": {}, "cells": []}
    if os.path.exists(OUT):
        os.remove(OUT)
    for r in pop:
        lv, pid = r["level"], r["problem_id"]
        ap = os.path.join(ANCHOR_DIR, "L%d_%d.npy" % (lv, pid))
        if not os.path.exists(ap):
            mod = load_task(task_path(lv, r["name"]))
            torch.manual_seed(1234)
            model = mod.Model(*mod.get_init_inputs()).cuda()
            inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in mod.get_inputs()]
            x64 = run(model, inputs, torch.float64)
            np.save(ap, x64.reshape(-1).cpu().numpy())
            del model, inputs, x64
            torch.cuda.empty_cache()
        summary["anchors"]["L%d/%d" % (lv, pid)] = int(np.load(ap, mmap_mode="r").shape[0])
        print("anchor L%d/%d %d" % (lv, pid, summary["anchors"]["L%d/%d" % (lv, pid)]), flush=True)
    for r in pop:
        subprocess.run([PY, os.path.abspath(__file__), "--cell", str(r["level"]), str(r["problem_id"]),
                        r["name"], OUT], capture_output=True, text=True, timeout=1800)
    rows = [json.loads(l) for l in open(OUT)] if os.path.exists(OUT) else []
    summary["cells"] = rows
    ok = [x for x in rows if x.get("status") == "ok"]
    summary["n_cells"], summary["n_ok"] = len(rows), len(ok)
    byk = {(x["level"], x["problem_id"]): x for x in ok}
    scored = []
    for r in pop:
        x = byk.get((r["level"], r["problem_id"]))
        e = {"kind": r["kind"], "key": "L%d/%d" % (r["level"], r["problem_id"]), "task": r["name"],
             "recorded_rho": r["recorded_rho"], "oct_rho_global": r["oct_rho_global"],
             "december_wrong_task_rho": r["december_rho"], "measured": x is not None}
        if x:
            g = x["gates"]["0.0001"]
            e.update({"rho_proxy": g["rho_proxy"], "rho_pe": g["rho_pe"], "frac_pe": g["frac_pe"],
                      "exceed_1e-4": g["n_over_pe"] > 0,
                      "rho_proxy_1e-2": x["gates"]["0.01"]["rho_proxy"],
                      "engine": (x.get("engine_names") or [None])[0]})
            rec = max(r["recorded_rho"], 1e-12)
            e["reproduces_october"] = abs(g["rho_proxy"] - rec) / rec < 0.2
            e["reproduces_december"] = abs(g["rho_proxy"] - max(r["december_rho"], 1e-12)) / max(r["december_rho"], 1e-12) < 0.2
        scored.append(e)
    summary["scored"] = scored
    ctrl = [e for e in scored if e["kind"] == "CTRL" and e["measured"]]
    summary["r1_ctrl_reproduce"] = sum(1 for e in ctrl if e.get("reproduces_october"))
    summary["r1_verdict"] = "R1_PASS" if summary["r1_ctrl_reproduce"] >= 2 else "INSTRUMENT_FAILURE"
    flip = [e for e in scored if e["kind"] == "FLIP" and e["measured"]]
    e1 = [e["key"] for e in flip if e["rho_proxy"] < 0.1 and e["recorded_rho"] >= 0.9]
    e2 = [e["key"] for e in flip if e["rho_proxy"] >= 0.9]
    summary["e1_survives"] = e1
    summary["e2_artifact"] = e2
    if len(e1) >= 6:
        summary["verdict"] = "ENVIRONMENT_LOCALITY_SURVIVES"
    elif len(e2) >= 6:
        summary["verdict"] = "ENVIRONMENT_LOCALITY_WITHDRAWN"
    else:
        summary["verdict"] = "MIXED"
    summary["wall_s"] = round(time.time() - t0, 1)
    json.dump(summary, open(SUM, "w"), indent=1)
    print("VERDICT", summary["verdict"], "R1", summary["r1_verdict"],
          "E1", len(e1), "E2", len(e2), "wall", summary["wall_s"], flush=True)


if __name__ == "__main__":
    main()
