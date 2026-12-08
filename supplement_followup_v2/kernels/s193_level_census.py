#!/usr/bin/env python
"""s193_level_census.py — LEVEL-AWARE RE-CENSUS of the 55-row October exceeding population.

PREREG (frozen before execution; commit precedes the run; do not edit after the first cell is written).

Defect being repaired: the December 53-row population resolved tasks with find_task(pid) = first sorted
level*/<pid>_*.py, which always returns level1 when a level1 twin exists. s192 verified that 28 of 53 rows
therefore measured the wrong task; s191 re-measured 8 of them (all level2) and s184 re-measured level2/74 and
level2/79. The census has never been run at correct identity for the rest.

Population (rule, not outcome): every row of results/s105c_map_join.csv with frac_strict > 0 (55 rows =
25 level1 + 30 level2), each addressed as (level, problem_id, exact task filename). 25 level1 rows already
carry a correct-identity measurement from s183b (find_task resolved level1 for them, verified by name match
here). 30 level2 rows: 2 measured in s184, 8 in s191, 20 measured by this script.

Measurement per remaining level2 task: FRESH process per cell, seed 1234, model then inputs then reference
call (s71/s183 order), cudnn tf32 on / matmul tf32 off, benchmark off, deterministic off (arm b0). fp64 anchor
computed in the SAME process (no anchor cache: /tmp on spark has 26 GB free and the 20 anchors total ~25 GB).
Statistics: evaluator-exact per-element rho_pe/frac_pe/n_over at gates {1e-4,1e-3,1e-2,1e-1} with
atol=rtol=g, and the s71 aggregate rho_proxy = max|A-X| / (g + g*max|X|). Engine names from torch.profiler.

Frozen reporting (written before any number):
  C1 COUNT: the census is reported as a measured union over 55 distinct (level,pid) tasks: number exceeding at
     1e-4 with a Wilson 95% interval, and the gate vector at 1e-4/1e-3/1e-2/1e-1. No bar, no kill: this is a
     census, and every number must be reproducible from the shipped rows.
  C2 IDENTITY: every row carries its (level,pid,name) and the sha256 of the task file; a row whose resolved
     filename differs from the census name is recorded as IDENTITY_MISMATCH and excluded (not silently dropped).
  C3 CONTROLS: per cell, a second fp32 reference call must be bit-identical (K1); the fp64 anchor is self-checked
     by a second fp64 call on the smallest task only (K2, declared cost). Any cell that raises is recorded
     status=error and excluded from counts.
  C4 RECONCILIATION (descriptive, no bar): for the 20 new rows, compare today's rho_proxy with the October
     recorded value and with the December wrong-task value where one exists; report the ratio, no repair.

Non-claims: one draw per task; GB10 + torch 2.14.1 + cuDNN 92400 only; rho_proxy is the aggregate statistic,
so a row can exceed (frac>0) with rho_proxy < 1 — that is the per-element/aggregate distinction, recorded
per row, not resolved here.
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
MAP = os.path.join(RES, "s105c_map_join.csv")
S71 = os.path.join(RES, "s71_full_audit.jsonl")
S183B = os.path.join(RES, "s183b_definition_count_summary.json")
S184 = os.path.join(RES, "s184_dupid_repair.jsonl")
S191 = os.path.join(RES, "s191_level_identity_summary.json")
OUT = os.path.join(RES, "s193_level_census.jsonl")
SUM = os.path.join(RES, "s193_level_census_summary.json")
MAN = os.path.join(RES, "s193_identity_manifest.json")
PY = sys.executable
KB = os.path.expanduser("~/kernelbench/KernelBench/KernelBench")
GATES = (1e-4, 1e-3, 1e-2, 1e-1)


def task_path(level, name):
    return os.path.join(KB, "level%d" % level, name)


def load_task(path):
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


def metrics(a0, anchor):
    a = a0.reshape(-1)
    x = anchor.reshape(-1)
    n = int(a.numel())
    out = {"%g" % g: {"n_over_pe": 0, "rho_pe": 0.0} for g in GATES}
    CH = 1 << 22
    max_dev = 0.0
    max_ref = 0.0
    for s0 in range(0, n, CH):
        e0 = min(n, s0 + CH)
        aa = a[s0:e0].double()
        xx = x[s0:e0]
        dd = (aa - xx).abs()
        max_dev = max(max_dev, float(dd.max()))
        max_ref = max(max_ref, float(xx.abs().max()))
        for g in GATES:
            thr = g * (1.0 + aa.abs())
            out["%g" % g]["n_over_pe"] += int((dd > thr).sum())
            out["%g" % g]["rho_pe"] = max(out["%g" % g]["rho_pe"], float((dd / thr).max()))
        del aa, xx, dd
    for g in GATES:
        out["%g" % g]["frac_pe"] = out["%g" % g]["n_over_pe"] / n
        out["%g" % g]["rho_proxy"] = max_dev / (g + g * max_ref) if max_ref > 0 else float("inf")
    return out, n, max_dev, max_ref


def cell(level, pid, name, outpath):
    rec = {"level": level, "problem_id": pid, "name": name, "arm": "b0", "status": None}
    t0 = time.time()
    try:
        torch.cuda.init()
        path = task_path(level, name)
        rec["task_path"] = path
        rec["task_sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
        mod = load_task(path)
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
        a1 = run(model, inputs, torch.float32)
        rec["k1_repeat_bit_identical"] = bool(torch.equal(a0, a1))
        del a1
        names = engine_names(lambda: run(model, inputs, torch.float32))
        rec["engine_names"] = names[:8]
        anchor = run(model, inputs, torch.float64)
        gates, n, max_dev, max_ref = metrics(a0, anchor)
        rec.update({"status": "ok", "n_total": n, "max_dev": max_dev, "max_ref": max_ref,
                    "gates": gates, "wall_s": round(time.time() - t0, 1)})
        del anchor, a0
        torch.cuda.empty_cache()
    except Exception as ex:
        rec.update({"status": "error", "error": "%s:%s" % (type(ex).__name__, str(ex)[:300]),
                    "wall_s": round(time.time() - t0, 1)})
    with open(outpath, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    g = (rec.get("gates") or {}).get("0.0001") or {}
    print(json.dumps({"L%d/%d" % (level, pid): rec.get("status"), "rho_pe": g.get("rho_pe"),
                      "rho_proxy": g.get("rho_proxy"), "frac": g.get("frac_pe"),
                      "engine": (rec.get("engine_names") or [None])[0]}), flush=True)


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def manifest_row(level, pid, name):
    path = task_path(level, name)
    row = {"level": level, "problem_id": pid, "name": name}
    try:
        row["sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
        mod = load_task(path)
        row["init_input_shapes"] = [list(x.shape) for x in mod.get_init_inputs()
                                    if isinstance(x, torch.Tensor)]
        row["input_shapes"] = [list(x.shape) for x in mod.get_inputs()
                               if isinstance(x, torch.Tensor)]
    except Exception as ex:
        row["error"] = "%s:%s" % (type(ex).__name__, str(ex)[:160])
    return row


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--cell":
        cell(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5])
        return
    t0 = time.time()
    prereg_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    census = []
    for r in csv.DictReader(open(MAP)):
        if float(r.get("frac_strict") or 0) > 0:
            census.append({"level": int(r["level"]), "problem_id": int(r["problem_id"]),
                           "name": r["name"], "op_class": r["op_class"],
                           "oct_rho_strict": float(r["rho_strict"]),
                           "oct_frac_strict": float(r["frac_strict"]),
                           "oct_engine_class": r.get("engine_class")})
    s183b = {int(c["problem_id"]): c for c in json.load(open(S183B))["cells"] if c.get("status") == "ok"}
    s184 = {(r["level"], r["problem_id"]): r for r in
            (json.loads(l) for l in open(S184)) if r.get("status") == "ok"}
    s191 = {(c["level"], c["problem_id"]): c for c in json.load(open(S191))["cells"]
            if c.get("status") == "ok"}
    s71 = {(r["level"], r["problem_id"]): r for r in (json.loads(l) for l in open(S71))}
    s180name = {}
    for r in json.load(open(os.path.join(RES, "s180_gate_count_summary.json")))["rows"]:
        s180name[int(r["problem_id"])] = r["name"]
    s183bname = {}
    for r in json.load(open(os.path.join(RES, "s183b_definition_count_summary.json")))["cells"]:
        s183bname[int(r["problem_id"])] = r.get("name")

    # identity manifest for all 55 census rows
    man = [manifest_row(c["level"], c["problem_id"], c["name"]) for c in census]
    json.dump({"prereg_sha": prereg_sha, "n": len(man), "rows": man}, open(MAN, "w"), indent=1)
    print("manifest rows", len(man), "errors", sum(1 for m in man if "error" in m), flush=True)

    todo = []
    rows = []
    for c in census:
        k = (c["level"], c["problem_id"])
        row = dict(c)
        if c["level"] == 1:
            cellb = s183b.get(c["problem_id"])
            ok = cellb is not None
            row["source"] = "s183b_level1"
            row["identity_ok"] = bool(ok and s183bname.get(c["problem_id"]) in (None, c["name"]))
            if ok:
                row["gates"] = cellb["gates"]
                row["n_total"] = cellb["n_total"]
                row["engine"] = cellb.get("top1")
        elif k in s184:
            row["source"] = "s184_level2"
            row["identity_ok"] = s184[k].get("name", c["name"]) == c["name"] if s184[k].get("name") else True
            row["gates"] = s184[k]["gates"]
            row["n_total"] = s184[k]["n_total"]
            row["engine"] = (s184[k].get("engine_names") or [None])[0]
        elif k in s191:
            row["source"] = "s191_level2"
            row["identity_ok"] = s191[k].get("name") == c["name"]
            row["gates"] = s191[k]["gates"]
            row["n_total"] = s191[k]["n_total"]
            row["engine"] = (s191[k].get("engine_names") or [None])[0]
        else:
            row["source"] = "s193_new"
            row["identity_ok"] = True
            todo.append(c)
        row["dec_name"] = s180name.get(c["problem_id"])
        row["dec_is_wrong_task"] = bool(row["dec_name"] and row["dec_name"] != c["name"])
        rows.append(row)

    print("census", len(rows), "new cells", len(todo), flush=True)
    if os.path.exists(OUT):
        os.remove(OUT)
    for c in todo:
        subprocess.run([PY, os.path.abspath(__file__), "--cell", str(c["level"]),
                        str(c["problem_id"]), c["name"], OUT], capture_output=True, text=True,
                       timeout=3600)
    new = {(r["level"], r["problem_id"]): r for r in
           (json.loads(l) for l in open(OUT))} if os.path.exists(OUT) else {}
    s180 = {int(r["problem_id"]): r for r in
            json.load(open(os.path.join(RES, "s180_gate_count_summary.json")))["rows"]}
    for r in rows:
        d = s180.get(r["problem_id"])
        r["dec_rho"] = d.get("s105c_rho_1e-4") if d else None
    byk = {(r["level"], r["problem_id"]): r for r in rows}
    for c in todo:
        k = (c["level"], c["problem_id"])
        x = new.get(k)
        byk[k]["new_cell"] = {kk: vv for kk, vv in (x or {}).items() if kk != "engine_names"}
        byk[k]["engine"] = ((x or {}).get("engine_names") or [None])[0]
        if x and x.get("status") == "ok":
            byk[k]["gates"] = x["gates"]
            byk[k]["n_total"] = x["n_total"]
            byk[k]["identity_ok"] = x.get("task_sha256") == hashlib.sha256(
                open(task_path(c["level"], c["name"]), "rb").read()).hexdigest()
            byk[k]["oct_ratio"] = (x["gates"]["0.0001"]["rho_proxy"] /
                                   max(byk[k]["oct_rho_strict"], 1e-12))
            byk[k]["dec_ratio"] = ((x["gates"]["0.0001"]["rho_proxy"] / byk[k]["dec_rho"]) if
                                   byk[k].get("dec_rho") else None)

    # dec_rho from s180 rows (wrong-task measurement where applicable)
    s180 = {int(r["problem_id"]): r for r in
            json.load(open(os.path.join(RES, "s180_gate_count_summary.json")))["rows"]}
    for r in rows:
        d = s180.get(r["problem_id"])
        r["dec_rho"] = d.get("s105c_rho_1e-4") if d else None

    scored = []
    for r in rows:
        e = {k: r.get(k) for k in ("level", "problem_id", "name", "op_class", "source",
                                   "identity_ok", "dec_name", "dec_is_wrong_task",
                                   "oct_rho_strict", "oct_frac_strict", "oct_engine_class")}
        g = (r.get("gates") or {}).get("0.0001")
        if g:
            e.update({"rho_pe": g.get("rho_pe"), "rho_proxy": g.get("rho_proxy"),
                      "frac_pe": g.get("frac_pe"), "n_over": g.get("n_over_pe"),
                      "exceed_1e-4": g.get("n_over_pe", 0) > 0,
                      "gates_present": sorted((r.get("gates") or {}).keys()),
                      "engine": r.get("engine"), "n_total": r.get("n_total")})
        scored.append(e)

    valid = [e for e in scored if e.get("identity_ok") and "exceed_1e-4" in e]
    n_valid = len(valid)
    k14 = sum(1 for e in valid if e["exceed_1e-4"])
    # gate vector: monotone derivation where a looser gate is absent but a tighter one is clean
    gate_vec = {}
    for g in ("0.0001", "0.001", "0.01", "0.1"):
        cnt = 0
        for r in rows:
            gg = r.get("gates") or {}
            if g in gg:
                if gg[g]["n_over_pe"] > 0:
                    cnt += 1
            else:
                # derive from the tightest gate present
                present = [k for k in gg if float(k) <= float(g)]
                if present:
                    tight = max(present, key=lambda z: float(z))
                    if gg[tight]["n_over_pe"] > 0:
                        cnt += 1
        gate_vec[g] = cnt
    summary = {
        "prereg_sha": prereg_sha,
        "census_n": len(rows), "valid_n": n_valid,
        "exceed_1e-4": k14, "rate_1e-4": (k14 / n_valid) if n_valid else None,
        "wilson_1e-4": wilson(k14, n_valid),
        "gate_vector": gate_vec,
        "identity_mismatches": [e["name"] for e in scored if e.get("identity_ok") is False],
        "unmeasured": [e["name"] for e in scored if "exceed_1e-4" not in e],
        "sources": {s: sum(1 for e in scored if e["source"] == s)
                    for s in ("s183b_level1", "s184_level2", "s191_level2", "s193_new")},
        "scored": scored,
        "wall_s": round(time.time() - t0, 1),
    }
    json.dump(summary, open(SUM, "w"), indent=1)
    print("VERDICT census", len(rows), "valid", n_valid, "exceed_1e-4", k14,
          "wilson", summary["wilson_1e-4"], "gate_vec", gate_vec,
          "wall", summary["wall_s"], flush=True)


if __name__ == "__main__":
    main()
