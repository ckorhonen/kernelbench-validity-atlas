#!/usr/bin/env python3
"""s229 — the dgrad discriminating test: does input sampling explain the 16.8x within-instance span?

PREREG (frozen before any computation; this docstring IS the prereg, commit precedes the run).

BACKGROUND: s224 grouped 17 census rows under one dispatch instance
(sm80_xmma_dgrad_implicit_gemm_indexed_*) spanning rho 18.20 -> 1.08 (16.8x). s225 regressed log rho on
depth and extent across those 17 rows: both coefficients span zero, residual reduction 6.2% vs a 20% bar =>
NOISE_INSIDE_ONE_DISPATCH. s226/s227 showed a within-cell rho spread of 1.23-1.58x over 16 Gaussian seeds and
that the draw is seed-deterministic (not process/launch state). s228 measured, at one synthetic conv cell, that
scale and family are first-order coordinates: pooled F1/F2/F4 spread 5.59x (2.489-13.921), i.e. the census
interval was under-measured ~4.3x. The untested question is whether sampling accounts for the CENSUS span on
the real composite tasks, or whether a structural residual survives.

QUESTION: holding each of the 17 s224 tasks at its own shape, its own weights, and its own dispatch population,
what is the rho distribution over a declared input family, and how much of the 16.8x census span is reachable by
input sampling alone?

DESIGN (declared, frozen): the 17 (level,pid,name) rows of results/s225_depth_extent.json, each addressed by
exact filename (level '' rows resolved against the local mirror lab/tasks/{level1,level2} with the s193 rule:
exact name match required, IDENTITY_MISMATCH excluded and recorded). Per task: 6 seeds x 2 declared families
(F1 gaussian N(0,1); F4 correlated N(0,1) then 3x3 box blur) = 12 cells. 17 x 12 = 204 cells, one FRESH
process per cell. Model construction and init inputs exactly as the task declares; ONLY the declared input
tensors are replaced by the family draw, so shapes are the task's own (no resampling of shape). Seeds disjoint
from s226/s228: F1 base 9501, F4 base 9601.
Flags identical to s193/s226/s228 (cudnn allow_tf32=True, matmul allow_tf32=False, benchmark=False,
deterministic=False). rho computed EXACTLY as s212/s226/s228 (per-element max |a0 - a_fp64| / (1e-4 + 1e-4|a_fp64|)),
fp64 anchor by weight copy in the SAME process, element-chunked to bound peak memory (s73b lesson).
Per-draw row written to its own file (s228 D8 convention); parent verifies 204 files and fails loudly if not.

FROZEN DECISION RULE (declared before measurement):
  For each task t let R_t = max rho / min rho over its 12 cells (sampling-reachable spread at fixed task).
  S_max = max_t R_t. Census span C = 16.825 (s224, tied out exactly this tick).
  if KILL_INSTRUMENT_FIRED: no verdict.
  elif S_max >= 8.0: SAMPLING_EXPLAINS_MOST — fixed-family sampling alone reaches >=8x of the 16.8x census span;
       the census ships an input-sampling interval column and the within-instance residual is declared explained
       to that extent (the s228 lower-bound correction is confirmed on real tasks).
  elif S_max <= 2.0: STRUCTURAL_RESIDUAL_SURVIVES — sampling reaches <=2x, so >=8.4x of the census span is
       structural and the spine returns to derived coordinates with a named residual.
  else: PARTIAL — report S_max, the per-task spread table, and the residual fraction; the column ships an
       interval plus a declared unexplained residual; no dominance claim either way.

KILL / INSTRUMENT CLAUSES:
  KILL_INSTRUMENT_FIRED if >12 of 204 cells fail to produce a finite rho.
  K1 same-process bit-identical repeat of a0 in a declared 20% sample of cells (every 5th cell); report rate.
  K2 fp64 anchor determinism on that same sample; report rate.
  K3 tie-out: seed-9501 F1 cell per task vs that task's recorded census rho (s225 rows); diagnostic, no bar —
     the census used seed 1234, so a ratio far from 1 is expected and is itself the sampling statement.
  K4 compute-filtered engine key per cell (s226 D6 convention); report distinct instances per task; an instance
     change inside a task is recorded, not repaired.
  K5 identity: every cell carries task sha256 and (level,pid,name); mismatch excluded and counted.

Non-claims: 17 tasks, one draw-family pair, one arch, one flag config, one torch build; timing not claimed;
rho is arithmetic error against an fp64 anchor; F4's blur changes effective scale, so family and scale are not
separated here (declared, s228 D11).
Writes: results/s229_dgrad_sampling.jsonl, results/s229_dgrad_sampling_summary.json, results/s229_rows/*.json.
Runs on spark in ~/kb-lab.
"""
import hashlib
import importlib.util
import json
import math
import os
import statistics as st
import subprocess
import sys
import time

LAB = os.path.expanduser("~/kb-lab")
PY = os.path.expanduser("~/kernelbench/.venv/bin/python")
TASKS = os.path.join(LAB, "tasks")
RES = os.path.join(LAB, "results")
S225 = os.path.join(RES, "s225_depth_extent.json")
OUT = os.path.join(RES, "s229_dgrad_sampling.jsonl")
SUM = os.path.join(RES, "s229_dgrad_sampling_summary.json")
ROWDIR = os.path.join(RES, "s229_rows")
ATOL = 1e-4
SEEDS_PER_FAMILY = 6
FAMILIES = [("F1", 9501), ("F4", 9601)]
CENSUS_SPAN = 16.825
COMPUTE_PAT = ("implicit_gemm", "cutlass", "winograd", "magma", "s1688", "sgemm", "xmma", "cudnn::Kernel",
               "engines_precompiled::", "conv")
PLUMBING_PAT = ("nchwToNhwc", "nhwcToNchw", "Memset", "copy", "elementwise", "RowwiseMoments",
                "ComputeFusedParams")
K1_SAMPLE_EVERY = 5


def load_task(path):
    nm = "kb_" + os.path.basename(path).replace(".py", "").replace("-", "_")
    spec = importlib.util.spec_from_file_location(nm, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resolve(level, name):
    """Exact-filename resolution against the local mirror; no first-match guessing (s193 rule)."""
    levels = [str(level)] if str(level) in ("1", "2") else ["1", "2"]
    for lv in levels:
        p = os.path.join(TASKS, "level" + lv, name)
        if os.path.exists(p):
            return lv, p
    return None, None


def first_tensor(o):
    import torch
    if isinstance(o, torch.Tensor):
        return o
    if isinstance(o, (list, tuple)):
        for v in o:
            t = first_tensor(v)
            if t is not None:
                return t
    return None


def cast(x, dtype):
    import torch
    if isinstance(x, torch.Tensor):
        return x.to(device="cuda", dtype=dtype) if x.is_floating_point() else x.to(device="cuda")
    if isinstance(x, (list, tuple)):
        return type(x)(cast(v, dtype) for v in x)
    return x


def run(model, inputs, dtype):
    import torch
    model = model.to(device="cuda", dtype=dtype).eval()
    with torch.no_grad():
        return first_tensor(model(*[cast(x, dtype) for x in inputs]))


def draw_inputs(fam, seed, like_inputs):
    """Replace the declared floating input tensors with the family draw; non-float entries pass through."""
    import torch
    torch.manual_seed(seed)
    out = []
    for x in like_inputs:
        if isinstance(x, torch.Tensor) and x.is_floating_point():
            if fam == "F1":
                out.append(torch.randn(x.shape, device="cuda", dtype=x.dtype))
            elif fam == "F4":
                y = torch.randn(x.shape, device="cuda", dtype=x.dtype)
                if y.dim() >= 2:
                    acc = torch.zeros_like(y)
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            acc += torch.roll(torch.roll(y, dy, dims=-2), dx, dims=-1)
                    y = acc / 9.0
                out.append(y)
            else:
                raise ValueError(fam)
        else:
            out.append(x)
    return out


def rho_stats(a0, anchor):
    import torch
    a = a0.reshape(-1)
    x = anchor.reshape(-1)
    n = int(a.numel())
    CH = 1 << 22
    max_ratio = 0.0
    n_over = 0
    max_dev = 0.0
    max_ref = 0.0
    for s0 in range(0, n, CH):
        e0 = min(n, s0 + CH)
        aa = a[s0:e0].double()
        xx = x[s0:e0]
        dd = (aa - xx).abs()
        thr = ATOL + ATOL * xx.abs()
        max_ratio = max(max_ratio, float((dd / thr).max()))
        n_over += int((dd > thr).sum())
        max_dev = max(max_dev, float(dd.max()))
        max_ref = max(max_ref, float(xx.abs().max()))
        del aa, xx, dd, thr
    return {"rho_max": max_ratio, "n_over": n_over, "n_total": n, "frac_over": n_over / n,
            "max_dev": max_dev, "max_ref": max_ref}


def compute_key(prof):
    import torch
    census = {}
    for e in prof.events():
        if getattr(e, "device_type", None) != torch.autograd.DeviceType.CUDA:
            continue
        name = e.name or e.key or "UNKNOWN"
        if name in ("cudaLaunchKernel", "cudaDeviceSynchronize"):
            continue
        t = float(getattr(e, "device_time_total", 0.0) or getattr(e, "cuda_time_total", 0.0) or 0.0)
        c = census.setdefault(name, {"n": 0, "us": 0.0})
        c["n"] += 1
        c["us"] += t
    total = sum(v["us"] for v in census.values()) or 1.0
    ranked = sorted(census.items(), key=lambda kv: -kv[1]["us"])
    comp = [(k, v) for k, v in ranked
            if any(p in k for p in COMPUTE_PAT) and not any(p in k for p in PLUMBING_PAT)]
    if not comp:
        return {"compute_argmax_name": "NONE", "share": 0.0, "n_compute": 0, "n_names": len(ranked)}
    return {"compute_argmax_name": comp[0][0], "share": comp[0][1]["us"] / total,
            "n_compute": len(comp), "n_names": len(ranked)}


def child(level, pid, name, fam, seed, rowpath, do_ctrl):
    import torch
    rec = {"level": level, "pid": pid, "name": name, "family": fam, "seed": seed, "status": None}
    t0 = time.time()
    try:
        torch.cuda.init()
        lv, path = resolve(level, name)
        if path is None:
            rec.update({"status": "IDENTITY_MISMATCH", "error": "unresolved %s" % name})
            raise FileNotFoundError(name)
        rec["resolved_level"] = lv
        rec["task_sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
        mod = load_task(path)
        torch.manual_seed(1234)  # weights fixed exactly as the census
        model = mod.Model(*mod.get_init_inputs()).cuda()
        base_inputs = mod.get_inputs()
        inputs = draw_inputs(fam, seed, base_inputs)
        rec["input_shapes"] = [list(x.shape) for x in inputs if isinstance(x, torch.Tensor)]
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False
        rec.update({"torch": torch.__version__, "cuda": torch.version.cuda,
                    "cudnn": torch.backends.cudnn.version(),
                    "sm": "%d.%d" % (torch.cuda.get_device_properties(0).major,
                                     torch.cuda.get_device_properties(0).minor)})
        a0 = run(model, inputs, torch.float32)
        if do_ctrl:
            a1 = run(model, inputs, torch.float32)
            rec["k1_repeat_bit_identical"] = bool(torch.equal(a0, a1))
            del a1
            torch.cuda.empty_cache()
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            run(model, inputs, torch.float32)
        torch.cuda.synchronize()
        rec["engine"] = compute_key(prof)
        anchor = run(model, inputs, torch.float64)
        if do_ctrl:
            anchor2 = run(model, inputs, torch.float64)
            rec["k2_anchor_deterministic"] = bool(torch.equal(anchor, anchor2))
            del anchor2
            torch.cuda.empty_cache()
        st_ = rho_stats(a0, anchor)
        rec.update(st_)
        rec["exceeds_1e-4"] = bool(st_["rho_max"] > 1.0)
        rec["status"] = "ok"
        rec["wall_s"] = round(time.time() - t0, 1)
        del anchor, a0
        torch.cuda.empty_cache()
    except Exception as ex:
        if rec["status"] is None:
            rec.update({"status": "error", "error": "%s:%s" % (type(ex).__name__, str(ex)[:300])})
        rec.setdefault("wall_s", round(time.time() - t0, 1))
    with open(rowpath, "w") as fh:
        fh.write(json.dumps(rec) + "\n")
    print("WROTE " + rowpath, flush=True)


def parent():
    os.makedirs(ROWDIR, exist_ok=True)
    prereg_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    s225 = json.load(open(S225))
    pop = s225["rows"]
    cells = []
    idx = 0
    for r in pop:
        for fam, base in FAMILIES:
            for i in range(SEEDS_PER_FAMILY):
                idx += 1
                cells.append({"level": r["level"], "pid": r["pid"], "name": r["name"], "family": fam,
                              "seed": base + i, "census_rho": r["rho"], "do_ctrl": (idx % K1_SAMPLE_EVERY == 0)})
    rows, fails = [], []
    for c in cells:
        rp = os.path.join(ROWDIR, "L%s_%s_%s_%d.json" % (c["level"] or "x", c["pid"], c["family"], c["seed"]))
        if os.path.exists(rp):
            os.remove(rp)
        cmd = [PY, os.path.abspath(__file__), "--child", str(c["level"]), str(c["pid"]), c["name"],
               c["family"], str(c["seed"]), rp, "1" if c["do_ctrl"] else "0"]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        except subprocess.TimeoutExpired:
            fails.append({"cell": rp, "err": "timeout"})
            continue
        if not os.path.exists(rp):
            fails.append({"cell": rp, "err": (p.stderr or "")[-400:]})
            continue
        row = json.loads(open(rp).read().splitlines()[0])
        row["census_rho"] = c["census_rho"]
        rows.append(row)

    ok = [r for r in rows if r.get("status") == "ok" and math.isfinite(r.get("rho_max") or float("nan"))]
    per_task = {}
    for r in ok:
        key = "L%s/%s" % (r["level"] or "?", r["pid"])
        per_task.setdefault(key, {"name": r["name"], "census_rho": r["census_rho"], "rhos": [],
                                  "engines": set(), "cells": 0})
        per_task[key]["rhos"].append(r["rho_max"])
        per_task[key]["engines"].add(r["engine"]["compute_argmax_name"])
        per_task[key]["cells"] += 1
    table = {}
    for k, v in per_task.items():
        rhos = sorted(v["rhos"])
        table[k] = {"name": v["name"], "census_rho": v["census_rho"], "n": v["cells"],
                    "rho_min": rhos[0], "rho_median": st.median(rhos), "rho_max": rhos[-1],
                    "spread": rhos[-1] / rhos[0] if rhos[0] > 0 else None,
                    "exceed_rate": sum(1 for x in rhos if x > 1.0) / len(rhos),
                    "distinct_compute_engines": sorted(v["engines"]),
                    "engine_stable": len(v["engines"]) == 1,
                    "census_over_task_max": (v["census_rho"] / rhos[-1]) if rhos[-1] > 0 else None}
    spreads = [t["spread"] for t in table.values() if t.get("spread")]
    S_max = max(spreads) if spreads else None
    n_fail = len(fails) + sum(1 for r in rows if r.get("status") != "ok")
    kill_instrument = n_fail > 12 or len(ok) < 192
    if kill_instrument:
        verdict, why = "KILL_INSTRUMENT_FIRED", "%d failures / %d ok rows" % (n_fail, len(ok))
    elif S_max is not None and S_max >= 8.0:
        verdict, why = "SAMPLING_EXPLAINS_MOST", "S_max %.3f >= 8.0" % S_max
    elif S_max is not None and S_max <= 2.0:
        verdict, why = "STRUCTURAL_RESIDUAL_SURVIVES", "S_max %.3f <= 2.0" % S_max
    else:
        verdict, why = "PARTIAL", "S_max %.3f inside the declared band" % (S_max or 0.0)
    ctrl = [r for r in ok if "k1_repeat_bit_identical" in r]
    summary = {
        "prereg_sha": prereg_sha, "census_span": CENSUS_SPAN, "seeds_per_family": SEEDS_PER_FAMILY,
        "families": FAMILIES, "n_cells": len(rows), "n_ok": len(ok), "n_fail": n_fail,
        "verdict": verdict, "verdict_reason": why, "S_max": S_max,
        "S_max_task": max(table, key=lambda k: table[k].get("spread") or 0) if table else None,
        "median_task_spread": st.median(spreads) if spreads else None,
        "tasks": table, "kill_instrument_fired": kill_instrument, "fails": fails[:8],
        "k1_rate": (sum(1 for r in ctrl if r["k1_repeat_bit_identical"]) / len(ctrl)) if ctrl else None,
        "k2_rate": (sum(1 for r in ctrl if r.get("k2_anchor_deterministic")) / len(ctrl)) if ctrl else None,
        "k1_n": len(ctrl),
        "identity_mismatch": sum(1 for r in rows if r.get("status") == "IDENTITY_MISMATCH"),
        "rows_verified": len(rows) == len(cells),
        "family_effect": {
            f: {"n": len([r for r in ok if r["family"] == f]),
                "rho_median": st.median([r["rho_max"] for r in ok if r["family"] == f]) if any(r["family"] == f for r in ok) else None}
            for f, _ in FAMILIES},
    }
    json.dump(summary, open(SUM, "w"), indent=1)
    with open(OUT, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(json.dumps({k: summary[k] for k in ("verdict", "verdict_reason", "S_max", "S_max_task",
                                              "median_task_spread", "n_ok", "n_fail", "k1_rate", "k2_rate",
                                              "rows_verified")}, indent=1))
    for k, v in sorted(table.items(), key=lambda kv: -(kv[1].get("spread") or 0)):
        print(k, "spread %.2f" % (v.get("spread") or 0), "med %.2f" % v["rho_median"],
              "census %.2f" % v["census_rho"], "engines", len(v["distinct_compute_engines"]))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]), sys.argv[7],
              sys.argv[8] == "1")
    else:
        parent()
