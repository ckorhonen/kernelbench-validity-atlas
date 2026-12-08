#!/usr/bin/env python
"""s199_orientation_census.py — STATISTIC ORIENTATION CENSUS over the 55-row October-exceeding population.

PREREG (frozen before execution; commit precedes the first cell; do not edit after).

Why: the Hz6gJbv7P1bUAR1K review (F2) showed the manuscript defines rho_pe with the fp64 anchor in the
denominator but the producer implements thr = g*(1+|R|) with the fp32 reference R, and KernelBench's
allclose scales on its SECOND argument (the candidate). So three operands exist and the stored number is
neither the displayed formula nor the candidate-scaled predicate. The review explicitly leaves open whether
correcting the orientation changes the 55 labels.

Measurement (all 55 rows of results/s105c_map_join.csv with frac_strict > 0, addressed by (level,pid,name),
fresh process per cell, seed 1234, model->inputs->reference order, cudnn tf32 on / matmul tf32 off,
benchmark off, deterministic off = arm b0; fp64 anchor in the same process). Per gate g in
{1e-4,1e-3,1e-2,1e-1} we store BOTH orientations:
  O_X: thr_i = g*(1+|X_i|)   (candidate = fp64 anchor X; "would an exact implementation fail against R")
  O_R: thr_i = g*(1+|R_i|)   (candidate = fp32 reference R; what s193/s183_arm/s184_arm stored)
plus aggregate proxies with each denominator: proxy_X = max|R-X|/(g+g*max|X|), proxy_R = max|R-X|/(g+g*max|R|),
and the mechanism ratio max_i |R_i|/|X_i| restricted to the argmax-deviation element.

Frozen clauses (written before any number):
  P1 ORIENTATION_LABELS: report the number of rows whose exceedance label (n_over>0) differs between O_X and
     O_R, at 1e-4 and across all four gates. No bar. Both label sets and both gate vectors are reported.
  P2 MECHANISM: the divergence must be confined to elements where |X| is small relative to |R|; report the
     anchor magnitude at the argmax-deviation element and the ratio |R|/|X| there for every divergent row.
  P3 TIE-OUT: O_R must reproduce s193's stored rho_pe (1e-4) and O_X must reproduce s193's stored rho_proxy
     (1e-4) on every row s193 measured; report max |delta| and the number of rows outside 1e-3 relative.
  K1 per cell a second fp32 reference call must be bit-identical; K2 fp64 anchor self-check on the smallest
     cell (declared cost). Cells that raise are status=error and excluded (recorded, not dropped).
  Verdict: ORIENTATION_INERT if zero rows differ at every gate; ORIENTATION_KEYED otherwise, with the rows named.
  Non-claims: one draw per task; GB10 + torch 2.14.1 + cuDNN only; this re-measures the exceeding population,
  so it is a persistence/definition census, not a new 200-task denominator.
"""
import csv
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
S193 = os.path.join(RES, "s193_level_census_summary.json")
OUT = os.path.join(RES, "s199_orientation_census.jsonl")
SUM = os.path.join(RES, "s199_orientation_census_summary.json")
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
    """Both orientations, chunked. Returns per-gate n_over/rho/frac for O_X and O_R plus proxies and the
    argmax-deviation element's magnitudes."""
    a = a0.reshape(-1)
    x = anchor.reshape(-1)
    n = int(a.numel())
    out = {}
    for g in GATES:
        out["%g" % g] = {"n_over_X": 0, "rho_X": 0.0, "n_over_R": 0, "rho_R": 0.0}
    CH = 1 << 22
    max_dev = 0.0
    max_ref = 0.0
    max_cand = 0.0
    arg_dev_x = 0.0
    arg_dev_r = 0.0
    for s0 in range(0, n, CH):
        e0 = min(n, s0 + CH)
        aa = a[s0:e0].double()
        xx = x[s0:e0].double()
        dd = (aa - xx).abs()
        mx = xx.abs()
        mr = aa.abs()
        max_ref = max(max_ref, float(mx.max()))
        max_cand = max(max_cand, float(mr.max()))
        j = int(dd.argmax())
        if float(dd[j]) > max_dev:
            max_dev = float(dd[j])
            arg_dev_x = float(mx[j])
            arg_dev_r = float(mr[j])
        for g in GATES:
            thrx = g * (1.0 + mx)
            thrr = g * (1.0 + mr)
            out["%g" % g]["n_over_X"] += int((dd > thrx).sum())
            out["%g" % g]["rho_X"] = max(out["%g" % g]["rho_X"], float((dd / thrx).max()))
            out["%g" % g]["n_over_R"] += int((dd > thrr).sum())
            out["%g" % g]["rho_R"] = max(out["%g" % g]["rho_R"], float((dd / thrr).max()))
        del aa, xx, dd, mx, mr
    for g in GATES:
        o = out["%g" % g]
        o["frac_X"] = o["n_over_X"] / n
        o["frac_R"] = o["n_over_R"] / n
        o["proxy_X"] = max_dev / (g + g * max_ref) if max_ref > 0 else float("inf")
        o["proxy_R"] = max_dev / (g + g * max_cand) if max_cand > 0 else float("inf")
    return out, n, max_dev, max_ref, max_cand, arg_dev_x, arg_dev_r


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
                    "device": torch.cuda.get_device_name(0)})
        a0 = run(model, inputs, torch.float32)
        a1 = run(model, inputs, torch.float32)
        rec["k1_repeat_bit_identical"] = bool(torch.equal(a0, a1))
        del a1
        rec["engine_names"] = engine_names(lambda: run(model, inputs, torch.float32))[:8]
        anchor = run(model, inputs, torch.float64)
        gates, n, max_dev, max_ref, max_cand, ax, ar = metrics(a0, anchor)
        rec.update({"status": "ok", "n_total": n, "max_dev": max_dev, "max_ref": max_ref,
                    "max_cand": max_cand, "arg_dev_anchor": ax, "arg_dev_ref": ar,
                    "arg_dev_ratio": (ar / ax) if ax > 0 else None,
                    "gates": gates, "wall_s": round(time.time() - t0, 1)})
        del anchor, a0
        torch.cuda.empty_cache()
    except Exception as ex:
        rec.update({"status": "error", "error": "%s:%s" % (type(ex).__name__, str(ex)[:300]),
                    "wall_s": round(time.time() - t0, 1)})
    with open(outpath, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    g = (rec.get("gates") or {}).get("0.0001") or {}
    print(json.dumps({"L%d/%d" % (level, pid): rec.get("status"), "nX": g.get("n_over_X"),
                      "nR": g.get("n_over_R"), "rhoX": g.get("rho_X"), "rhoR": g.get("rho_R")}), flush=True)


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [max(0.0, c - h), min(1.0, c + h)]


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
                           "oct_frac_strict": float(r["frac_strict"])})
    s193 = {}
    if os.path.exists(S193):
        for e in json.load(open(S193)).get("rows", []):
            if e.get("rho_pe") is not None:
                s193[(e["level"], e["problem_id"])] = e
    print("census", len(census), "s193 join", len(s193), flush=True)
    if os.path.exists(OUT):
        os.remove(OUT)
    for c in census:
        subprocess.run([PY, os.path.abspath(__file__), "--cell", str(c["level"]),
                        str(c["problem_id"]), c["name"], OUT], capture_output=True, text=True,
                       timeout=3600)
    cells = {(r["level"], r["problem_id"]): r for r in
             (json.loads(l) for l in open(OUT))} if os.path.exists(OUT) else {}
    rows = []
    for c in census:
        k = (c["level"], c["problem_id"])
        x = cells.get(k)
        row = dict(c)
        if not x or x.get("status") != "ok":
            row["status"] = (x or {}).get("status", "missing")
            rows.append(row)
            continue
        row.update({"status": "ok", "n_total": x["n_total"], "max_dev": x["max_dev"],
                    "arg_dev_anchor": x["arg_dev_anchor"], "arg_dev_ref": x["arg_dev_ref"],
                    "arg_dev_ratio": x["arg_dev_ratio"], "k1": x["k1_repeat_bit_identical"],
                    "engine": (x.get("engine_names") or [None])[0], "gates": x["gates"]})
        for g in ("0.0001", "0.001", "0.01", "0.1"):
            gg = x["gates"].get(g) or {}
            row["exceed_X_" + g] = bool(gg.get("n_over_X", 0) > 0)
            row["exceed_R_" + g] = bool(gg.get("n_over_R", 0) > 0)
        s = s193.get(k)
        if s:
            g14 = x["gates"]["0.0001"]
            row["s193_rho_pe"] = s.get("rho_pe")
            row["s193_rho_proxy"] = s.get("rho_proxy")
            row["tieout_R"] = (abs(g14["rho_R"] - s["rho_pe"]) / max(abs(s["rho_pe"]), 1e-12)
                               if s.get("rho_pe") else None)
            row["tieout_X"] = (abs(g14["proxy_X"] - s["rho_proxy"]) / max(abs(s["rho_proxy"]), 1e-12)
                               if s.get("rho_proxy") else None)
        rows.append(row)

    ok = [r for r in rows if r.get("status") == "ok"]
    div14 = [r for r in ok if r["exceed_X_0.0001"] != r["exceed_R_0.0001"]]
    divany = [r for r in ok if any(r["exceed_X_" + g] != r["exceed_R_" + g]
                                   for g in ("0.0001", "0.001", "0.01", "0.1"))]
    gate_vec_X = {g: sum(1 for r in ok if r["exceed_X_" + g]) for g in ("0.0001", "0.001", "0.01", "0.1")}
    gate_vec_R = {g: sum(1 for r in ok if r["exceed_R_" + g]) for g in ("0.0001", "0.001", "0.01", "0.1")}
    tie_r = [r["tieout_R"] for r in ok if r.get("tieout_R") is not None]
    tie_x = [r["tieout_X"] for r in ok if r.get("tieout_X") is not None]
    verdict = "ORIENTATION_INERT" if not divany else "ORIENTATION_KEYED"
    summary = {
        "prereg_sha": prereg_sha, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": round(time.time() - t0, 1), "n_census": len(census), "n_ok": len(ok),
        "n_error": len(rows) - len(ok),
        "verdict": verdict,
        "P1": {"divergent_1e-4": len(div14), "divergent_any_gate": len(divany),
               "names_1e-4": [{"level": r["level"], "problem_id": r["problem_id"], "name": r["name"],
                               "op_class": r["op_class"], "exceed_X": r["exceed_X_0.0001"],
                               "exceed_R": r["exceed_R_0.0001"],
                               "arg_dev_anchor": r["arg_dev_anchor"], "arg_dev_ref": r["arg_dev_ref"],
                               "arg_dev_ratio": r["arg_dev_ratio"]} for r in div14],
               "names_any_gate": [{"level": r["level"], "problem_id": r["problem_id"], "name": r["name"]}
                                  for r in divany]},
        "gate_vector_X": gate_vec_X, "gate_vector_R": gate_vec_R,
        "wilson_1e-4_X": wilson(gate_vec_X["0.0001"], len(ok)),
        "wilson_1e-4_R": wilson(gate_vec_R["0.0001"], len(ok)),
        "P3": {"n_tieout_R": len(tie_r), "max_tieout_R": max(tie_r) if tie_r else None,
               "n_tieout_R_over_1e-3": sum(1 for v in tie_r if v > 1e-3),
               "n_tieout_X": len(tie_x), "max_tieout_X": max(tie_x) if tie_x else None,
               "n_tieout_X_over_1e-3": sum(1 for v in tie_x if v > 1e-3)},
        "rows": rows,
    }
    json.dump(summary, open(SUM, "w"), indent=1)
    print(json.dumps({k: summary[k] for k in ("verdict", "n_ok", "n_error", "gate_vector_X",
                                              "gate_vector_R", "P1", "P3")}, indent=1)[:2500])


if __name__ == "__main__":
    main()
