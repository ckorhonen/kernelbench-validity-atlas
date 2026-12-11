#!/usr/bin/env python3
"""s230 — scale x family cross on the two dgrad tasks with the largest s229 spreads: does sampling saturate?

PREREG (frozen before any computation; this docstring IS the prereg, commit precedes the run).

BACKGROUND: s228 measured on a synthetic conv cell that rho scales with input magnitude (log-log slope 0.968 over
x_std 0.01..10) and that family moves rho 2.84x at unit scale (F4 correlated lower). s229 then held 17 census
dgrad tasks fixed and drew 6 seeds x {F1, F4} at unit scale: median task spread 2.89x, S_max 6.39x (L?/68 gemm),
PARTIAL, >=10.4x of the 16.8x census span structural. Two tasks carried the most reachable spread (L2/26 4.22x,
L2/16 3.42x). The untested question: is the within-task interval itself a SATURATING function of scale, or does
it keep growing? If the interval saturates, an interval column can be bounded by a declared ceiling; if it does
not, the interval column needs a declared scale range and no ceiling can be shipped.

QUESTION: on the two largest-spread dgrad tasks, holding shape/weights/flags at the census configuration, what is
the rho distribution over {4 scales} x {2 families} x {4 seeds}, and does the within-task spread grow with scale?

DESIGN (declared, frozen): tasks L2/26 (26_ConvTranspose3d_Add_HardSwish.py) and L2/16
(16_ConvTranspose2d_Mish_Add_Hardtanh_Scaling.py), resolved by exact filename against the local lab/tasks mirror
(s193 rule). Scales x_std in {0.1, 1.0, 10.0, 100.0}; families F1 gaussian, F4 gaussian + 3x3 box blur (as s229);
4 seeds per (scale, family) = 32 cells per task, 64 cells total, one FRESH process per cell. Only declared floating
input tensors are replaced; the draw is multiplied by the scale AFTER family generation (F4 blur then scale) so
family and scale are separated at fixed task, which is the D11 debt s229 could not discharge. Seeds disjoint from
s226/s228/s229: base 9701 + k within each (scale, family) block, k = 0..3. Flags identical to s229 (cudnn
allow_tf32=True, matmul allow_tf32=False, benchmark=False, deterministic=False). rho exactly as s212/s226/s228/s229.
Per-draw row to its own file (s228 D8 convention); parent verifies 64 files or fails loudly.

FROZEN DECISION RULE (declared before measurement):
  For each task t and scale s: spread(t,s) = max rho / min rho over the 8 cells at that scale (2 families x 4 seeds).
  G(t) = spread(t,100)/spread(t,0.1)  (growth of the within-task interval across the scale ladder).
  KILL_INSTRUMENT_FIRED if >8 of 64 cells fail to produce a finite rho, or if any task resolves IDENTITY_MISMATCH.
  elif max_t G(t) <= 1.5: INTERVAL_SATURATES — the within-task spread is bounded across a 1000x scale range and an
       interval ceiling can be shipped with the census column.
  elif min_t G(t) >= 3.0: INTERVAL_UNBOUNDED_ON_SCALE — the interval grows with scale; column must declare a scale
       range and no ceiling is claimable.
  else: PARTIAL_GROWTH — report G, the per-scale spread table, and the scale dependence as measured; no ceiling.

KILL / INSTRUMENT CLAUSES:
  K1 same-process bit-identical repeat of a0 in every 5th cell; report rate.
  K2 fp64 anchor repeat on that sample; s229 D13 says composite dgrad fp64 is NOT bit-reproducible, so this is
     reported as a diagnostic and carries NO kill bar.
  K3 s229 tie-out: at x_std 1.0 F1, this task's median rho vs the s229 median for the same task (ratio reported;
     seeds differ so a ratio far from 1 is expected and is itself the sampling statement).
  K4 compute-filtered engine key per cell (s226 D6); an instance change inside a task is recorded, not repaired.
  K5 saturation flag: any cell with max_dev == 0.0 (rho exactly 0) is flagged per s229 D12; excluded from the
     log-spread arithmetic and counted separately.
  K6 identity: task sha256 + (level,pid,name) on every cell.

Non-claims: 2 tasks, one arch, one flag config, one torch build; timing not claimed; rho is arithmetic error against
an fp64 anchor; scale is applied as a post-draw multiplier, which separates magnitude from family but does NOT test
the distribution shape at large magnitude.
Writes: results/s230_scale_family.jsonl, results/s230_scale_family_summary.json, results/s230_rows/*.json.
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
S229SUM = os.path.join(RES, "s229_dgrad_sampling_summary.json")
OUT = os.path.join(RES, "s230_scale_family.jsonl")
SUM = os.path.join(RES, "s230_scale_family_summary.json")
ROWDIR = os.path.join(RES, "s230_rows")
ATOL = 1e-4
TARGETS = [("2", "26", "26_ConvTranspose3d_Add_HardSwish.py"),
           ("2", "16", "16_ConvTranspose2d_Mish_Add_Hardtanh_Scaling.py")]
SCALES = [0.1, 1.0, 10.0, 100.0]
FAMILIES = ["F1", "F4"]
SEEDS_PER_CELL = 4
SEED_BASE = 9701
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
    p = os.path.join(TASKS, "level" + str(level), name)
    return (str(level), p) if os.path.exists(p) else (None, None)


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


def draw_inputs(fam, scale, seed, like_inputs):
    import torch
    torch.manual_seed(seed)
    out = []
    for x in like_inputs:
        if isinstance(x, torch.Tensor) and x.is_floating_point():
            y = torch.randn(x.shape, device="cuda", dtype=x.dtype)
            if fam == "F4":
                if y.dim() >= 2:
                    acc = torch.zeros_like(y)
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            acc += torch.roll(torch.roll(y, dy, dims=-2), dx, dims=-1)
                    y = acc / 9.0
            elif fam != "F1":
                raise ValueError(fam)
            out.append(y * scale)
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


def child(level, pid, name, fam, scale, seed, rowpath, do_ctrl):
    import torch
    rec = {"level": level, "pid": pid, "name": name, "family": fam, "scale": scale, "seed": seed, "status": None}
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
        inputs = draw_inputs(fam, scale, seed, base_inputs)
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
        rec["saturated"] = bool(st_["max_dev"] == 0.0)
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
    s229 = json.load(open(S229SUM))
    cells = []
    idx = 0
    for level, pid, name in TARGETS:
        for scale in SCALES:
            for fam in FAMILIES:
                for k in range(SEEDS_PER_CELL):
                    idx += 1
                    cells.append({"level": level, "pid": pid, "name": name, "family": fam, "scale": scale,
                                  "seed": SEED_BASE + k, "do_ctrl": (idx % K1_SAMPLE_EVERY == 0)})
    rows, fails = [], []
    for c in cells:
        rp = os.path.join(ROWDIR, "L%s_%s_%s_s%g_%d.json" % (c["level"], c["pid"], c["family"], c["scale"], c["seed"]))
        if os.path.exists(rp):
            os.remove(rp)
        cmd = [PY, os.path.abspath(__file__), "--child", c["level"], c["pid"], c["name"], c["family"],
               repr(c["scale"]), str(c["seed"]), rp, "1" if c["do_ctrl"] else "0"]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        except subprocess.TimeoutExpired:
            fails.append({"cell": rp, "err": "timeout"})
            continue
        if not os.path.exists(rp):
            fails.append({"cell": rp, "err": (p.stderr or "")[-400:]})
            continue
        row = json.loads(open(rp).read().splitlines()[0])
        rows.append(row)

    ok = [r for r in rows if r.get("status") == "ok" and math.isfinite(r.get("rho_max") or float("nan"))]
    sat = [r for r in ok if r.get("saturated")]
    live = [r for r in ok if not r.get("saturated") and (r.get("rho_max") or 0) > 0]
    table = {}
    for level, pid, name in TARGETS:
        key = "L%s/%s" % (level, pid)
        per_scale = {}
        for s in SCALES:
            vals = sorted([r["rho_max"] for r in live
                           if r["pid"] == pid and r["level"] == level and abs(r["scale"] - s) < 1e-9])
            per_scale["%g" % s] = {"n": len(vals),
                                   "rho_min": vals[0] if vals else None,
                                   "rho_median": st.median(vals) if vals else None,
                                   "rho_max": vals[-1] if vals else None,
                                   "spread": (vals[-1] / vals[0]) if vals and vals[0] > 0 else None}
        fam_med = {}
        for fam in FAMILIES:
            vals = [r["rho_max"] for r in live
                    if r["pid"] == pid and r["level"] == level and r["family"] == fam]
            fam_med[fam] = {"n": len(vals), "rho_median": st.median(vals) if vals else None}
        eng = sorted({r["engine"]["compute_argmax_name"] for r in ok if r["pid"] == pid and r["level"] == level})
        lo, hi = per_scale["0.1"]["spread"], per_scale["100"]["spread"]
        G = (hi / lo) if (lo and hi) else None
        s229task = s229["tasks"].get(key, {})
        tie = None
        f1_1 = [r["rho_max"] for r in live
                if r["pid"] == pid and r["level"] == level and r["family"] == "F1" and abs(r["scale"] - 1.0) < 1e-9]
        if f1_1 and s229task.get("rho_median"):
            tie = st.median(f1_1) / s229task["rho_median"]
        table[key] = {"name": name, "per_scale": per_scale, "family_median": fam_med,
                      "distinct_compute_engines": eng, "engine_stable": len(eng) == 1,
                      "G_0p1_to_100": G, "k3_ratio_vs_s229": tie,
                      "s229_spread": s229task.get("spread"), "n_live": sum(1 for r in live
                                                                           if r["pid"] == pid and r["level"] == level)}
    n_fail = len(fails) + sum(1 for r in rows if r.get("status") != "ok")
    ident = sum(1 for r in rows if r.get("status") == "IDENTITY_MISMATCH")
    Gs = [v["G_0p1_to_100"] for v in table.values() if v.get("G_0p1_to_100")]
    if n_fail > 8 or ident:
        verdict, why = "KILL_INSTRUMENT_FIRED", "%d failures / %d ok rows, %d identity" % (n_fail, len(ok), ident)
    elif len(Gs) == len(TARGETS) and max(Gs) <= 1.5:
        verdict, why = "INTERVAL_SATURATES", "max G %.3f <= 1.5" % max(Gs)
    elif len(Gs) == len(TARGETS) and min(Gs) >= 3.0:
        verdict, why = "INTERVAL_UNBOUNDED_ON_SCALE", "min G %.3f >= 3.0" % min(Gs)
    else:
        verdict, why = "PARTIAL_GROWTH", "G values %s" % ["%.2f" % g for g in Gs]
    ctrl = [r for r in ok if "k1_repeat_bit_identical" in r]
    summary = {
        "prereg_sha": prereg_sha, "targets": TARGETS, "scales": SCALES, "families": FAMILIES,
        "seeds_per_cell": SEEDS_PER_CELL, "n_cells": len(rows), "n_ok": len(ok), "n_live": len(live),
        "n_saturated": len(sat), "n_fail": n_fail, "verdict": verdict, "verdict_reason": why,
        "G": {k: v["G_0p1_to_100"] for k, v in table.items()}, "tasks": table, "fails": fails[:8],
        "k1_rate": (sum(1 for r in ctrl if r["k1_repeat_bit_identical"]) / len(ctrl)) if ctrl else None,
        "k2_rate_diagnostic_no_bar": (sum(1 for r in ctrl if r.get("k2_anchor_deterministic")) / len(ctrl))
        if ctrl else None,
        "k1_n": len(ctrl), "identity_mismatch": ident, "rows_verified": len(rows) == len(cells),
        "saturated_cells": [{"level": r["level"], "pid": r["pid"], "family": r["family"], "scale": r["scale"]}
                            for r in sat],
    }
    json.dump(summary, open(SUM, "w"), indent=1)
    with open(OUT, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(json.dumps({k: summary[k] for k in ("verdict", "verdict_reason", "n_ok", "n_live", "n_saturated",
                                              "n_fail", "k1_rate", "k2_rate_diagnostic_no_bar", "rows_verified",
                                              "G")}, indent=1))
    for k, v in table.items():
        print(k, v["name"], "G", v["G_0p1_to_100"], "tie", v["k3_ratio_vs_s229"], "s229spread", v["s229_spread"])
        for s, p in v["per_scale"].items():
            print("   scale", s, "n", p["n"], "med %.3f" % (p["rho_median"] or 0), "spread", p["spread"])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], float(sys.argv[6]), int(sys.argv[7]),
              sys.argv[8], sys.argv[9] == "1")
    else:
        parent()
