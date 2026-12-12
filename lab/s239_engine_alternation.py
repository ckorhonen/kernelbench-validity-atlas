#!/usr/bin/env python3
"""s239 — engine alternation at n>6 on the strict stratum (D18).

PREREG: lab/s239_prereg.md, committed BEFORE this runner existed (commit 893d7aa).
This docstring restates the frozen rule verbatim so a reader of the script alone can check it.

Frozen decision rule:
  Per task and arm: D = distinct compute_argmax_name over 8 calls; H = distinct output hashes.
  KILL_INSTRUMENT_FIRED if <44/48 ok or any non-finite output.
  ENGINE_DRAW_REPRODUCED + H_C==1 on some D_C>=2 task -> ENGINE_DRAW_NO_BIT_PROPAGATION
  ENGINE_DRAW_REPRODUCED + H_C>1 on some D_C>=2 task -> ENGINE_DRAW_PROPAGATES
  else -> ENGINE_STABLE

Writes results/s239_engine_alternation.{jsonl,summary.json}, results/s239_rows/*.json. Runs on spark ~/kb-lab.
"""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time

LAB = os.path.expanduser("~/kb-lab")
PY = os.path.expanduser("~/kernelbench/.venv/bin/python")
TASKS = os.path.join(LAB, "tasks")
RES = os.path.join(LAB, "results")
OUT = os.path.join(RES, "s239_engine_alternation.jsonl")
SUM = os.path.join(RES, "s239_engine_alternation_summary.json")
ROWDIR = os.path.join(RES, "s239_rows")

TASKS_DECL = [
    {"tid": "T1", "level": "2", "pid": 34, "role": "s236_alternation_observation"},
    {"tid": "T2", "level": "1", "pid": 68, "role": "gemm_flag_inert_control"},
    {"tid": "T3", "level": "1", "pid": 79, "role": "negative_control"},
]
ARMS = ["R", "C"]
N_REPS = 8
COMPUTE_PAT = ("implicit_gemm", "cutlass", "winograd", "magma", "s1688", "sgemm", "xmma", "cudnn::Kernel",
               "engines_precompiled::", "conv", "gemm", "reduce", "normalization", "layernorm", "softmax",
               "triton_", "ampere_", "sm80_", "sm90_", "sm120_", "xmma_", "dgrad", "wgrad", "fprop")
PLUMBING_PAT = ("nchwToNhwc", "nhwcToNchw", "Memset", "copy", "elementwise", "RowwiseMoments",
                "ComputeFusedParams", "vectorized_elementwise")


def load_task(path):
    nm = "kb_" + os.path.basename(path).replace(".py", "-").replace("-", "_")
    spec = importlib.util.spec_from_file_location(nm, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resolve(level, name):
    levels = [str(level)] if str(level) in ("1", "2") else ["1", "2"]
    for lv in levels:
        p = os.path.join(TASKS, "level" + lv, name)
        if os.path.exists(p):
            return lv, p
    return None, None


def find_pid_filename(level, pid):
    d = os.path.join(TASKS, "level" + str(level))
    if not os.path.isdir(d):
        return None
    hits = []
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".py"):
            continue
        head = fn.split("_")[0]
        try:
            n = int(head)
        except ValueError:
            continue
        if n == int(pid):
            hits.append(fn)
    return hits[0] if len(hits) == 1 else None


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


def out_hash(t):
    import torch
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()[:32]


def census(prof):
    import torch
    rows = []
    for e in prof.events():
        if getattr(e, "device_type", None) != torch.autograd.DeviceType.CUDA:
            continue
        name = e.name or e.key or "UNKNOWN"
        if name in ("cudaLaunchKernel", "cudaDeviceSynchronize"):
            continue
        t = float(getattr(e, "device_time_total", 0.0) or getattr(e, "cuda_time_total", 0.0) or 0.0)
        rows.append((name, t))
    total = sum(t for _, t in rows) or 1.0
    ranked = sorted(rows, key=lambda kv: -kv[1])
    comp = [(k, t) for k, t in ranked
            if any(p in k for p in COMPUTE_PAT) and not any(p in k for p in PLUMBING_PAT)]
    out = {
        "compute_argmax_name": comp[0][0] if comp else "NONE",
        "share": (comp[0][1] / total) if comp else 0.0,
        "n_names": len(ranked),
        "compute_names": [k for k, _ in comp[:6]],
        "top_raw": ranked[0][0] if ranked else "NONE",
    }
    return out


def child(tid, level, pid, name, arm, rep, rowpath):
    import torch
    rec = {"tid": tid, "level": level, "pid": pid, "name": name, "arm": arm, "rep": rep, "status": None}
    t0 = time.time()
    try:
        torch.cuda.init()
        lv, path = resolve(level, name)
        if path is None:
            rec.update({"status": "IDENTITY_MISMATCH", "error": name})
            raise FileNotFoundError(name)
        rec["resolved_level"] = lv
        rec["task_sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
        rec.update({"torch": torch.__version__, "cuda": torch.version.cuda,
                    "cudnn": torch.backends.cudnn.version(),
                    "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                    "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
                    "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
                    "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32)})
        mod = load_task(path)
        torch.manual_seed(1234)
        model = mod.Model(*mod.get_init_inputs()).cuda()
        inputs = [cast(x, torch.float32) for x in mod.get_inputs()]
        model = model.to(device="cuda", dtype=torch.float32).eval()
        if arm == "C":
            model = torch.compile(model)
        with torch.no_grad():
            o = first_tensor(model(*inputs))
        if o is None:
            raise RuntimeError("no tensor output")
        rec["out_shape"] = list(o.shape)
        rec["out_hash"] = out_hash(o)
        rec["finite"] = bool(torch.isfinite(o).all())
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            with torch.no_grad():
                first_tensor(model(*inputs))
        torch.cuda.synchronize()
        rec["engine"] = census(prof)
        rec["status"] = "ok"
        rec["wall_s"] = round(time.time() - t0, 1)
        del o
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
    prereg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "s239_prereg.md")
    prereg_sha = hashlib.sha256(open(prereg_path, "rb").read()).hexdigest()
    cells = []
    for t in TASKS_DECL:
        fn = find_pid_filename(t["level"], t["pid"])
        if fn is None:
            print("UNRESOLVED pid %s level %s" % (t["pid"], t["level"]), flush=True)
            continue
        for arm in ARMS:
            for rep in range(N_REPS):
                cells.append({"tid": t["tid"], "level": t["level"], "pid": t["pid"], "name": fn,
                              "role": t["role"], "arm": arm, "rep": rep})
    rows, fails = [], []
    for c in cells:
        rp = os.path.join(ROWDIR, "%s_L%s_%s_%s_r%d.json" % (c["tid"], c["level"], c["pid"], c["arm"], c["rep"]))
        if os.path.exists(rp):
            os.remove(rp)
        cmd = [PY, os.path.abspath(__file__), "--child", c["tid"], c["level"], str(c["pid"]), c["name"],
               c["arm"], str(c["rep"]), rp]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        except subprocess.TimeoutExpired:
            fails.append({"cell": rp, "err": "timeout"})
            continue
        if not os.path.exists(rp):
            fails.append({"cell": rp, "err": (p.stderr or "")[-400:]})
            continue
        row = json.loads(open(rp).read().splitlines()[0])
        row.update({"role": c["role"], "declared_tid": c["tid"]})
        rows.append(row)

    ok = [r for r in rows if r.get("status") == "ok"]
    table = {}
    for r in ok:
        k = "%s/%s" % (r["tid"], r["arm"])
        e = table.setdefault(k, {"engines": [], "hashes": [], "names": []})
        e["engines"].append(r["engine"]["compute_argmax_name"])
        e["hashes"].append(r["out_hash"])
        e["names"].append(r["engine"].get("compute_names", []))
    summary_table = {}
    for k, v in table.items():
        summary_table[k] = {
            "n": len(v["hashes"]),
            "distinct_engine": len(set(v["engines"])),
            "distinct_hashes": len(set(v["hashes"])),
            "engine_counts": {n: v["engines"].count(n) for n in sorted(set(v["engines"]))},
            "hash_counts": {n: v["hashes"].count(n) for n in sorted(set(v["hashes"]))},
            "compute_name_sets": [sorted(set(s)) for s in v["names"]],
        }
    n_fail = len(fails) + sum(1 for r in rows if r.get("status") != "ok")
    nonfinite = [r for r in ok if not r.get("finite")]
    kill = n_fail > 4 or len(ok) < 44 or bool(nonfinite)
    d_c_tasks = [k for k in summary_table if k.endswith("/C") and summary_table[k]["distinct_engine"] >= 2]
    if kill:
        verdict, why = "KILL_INSTRUMENT_FIRED", "%d fails / %d ok / %d nonfinite" % (n_fail, len(ok), len(nonfinite))
    elif d_c_tasks and all(summary_table[k]["distinct_hashes"] == 1 for k in d_c_tasks):
        verdict, why = "ENGINE_DRAW_NO_BIT_PROPAGATION", "engine draw on %s with one output hash" % d_c_tasks
    elif d_c_tasks:
        verdict, why = "ENGINE_DRAW_PROPAGATES", "engine draw with hash change on %s" % d_c_tasks
    else:
        verdict, why = "ENGINE_STABLE", "no task shows engine draw on the compiled arm"

    s236 = os.path.join(RES, "s236_two_sided_repro_summary.json")
    k3 = None
    if os.path.exists(s236):
        prev = json.load(open(s236))
        k3 = {"s236_T1_C_engines": prev.get("arm_table", {}).get("T1/C1", {}).get("engines"),
              "s236_T1_C_engine_stable": prev.get("arm_table", {}).get("T1/C1", {}).get("engine_stable")}

    summary = {"prereg_sha": prereg_sha, "declared_tasks": TASKS_DECL, "arms": ARMS, "n_reps": N_REPS,
               "n_rows": len(rows), "n_ok": len(ok), "n_fail": n_fail, "verdict": verdict,
               "verdict_reason": why, "kill_instrument_fired": kill, "d_c_tasks": d_c_tasks,
               "arm_table": summary_table, "k3_s236_tieout": k3, "fails": fails[:8],
               "rows": [{k: r.get(k) for k in ("tid", "arm", "rep", "status", "out_hash", "engine", "finite")}
                        for r in rows]}
    with open(OUT, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    with open(SUM, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps({k: summary[k] for k in ("verdict", "verdict_reason", "n_ok", "n_fail",
                                              "kill_instrument_fired", "d_c_tasks", "k3_s236_tieout")}, indent=1))
    for k in sorted(summary_table):
        print(k, "D_engine=", summary_table[k]["distinct_engine"], "D_hash=", summary_table[k]["distinct_hashes"],
              summary_table[k]["engine_counts"])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(*sys.argv[2:])
    else:
        parent()
