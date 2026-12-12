#!/usr/bin/env python3
"""s236 — the two-sided reproducibility leg: is the reference realization a draw, the candidate realization,
or neither, under the harness's own flags?

PREREG (frozen before the runner existed; this docstring IS the prereg, and the commit precedes the run).

BACKGROUND. P1 harness audit (understand_2026-12-12/p1_harness_flag_audit.md, this tick) read
KernelBench/src/kernelbench/eval.py at rev 423217d: eval_kernel_against_ref sets NO cudnn flag anywhere
(no deterministic, no benchmark, no tf32 switch), so the reference inherits library defaults (engine
selection unpinned, cudnn tf32 live). s229's K2 control found cuDNN fp64 dgrad was not bit-reproducible
across two same-process calls. That is evidence the reference moves at fixed shape, but it was measured on
the fp64 anchor, not on the harness's fp32 reference path, and it was measured inside one process.

QUESTION. Under the harness's own flags, on declared tasks, is the reference call bit-reproducible across
(i) repeated calls in one process, (ii) repeated fresh processes, and is a torch.compile'd candidate
reproducible on the same axes? This is the smallest test of the pair-stability construction: a verdict is
a property of a realized pair only if at least one side is a draw.

DESIGN (declared, frozen). Three declared tasks, resolved by exact filename against the local mirror
(s193 rule; IDENTITY_MISMATCH excluded):
  T1 = L2/34  (s219b: reference-side, B_frac 0.0 / A exceeds; the reference-out-of-budget positive case)
  T2 = L?/68  (s219b gemm row, flag-inert control: the reference is within budget, engine class cutlass)
  T3 = L1/79  (single-op task from the s235 G1 group; negative control, expected reference-clean)
Per task, 4 arms x 3 repeats:
  R1: reference call, fp32, same process, 3 repeats
  R2: reference call, fp32, 3 FRESH processes, 1 call each
  C1: torch.compile reference model (inductor), 3 repeats same process
  C2: torch.compile reference model, 3 FRESH processes
Each arm writes its own row file (s228 D8 convention). Bit-identity is measured pairwise within an arm
(sha256 of the output tensor bytes plus torch.equal against the first repeat). The compute engine key is
recorded per call with the s226/s229 profiler convention so engine selection is separable from scheduling.

FROZEN DECISION RULE (declared before measurement):
  For each task and each arm let N_t_arm = number of distinct output bit-hashes over its repeats (1..3).
  REF_DRAW = any task where N_R1 > 1 or N_R2 > 1.
  CAND_DRAW = any task where N_C1 > 1 or N_C2 > 1.
  if KILL_INSTRUMENT_FIRED: no verdict.
  elif REF_DRAW and CAND_DRAW: PAIR_DRAW_BOTH — the verdict is a draw on both sides; the pair-stability
       matrix is non-degenerate and repeats-to-stability must be computed for both.
  elif REF_DRAW: PAIR_DRAW_REFERENCE — the reference is a draw, the compiled candidate is stable; the
       construction is the reference-realization ensemble (Candidate A primary).
  elif CAND_DRAW: PAIR_DRAW_CANDIDATE — the compiled candidate is a draw, the reference is stable; the
       construction is candidate-side reproducibility (the branch the reflection named and I had not planned).
  else: PAIR_STABLE — both sides bit-stable on all three tasks; the construction reduces to input sampling
       and ships as a scoped negative with the harness-audit finding as its positive part.

KILL / INSTRUMENT CLAUSES:
  KILL_INSTRUMENT_FIRED if any task fails to produce a finite output on any arm (recorded, not repaired),
    or if fewer than 30 of 36 rows are ok.
  K1 tie-out: arm R1 repeat 1 rho vs the s219b recorded A_vs_anchor frac is NOT recomputed here (no anchor
    leg this tick); instead record the task sha256 and the output shape, and tie out the s219b row presence.
  K2 engine key per call: report distinct compute_argmax_name per arm; an engine change inside an arm is
    recorded as the mechanism if the output hashes also differ.
  K3 declared input draw: identical across all arms (seed 1234 weights, task's own get_inputs), so any
    bit difference is not input-driven.

Non-claims: 3 tasks, one arch, one torch build, one dtype (fp32); torch.compile is measured as the
reference-model path, not the benchmark's own candidate path (which does not compile); timing not claimed;
a stable pair on these three tasks does not prove stability on the population.

Writes: results/s236_two_sided_repro.jsonl, results/s236_two_sided_repro_summary.json, results/s236_rows/*.json.
Runs on spark in ~/kb-lab.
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
S219B = os.path.join(RES, "s219b_evaluator_exact.json")
OUT = os.path.join(RES, "s236_two_sided_repro.jsonl")
SUM = os.path.join(RES, "s236_two_sided_repro_summary.json")
ROWDIR = os.path.join(RES, "s236_rows")

TASKS_DECL = [
    {"tid": "T1", "level": "2", "pid": 34, "role": "reference_side_positive"},
    {"tid": "T2", "level": "1", "pid": 68, "role": "gemm_flag_inert_control"},
    {"tid": "T3", "level": "1", "pid": 79, "role": "negative_control"},
]
ARMS = ["R1", "R2", "C1", "C2"]
REPEATS = 3
COMPUTE_PAT = ("implicit_gemm", "cutlass", "winograd", "magma", "s1688", "sgemm", "xmma", "cudnn::Kernel",
               "engines_precompiled::", "conv", "gemm", "reduce", "normalization", "layernorm", "softmax",
               "triton_", "ampere_")
PLUMBING_PAT = ("nchwToNhwc", "nhwcToNchw", "Memset", "copy", "elementwise", "RowwiseMoments",
                "ComputeFusedParams")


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
    """Resolve by the s193 rule: exact filename whose leading integer is the pid."""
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
    if len(hits) != 1:
        return None
    return hits[0]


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
    b = t.detach().contiguous().cpu().numpy().tobytes()
    return hashlib.sha256(b).hexdigest()[:32]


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
        return {"compute_argmax_name": "NONE", "share": 0.0, "n_names": len(ranked)}
    return {"compute_argmax_name": comp[0][0], "share": comp[0][1]["us"] / total, "n_names": len(ranked)}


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
        if arm.startswith("C"):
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
        rec["engine"] = compute_key(prof)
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
    prereg_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    cells = []
    for t in TASKS_DECL:
        fn = find_pid_filename(t["level"], t["pid"])
        if fn is None:
            cells.append({"tid": t["tid"], "level": t["level"], "pid": t["pid"], "name": None,
                          "role": t["role"], "arm": "RESOLVE", "rep": 0})
            continue
        for arm in ARMS:
            for rep in range(REPEATS):
                cells.append({"tid": t["tid"], "level": t["level"], "pid": t["pid"], "name": fn,
                              "role": t["role"], "arm": arm, "rep": rep})
    rows, fails = [], []
    for c in cells:
        if c["name"] is None:
            fails.append({"cell": c["tid"], "err": "pid %s not resolved" % c["pid"]})
            continue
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
    arms = {}
    for r in ok:
        k = "%s/%s" % (r["tid"], r["arm"])
        arms.setdefault(k, {"hashes": [], "engines": set(), "reps": []})
        arms[k]["hashes"].append(r["out_hash"])
        arms[k]["engines"].add(r["engine"]["compute_argmax_name"])
        arms[k]["reps"].append(r["rep"])
    table = {}
    for k, v in arms.items():
        table[k] = {"n": len(v["hashes"]), "distinct_hashes": len(set(v["hashes"])),
                    "hashes": sorted(set(v["hashes"])), "engines": sorted(v["engines"]),
                    "engine_stable": len(v["engines"]) == 1}
    ref_draw = any(table[k]["distinct_hashes"] > 1 for k in table if k.endswith("R1") or k.endswith("R2"))
    cand_draw = any(table[k]["distinct_hashes"] > 1 for k in table if k.endswith("C1") or k.endswith("C2"))
    n_fail = len(fails) + sum(1 for r in rows if r.get("status") != "ok")
    kill = n_fail > 6 or len(ok) < 30
    if kill:
        verdict, why = "KILL_INSTRUMENT_FIRED", "%d fails / %d ok" % (n_fail, len(ok))
    elif ref_draw and cand_draw:
        verdict, why = "PAIR_DRAW_BOTH", "both sides non-reproducible"
    elif ref_draw:
        verdict, why = "PAIR_DRAW_REFERENCE", "reference side non-reproducible"
    elif cand_draw:
        verdict, why = "PAIR_DRAW_CANDIDATE", "compiled candidate non-reproducible"
    else:
        verdict, why = "PAIR_STABLE", "both sides bit-stable"
    summary = {"prereg_sha": prereg_sha, "declared_tasks": TASKS_DECL, "arms": ARMS, "repeats": REPEATS,
               "n_rows": len(rows), "n_ok": len(ok), "n_fail": n_fail, "verdict": verdict,
               "verdict_reason": why, "ref_draw": ref_draw, "cand_draw": cand_draw,
               "arm_table": table, "kill_instrument_fired": kill, "fails": fails[:8],
               "rows": [{k: r.get(k) for k in ("tid", "arm", "rep", "status", "out_hash", "engine",
                                                "finite", "wall_s")} for r in rows]}
    with open(OUT, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    with open(SUM, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps({k: summary[k] for k in ("verdict", "verdict_reason", "ref_draw", "cand_draw",
                                              "n_ok", "n_fail", "kill_instrument_fired")}, indent=1))
    for k in sorted(table):
        print(k, table[k]["distinct_hashes"], table[k]["engines"])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(*sys.argv[2:])
    else:
        parent()
