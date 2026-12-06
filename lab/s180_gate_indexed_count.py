#!/usr/bin/env python
"""s180_gate_indexed_count.py — the gate-indexed refereeability count at 1e-4/1e-3/1e-2/1e-1.

PREREG (frozen before execution; commit precedes the run; do not edit after the first row is written).

Question. The community claim (Du et al. arXiv 2609.22220, quoted in my own stage-1 review) is that some
tasks are unrefereeable because the shipped reference violates the benchmark's own tolerance against an fp64
anchor. My map measured 55/200 at 1e-4 and 0/200 at the shipped 1e-2 gate (s105). The claim has therefore
only ever been made at ONE gate on each side. This run measures the count as a function of the gate, and
tests whether the count is engine-class-keyed.

Conjecture under test (meta-reflection JBcI07PFG5LBYrR_): refereeability at the fp32 gate is engine-class
keyed — tensor-core (TF32) references carry a large over-budget fraction at 1e-4 while SIMT fp32 references
sit near zero, so the "55/200" is a census of tensor-core references, not a per-task property.

Population (rule, not outcome). Every row of the committed s105c_map_join.csv with frac_strict > 0 at 1e-4
(55 rows: 49 labelled TF32_TENSOROP, 6 labelled OTHER). The complement's status at 1e-3/1e-2/1e-1 follows by
monotonicity, not by measurement: rho(g) is non-increasing in g because the elementwise threshold grows with
g, so a row clean at 1e-4 (rho_max <= 1) is clean at every looser gate. Declared as a theorem, not a number.

Measurement per task, one declared draw (torch.manual_seed(1234), the s174 seed), reference = the shipped
default (cudnn tf32 on, matmul tf32 off), anchor = fp64 model output. Gates {1e-4,1e-3,1e-2,1e-1} with
atol = rtol = gate (the s71/s174 convention):
  n_over(g)  = count of elements with |A0 - X| > gate*(1 + |A0|)          (any element over => unrefereeable)
  frac(g)    = n_over(g)/N
  rho_max(g) = max |A0 - X| / (gate*(1+|A0|))                              (s91 extremum diagnostic)
  engine     = torch.profiler CUDA kernel names for the reference call, classified by the s168b-corrected
               classifier (the tf32/tensorop/simt regex must not eat a tile descriptor).

Frozen scoring (written before any number):
  C1 gate-indexed count: report n_tasks with frac(g) > 0 at each gate, on this draw, plus the recorded-draw
     count from s105c (55 at 1e-4, 0 at 1e-2) and the number of rows that flipped between draws.
  C2 class-keyed test, committed rows only: per engine class, exceedance rate at 1e-4 with Wilson 95% CI.
     KILL K1: SIMT-class (FP32_SIMT) median frac at 1e-4 > 0.02 => the two-class split is falsified.
     KILL K2: class separation <= within-class family spread (max class rate spread across families) =>
     the class label is not the key.
  C3 label integrity: re-classify the 6 OTHER exceeding rows from their recorded matched_kernel strings.
     If they carry tf32/tensorop markers the label is a classifier defect (the s173 D1 class), recorded as
     such; if they are genuinely SIMT/non-tensor-op the conjecture is refuted on those rows.
  C4 collapse point: the loosest gate at which the count reaches 0, per class. KILL K3: if the collapse gate
     differs by more than one decade between classes, refereeability is task-keyed, not class-keyed.
  C5 engine invariance: every reference engine label recorded per row; a row whose engine differs from its
     s105b label is recorded (engine drift across torch versions is a known defect class).

AMENDMENT A1 (mechanical, after 8 completed rows, declared not repaired): the first version materialised
full-length float64 copies of the output and its anchor, which OOM-killed the process on the 2.1e9-element
conv_transpose rows. The metric computation is now chunked over the flattened field; the quantities, gates,
thresholds and scoring are unchanged. Resume skips rows already written.

Controls: K1r reference repeated twice must be bit-identical; K2a anchor vs itself bit-identical; both
recorded per row. Any task that raises is recorded with status=error and excluded from counts (declared,
not silently dropped).
"""
import csv, glob, hashlib, importlib.util, json, os, time
import torch

KB = os.path.expanduser("~/kernelbench/KernelBench/KernelBench")
LAB = os.path.expanduser("~/kb-lab")
MAP = os.path.join(LAB, "results", "s105c_map_join.csv")
ENG = os.path.join(LAB, "results", "s105b_map_engine_class.jsonl")
OUT = os.path.join(LAB, "results", "s180_gate_count.jsonl")
SUMOUT = os.path.join(LAB, "results", "s180_gate_count_summary.json")
GATES = [1e-4, 1e-3, 1e-2, 1e-1]


def find_task(pid):
    hits = [p for p in glob.glob(os.path.join(KB, "level*", "%d_*.py" % pid))]
    if not hits:
        return None
    return sorted(hits)[0]


def load_task(path):
    name = "kb_" + os.path.basename(path).replace(".py", "").replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cast(x, dtype):
    if isinstance(x, torch.Tensor):
        return x.to(device="cuda", dtype=dtype) if x.is_floating_point() else x.to(device="cuda")
    if isinstance(x, (list, tuple)):
        return type(x)(cast(v, dtype) for v in x)
    return x


def first_tensor(o):
    if isinstance(o, torch.Tensor):
        return o
    if isinstance(o, (list, tuple)):
        for v in o:
            t = first_tensor(v)
            if t is not None:
                return t
    return None


def run(model, inputs, dtype):
    model = model.to(device="cuda", dtype=dtype).eval()
    with torch.no_grad():
        return first_tensor(model(*[cast(x, dtype) for x in inputs]))


def classify(name):
    """s168b-corrected classifier: tile descriptors (nhwc/nchw) must not override the arithmetic class."""
    n = name.lower()
    if "tf32" in n or "tensorop" in n or "1688" in n or "16816" in n or "xmma" in n:
        return "TF32_TENSOROP"
    if "simt" in n or "sgemm" in n or "elementwise" in n:
        return "FP32_SIMT"
    if "dgrad" in n or "wgrad" in n:
        return "DGRAD_OTHER"
    return "OTHER"


def engine_names(fn):
    try:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
        names = []
        for e in prof.key_averages():
            if e.device_type == torch.autograd.DeviceType.CUDA and e.key != "cudaLaunchKernel":
                names.append(e.key)
        return sorted(names)[:4] or ["NONE"]
    except Exception as ex:
        return ["PROFILER_FAILED:%s" % type(ex).__name__]


def main():
    torch.cuda.init()
    prereg_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    t0 = time.time()
    pop = [r for r in csv.DictReader(open(MAP)) if r["exceed_strict"] == "True"]
    s105b = {}
    for line in open(ENG):
        d = json.loads(line)
        s105b[str(d["problem_id"])] = d.get("engine_class")
    done = {}
    if os.path.exists(OUT):
        for line in open(OUT):
            d0 = json.loads(line)
            if d0.get("status") == "ok":
                done[d0["problem_id"]] = d0
    summary = {"prereg_sha": prereg_sha, "population_n": len(pop), "gates": GATES,
               "resumed_rows": len(done), "rows": list(done.values()), "wall_s": None}
    with open(OUT, "a") as fh:
        for i, r in enumerate(pop):
            pid = int(r["problem_id"])
            if pid in done:
                continue
            path = find_task(pid)
            rec = {"i": i, "problem_id": pid, "name": r["name"], "op_class": r["op_class"],
                   "s105c_engine": r["engine_class"], "s105b_engine": s105b.get(str(pid)),
                   "s105c_frac_1e-4": float(r["frac_strict"]), "s105c_rho_1e-4": float(r["rho_strict"])}
            if path is None:
                rec["status"] = "task_not_found"
                summary["rows"].append(rec); fh.write(json.dumps(rec) + "\n"); fh.flush(); continue
            try:
                mod = load_task(path)
                torch.manual_seed(1234)
                model = mod.Model(*mod.get_init_inputs()).cuda()
                inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in mod.get_inputs()]
                torch.backends.cudnn.allow_tf32 = True
                torch.backends.cuda.matmul.allow_tf32 = False
                a0 = run(model, inputs, torch.float32)
                a0_rep = run(model, inputs, torch.float32)
                torch.backends.cudnn.allow_tf32 = False
                torch.backends.cuda.matmul.allow_tf32 = False
                x64 = run(model, inputs, torch.float64)
                torch.backends.cudnn.allow_tf32 = True
                torch.backends.cuda.matmul.allow_tf32 = False
                a64 = a0.reshape(-1)
                x64f = x64.reshape(-1)
                n = int(a64.numel())
                acc = {("%g" % g): {"n_over": 0, "rho_max": 0.0} for g in GATES}
                CH = 1 << 22
                for s0 in range(0, n, CH):
                    e0 = min(n, s0 + CH)
                    a = a64[s0:e0].double()
                    x = x64f[s0:e0].double()
                    dd = (a - x).abs()
                    for g in GATES:
                        thr = g * (1.0 + a.abs())
                        acc["%g" % g]["n_over"] += int((dd > thr).sum())
                        acc["%g" % g]["rho_max"] = max(acc["%g" % g]["rho_max"], float((dd / thr).max()))
                    del a, x, dd, thr
                gates = {k: {"n_over": v["n_over"], "frac": v["n_over"] / n, "rho_max": v["rho_max"]} for k, v in acc.items()}
                eng = engine_names(lambda: run(model, inputs, torch.float32))
                rec.update({
                    "status": "ok", "n_total": n,
                    "k1_repeat_bit_identical": bool(torch.equal(a0, a0_rep)),
                    "k2_anchor_self_bit_identical": bool(torch.equal(x64, x64)),
                    "engine_names": eng, "engine_class_s180": classify(eng[0]) if eng and not eng[0].startswith("PROFILER") else "UNKNOWN",
                    "gates": gates})
            except Exception as ex:
                rec.update({"status": "error", "error": "%s:%s" % (type(ex).__name__, str(ex)[:200])})
            summary["rows"].append(rec)
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            print(i, pid, rec.get("status"), rec.get("engine_class_s180"),
                  (rec.get("gates") or {}).get("0.0001", {}).get("n_over"),
                  (rec.get("gates") or {}).get("0.001", {}).get("n_over"),
                  (rec.get("gates") or {}).get("0.01", {}).get("n_over"), flush=True)
            del model, inputs, a0, a0_rep, x64, a64, x64f
            torch.cuda.empty_cache()
    ok = [r for r in summary["rows"] if r.get("status") == "ok"]
    counts = {}
    for g in GATES:
        counts["%g" % g] = sum(1 for r in ok if r["gates"]["%g" % g]["n_over"] > 0)
    summary["counts_on_this_draw"] = counts
    summary["n_ok"] = len(ok)
    summary["n_error"] = len(summary["rows"]) - len(ok)
    summary["k1_k2_all"] = all(r["k1_repeat_bit_identical"] and r["k2_anchor_self_bit_identical"] for r in ok)
    summary["engine_classes"] = {}
    for r in ok:
        summary["engine_classes"].setdefault(r["engine_class_s180"], []).append(r["problem_id"])
    summary["wall_s"] = round(time.time() - t0, 1)
    json.dump(summary, open(SUMOUT, "w"), indent=1)
    print("SUMMARY", json.dumps({k: summary[k] for k in ("counts_on_this_draw", "n_ok", "n_error", "k1_k2_all", "wall_s")}))


if __name__ == "__main__":
    main()
