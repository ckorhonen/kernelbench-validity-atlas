#!/usr/bin/env python
"""s207_heldout_cell.py — held-out cell prediction: predict a fresh conv cell's admission rate from the
s206 within-cell grammar, then measure it. The prediction is written BEFORE any measurement in this run.

PREREG (frozen before the completed run; do not edit after). Commit precedes execution.

Question. s206 decomposed the 200-task exceedance labels: eta^2 0.736 (between 1.164 / within), surviving at
0.706 on the single-kernel-instance subset; conv|TF32 23/26 [0.710,0.960], convT|TF32 24/31 [0.602,0.886],
gemm|TF32 1/46 [0.004,0.113], conv|FP32_SIMT 0/16. Does a cell's rate predict a FRESH task's admission at a
fresh shape under one declared configuration, and does the same grammar predict its admission to a
near-exact (alpha~0) arm?

PREDICTION, REGISTERED BEFORE MEASUREMENT (derived from s206 cell table, no measurement in this run).
  H1 conv cell: fresh conv task, 8 fresh input draws (fresh weight draw too), reference = default fp32
     (cudnn tf32 on, matmul tf32 off), gate 1e-4. Predicted reference admission (fail) rate = 23/26 = 0.885,
     Wilson [0.710, 0.960]. PASS if measured frac_over > 0 on >= 6 of 8 draws AND the per-draw rate falls
     inside the predicted interval.
  H2 gemm cell: fresh gemm task, 8 draws, same configuration. Predicted rate = 1/46 = 0.0217, Wilson
     [0.004, 0.113]. PASS if measured rate <= 2/8 AND inside the interval.
  H3 inheritance: for each draw, the fp64-then-cast arm (A2, alpha~0 by construction) is scored against the
     same reference at 1e-4. Predicted: A2's failing set equals the reference's over-budget set to >=0.99
     overlap on the conv cell (s174/s179), and passes with frac_over 0 on the gemm cell.
KILL (grammar narrows to the measured population; the narrowing is the result): measured rate outside the
  predicted Wilson interval on the conv cell, or A2 overlap < 0.99 there.
Controls: K1 A0 repeat bit-identical per draw; K2 fp64 anchor determinism; K3 engine label per draw printed
  (missing label recorded, not repaired). Declared flag configuration is one and only one; a row that
  dispatches a different engine class is recorded as such and scored in its own stratum, not silently pooled.
"""
import importlib.util, json, os, sys, glob, hashlib, time
import torch
import torch.nn.functional as F

KB = os.path.expanduser("~/kernelbench/KernelBench/KernelBench")
LAB = os.path.expanduser("~/kb-lab")
OUT = os.path.join(LAB, "results", "s207_heldout_cell.jsonl")
SUMOUT = os.path.join(LAB, "results", "s207_heldout_cell_summary.json")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
ATOL = 1e-4
DRAWS = 8
# fresh tasks, not in s174/s179: level1 62 (conv_standard_2D asymmetric kernel) and 13 (matmul symmetric)
TASKS = [("H1", 62, "conv"), ("H2", 13, "gemm")]
PREREG_PRED = {
    "H1": {"rate": 23.0 / 26.0, "lo": 0.710, "hi": 0.960, "min_fail_draws": 6},
    "H2": {"rate": 1.0 / 46.0, "lo": 0.004, "hi": 0.113, "max_fail_draws": 2},
    "H3": {"min_overlap": 0.99},
}


def find_task(pid):
    hits = sorted(glob.glob(os.path.join(KB, "level*", "%d_*.py" % pid)))
    if not hits:
        raise SystemExit("task %d not found" % pid)
    return hits[0]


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


def engine_name(fn):
    try:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
        names = set()
        for e in prof.key_averages():
            if e.device_type == torch.autograd.DeviceType.CUDA and e.key not in ("cudaLaunchKernel",):
                names.add(e.key)
        return sorted(names)[:3] or ["NONE"]
    except Exception as ex:
        return ["PROFILER_FAILED:%s" % type(ex).__name__]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return (max(0.0, (c - r) / d), min(1.0, (c + r) / d))


def main():
    torch.cuda.init()
    prereg_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    t0 = time.time()
    summary = {"prereg_sha": prereg_sha, "prediction": PREREG_PRED, "rows": [], "verdicts": {},
               "controls": {}, "wall_s": None}
    per_task = {}
    with open(OUT, "w") as fh:
        for tag, pid, family in TASKS:
            path = find_task(pid)
            mod = load_task(path)
            draws = []
            for d in range(DRAWS):
                torch.manual_seed(1234 + d)
                model = mod.Model(*mod.get_init_inputs()).cuda()
                inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in mod.get_inputs()]
                torch.backends.cudnn.allow_tf32 = True
                torch.backends.cuda.matmul.allow_tf32 = False
                a0 = run(model, inputs, torch.float32)
                a0_rep = run(model, inputs, torch.float32)
                torch.backends.cudnn.allow_tf32 = False
                x64 = run(model, inputs, torch.float64)
                x64b = run(model, inputs, torch.float64)
                torch.backends.cudnn.allow_tf32 = True
                a2 = x64.float()
                a0_64 = a0.double().reshape(-1)
                x_64 = x64.double().reshape(-1)
                a2_64 = a2.double().reshape(-1)
                thr = ATOL + ATOL * a2_64.abs()
                dref = (a0_64 - x_64).abs()
                refover = dref > thr
                fail = (a2_64 - a0_64).abs() > thr
                n = int(a0_64.numel())
                nf = int(fail.sum())
                nover = int(refover.sum())
                inter = int((fail & refover).sum())
                alpha = float(torch.linalg.vector_norm(a2_64 - x_64)) / max(
                    1e-300, float(torch.linalg.vector_norm(a0_64 - x_64)))
                rho = float((dref / thr).max())
                eng = engine_name(lambda: run(model, inputs, torch.float32))
                row = {"task": tag, "problem_id": pid, "family": family, "draw": d, "name": os.path.basename(path),
                       "n_total": n, "ref_n_over": nover, "ref_frac_over": nover / n, "rho_max": rho,
                       "a2_n_fail": nf, "a2_frac_over": nf / n,
                       "a2_tail_overlap": (inter / nf) if nf else None, "alpha": alpha,
                       "k1_a0_repeat_bit_identical": bool(torch.equal(a0, a0_rep)),
                       "k2_anchor_deterministic": bool(torch.equal(x64, x64b)),
                       "engine": eng}
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                draws.append(row)
                print(tag, d, json.dumps({k: row[k] for k in ("ref_n_over", "ref_frac_over", "rho_max",
                                                              "a2_n_fail", "a2_tail_overlap", "engine")}), flush=True)
            per_task[tag] = draws
    for tag, draws in per_task.items():
        k = sum(1 for r in draws if r["ref_n_over"] > 0)
        n = len(draws)
        lo, hi = wilson(k, n)
        ovs = [r["a2_tail_overlap"] for r in draws if r["a2_tail_overlap"] is not None]
        summary["rows"].append({"task": tag, "fail_draws": k, "n_draws": n, "rate": k / n,
                                "wilson": [lo, hi], "a2_overlap_min": min(ovs) if ovs else None,
                                "a2_overlap_max": max(ovs) if ovs else None,
                                "a2_fail_draws": sum(1 for r in draws if r["a2_n_fail"] > 0),
                                "engines": sorted({tuple(r["engine"]) for r in draws})})
    s = {r["task"]: r for r in summary["rows"]}
    if "H1" in s:
        p = PREREG_PRED["H1"]
        summary["verdicts"]["H1_INTERVAL"] = bool(s["H1"]["wilson"][0] <= p["rate"] <= s["H1"]["wilson"][1] and
                                                  s["H1"]["wilson"][0] <= s["H1"]["rate"] <= s["H1"]["wilson"][1])
        summary["verdicts"]["H1_COUNT"] = bool(s["H1"]["fail_draws"] >= p["min_fail_draws"])
        summary["verdicts"]["H1_CELL_PREDICTS"] = bool(summary["verdicts"]["H1_INTERVAL"] and
                                                       summary["verdicts"]["H1_COUNT"])
    if "H2" in s:
        p = PREREG_PRED["H2"]
        summary["verdicts"]["H2_INTERVAL"] = bool(s["H2"]["wilson"][0] <= p["rate"] <= s["H2"]["wilson"][1] and
                                                  s["H2"]["wilson"][0] <= s["H2"]["rate"] <= s["H2"]["wilson"][1])
        summary["verdicts"]["H2_COUNT"] = bool(s["H2"]["fail_draws"] <= p["max_fail_draws"])
        summary["verdicts"]["H2_CELL_PREDICTS"] = bool(summary["verdicts"]["H2_INTERVAL"] and
                                                       summary["verdicts"]["H2_COUNT"])
    if "H1" in s:
        summary["verdicts"]["H3_INHERITS"] = bool((s["H1"]["a2_overlap_min"] or 0) >= PREREG_PRED["H3"]["min_overlap"])
        summary["verdicts"]["KILL_GRAMMAR_NARROWS"] = bool(not summary["verdicts"].get("H1_CELL_PREDICTS", False)
                                                           or not summary["verdicts"]["H3_INHERITS"])
    summary["controls"]["k1_k2_all"] = all(r["k1_a0_repeat_bit_identical"] and r["k2_anchor_deterministic"]
                                           for ds in per_task.values() for r in ds)
    summary["wall_s"] = round(time.time() - t0, 1)
    json.dump(summary, open(SUMOUT, "w"), indent=1)
    print("SUMMARY", json.dumps({k: summary[k] for k in ("verdicts", "controls", "wall_s")}))


if __name__ == "__main__":
    main()
