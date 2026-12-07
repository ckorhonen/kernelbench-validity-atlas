#!/usr/bin/env python
"""s184_arm.py — one cell of the duplicate-id repair (s184) and the workspace-ceiling axis (s185).

PREREG (frozen before any row; parents carry the full protocol).

Executes exactly one reference call for one task, addressed by (level, problem_id) rather than problem_id alone,
in a FRESH process, and reports:
  * evaluator-exact per-element statistic rho_pe = max_elements |A-R| / (g + g|R|), frac_pe, n_over;
  * the s71 aggregate statistic rho_proxy = max|A-R| / (g + g*max|R|);
  * engine names from torch.profiler, top-1 and engine candidates;
  * environment fingerprint and the memory ceiling actually achieved.

Anchors: fp64 model output at seed 1234, computed by the parent, stored per (level, problem_id) as
/tmp/s184_anchors/L{level}_{pid}.npy — the defect this file repairs is that s183/s183b keyed anchors and tasks by
problem_id only, so level2/74 and level2/79 were measured against their level1 twins.

Arms (seed 1234, cudnn tf32 on, matmul tf32 off, benchmark off, deterministic off — the s180/s181 configuration):
  b0   : no memory ceiling (baseline; reproduces the s183b cell for the same key)
  ws8  : hold a dummy tensor so that cudaMemGetInfo free memory is ~8 GiB before the measured call
  ws2  : hold a dummy tensor so that free memory is ~2 GiB before the measured call
The dummy is allocated AFTER model and inputs (so the ceiling applies to cuDNN's workspace query, not to the
task's own tensors) and released only after the measured call. If free memory is already below the target the
dummy is 0 and the cell records constrained=false.
"""
import glob
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch

KB = os.path.expanduser("~/kernelbench/KernelBench/KernelBench")
ANCHOR_DIR = os.environ.get("S184_ANCHOR_DIR", "/tmp/s184_anchors")
ARMS = {"b0": None, "ws8": 8 << 30, "ws2": 2 << 30}


def find_task(level, pid):
    p = os.path.join(KB, "level%d" % level, "%d_*.py" % pid)
    hits = sorted(glob.glob(p))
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
        names = []
        for e in prof.key_averages():
            if e.device_type == torch.autograd.DeviceType.CUDA and e.key != "cudaLaunchKernel":
                names.append(e.key)
        return names
    except Exception as ex:
        return ["PROFILER_FAILED:%s" % type(ex).__name__]


def is_engine(name):
    n = name.lower()
    if any(t in n for t in ("elementwise", "copy", "memset", "nhwc", "nchw", "reduce", "pool",
                            "batch_norm", "scan", "triu", "cat", "fill", "clamp", "gelu", "elu",
                            "leaky", "dot_kernel", "add", "mul")):
        return False
    return any(t in n for t in ("conv", "gemm", "sgemm", "xmma", "cutlass", "winograd", "implicit", "magma",
                                "cudnn", "cublas", "wgrad", "dgrad", "fprop"))


def metrics(a0, anchor, gates=(1e-4, 1e-3, 1e-2, 1e-1)):
    a = a0.reshape(-1).double()
    x = anchor.reshape(-1)
    n = int(a.numel())
    out = {}
    for g in gates:
        out["%g" % g] = {"n_over_pe": 0, "rho_pe": 0.0, "rho_proxy": 0.0}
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
        del aa, xx, dd, thr
    for g in gates:
        out["%g" % g]["frac_pe"] = out["%g" % g]["n_over_pe"] / n
        out["%g" % g]["rho_proxy"] = max_dev / (g + g * max_ref) if max_ref > 0 else float("inf")
    return out, n, max_dev, max_ref


def main():
    level = int(sys.argv[1])
    pid = int(sys.argv[2])
    arm = sys.argv[3]
    outpath = sys.argv[4]
    ceiling = ARMS[arm]
    rec = {"level": level, "problem_id": pid, "arm": arm, "status": None}
    t0 = time.time()
    try:
        torch.cuda.init()
        path = find_task(level, pid)
        mod = load_task(path)
        torch.manual_seed(1234)
        model = mod.Model(*mod.get_init_inputs()).cuda()
        inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in mod.get_inputs()]
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False
        free0, _ = torch.cuda.mem_get_info()
        rec.update({"cudnn_benchmark": False, "cudnn_deterministic": False,
                    "free_mem_gb_before_dummy": round(free0 / 2**30, 2),
                    "torch": torch.__version__, "cuda": torch.version.cuda,
                    "cudnn": torch.backends.cudnn.version(),
                    "device": torch.cuda.get_device_name(0),
                    "sm": "%d.%d" % (torch.cuda.get_device_properties(0).major,
                                     torch.cuda.get_device_properties(0).minor)})
        dummy = None
        if ceiling is not None and free0 > ceiling:
            n_el = int((free0 - ceiling) // 4) - (1 << 20)
            if n_el > 0:
                dummy = torch.empty(n_el, dtype=torch.float32, device="cuda")
        free1, _ = torch.cuda.mem_get_info()
        rec["free_mem_gb_measured"] = round(free1 / 2**30, 2)
        rec["dummy_elems"] = int(dummy.numel()) if dummy is not None else 0
        rec["constrained"] = bool(ceiling is not None and free1 <= ceiling * 1.05)
        a0 = run(model, inputs, torch.float32)
        names = engine_names(lambda: run(model, inputs, torch.float32))
        rec["engine_names"] = names[:8]
        rec["engine_candidates"] = [n for n in names if is_engine(n)][:4]
        rec["top1"] = names[0] if names else None
        anchor = torch.from_numpy(np.load(os.path.join(ANCHOR_DIR, "L%d_%d.npy" % (level, pid)))).cuda()
        gates, n, max_dev, max_ref = metrics(a0, anchor)
        rec.update({"status": "ok", "n_total": n, "max_dev": max_dev, "max_ref": max_ref,
                    "gates": gates, "wall_s": round(time.time() - t0, 1)})
        del dummy
    except Exception as ex:
        rec.update({"status": "error", "error": "%s:%s" % (type(ex).__name__, str(ex)[:200]),
                    "wall_s": round(time.time() - t0, 1)})
    with open(outpath, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    g = (rec.get("gates") or {}).get("0.0001") or {}
    print(json.dumps({"L": level, "pid": pid, "arm": arm, "status": rec.get("status"),
                      "rho_pe": g.get("rho_pe"), "rho_proxy": g.get("rho_proxy"),
                      "free_gb": rec.get("free_mem_gb_measured"), "constr": rec.get("constrained")}),
          rec.get("engine_candidates"), flush=True)


if __name__ == "__main__":
    main()
