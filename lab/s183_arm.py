#!/usr/bin/env python
"""s183_arm.py — one cell of the s183 benchmark/deterministic discriminator (and of the s183b definition count).

PREREG (frozen before any row; parent scripts carry the full protocol).

Executes exactly one reference call for one task under one declared dispatch-configuration arm, in a FRESH
process, and reports:
  * evaluator-exact per-element statistic: rho_pe = max over elements of |A-R| / (g + g|R|), frac_pe;
  * the s71 aggregate statistic: rho_proxy = max|A-R| / (g + g*max|R|), frac_proxy (this is the statistic s71's
    chunked/aggregate path wrote into the recorded map for large tensors; measuring it here lets the recorded
    definition be identified per row instead of assumed);
  * engine names from torch.profiler;
  * the environment fingerprint (torch, cuda, cuDNN, driver, flags).

Arms (seed 1234, cudnn tf32 on, matmul tf32 off — the s180/s181 configuration):
  b0   : cudnn.benchmark = False, cudnn.deterministic = False  (the s180/s181 baseline)
  b1   : cudnn.benchmark = True, deterministic = False; ONE warm call runs cuDNN's exhaustive search, then the
         measured call uses the plan that search selected (the mode axis).
  b0d  : cudnn.benchmark = False, cudnn.deterministic = True   (deterministic-algorithm axis)
  b0r  : identical to b0, separate process (the process band).

Nothing is scored here; the parent applies the frozen clauses.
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
ANCHOR_DIR = os.environ.get("S183_ANCHOR_DIR", "/tmp/s181_anchors")
ARMS = {
    "b0": (False, False, 0),
    "b1": (True, False, 1),
    "b0d": (False, True, 0),
    "b0r": (False, False, 0),
}


def find_task(pid):
    hits = sorted(glob.glob(os.path.join(KB, "level*", "%d_*.py" % pid)))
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
    """Both statistics, chunked. rho_pe: per-element denominator; rho_proxy: aggregate max/ref-max denominator."""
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
    pid = int(sys.argv[1])
    arm = sys.argv[2]
    outpath = sys.argv[3]
    bench, det, warm = ARMS[arm]
    rec = {"problem_id": pid, "arm": arm, "status": None}
    t0 = time.time()
    try:
        torch.cuda.init()
        path = find_task(pid)
        mod = load_task(path)
        torch.manual_seed(1234)
        model = mod.Model(*mod.get_init_inputs()).cuda()
        inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in mod.get_inputs()]
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = bench
        torch.backends.cudnn.deterministic = det
        free, _ = torch.cuda.mem_get_info()
        rec.update({"cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                    "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
                    "free_mem_gb": round(free / 2**30, 1),
                    "torch": torch.__version__, "cuda": torch.version.cuda,
                    "cudnn": torch.backends.cudnn.version(),
                    "device": torch.cuda.get_device_name(0),
                    # AMENDMENT A1 (mechanical, declared): the two-spec format string was given one argument,
                    # which killed all 40 leg-A cells at the environment record. Values unchanged.
                    "sm": "%d.%d" % (torch.cuda.get_device_properties(0).major,
                                     torch.cuda.get_device_properties(0).minor)})
        for _ in range(warm):
            run(model, inputs, torch.float32)
        a0 = run(model, inputs, torch.float32)
        names = engine_names(lambda: run(model, inputs, torch.float32))
        rec["engine_names"] = names[:8]
        rec["engine_candidates"] = [n for n in names if is_engine(n)][:4]
        rec["top1"] = names[0] if names else None
        anchor = torch.from_numpy(np.load(os.path.join(ANCHOR_DIR, "%d.npy" % pid))).cuda()
        gates, n, max_dev, max_ref = metrics(a0, anchor)
        rec.update({"status": "ok", "n_total": n, "max_dev": max_dev, "max_ref": max_ref,
                    "gates": gates, "wall_s": round(time.time() - t0, 1)})
    except Exception as ex:
        rec.update({"status": "error", "error": "%s:%s" % (type(ex).__name__, str(ex)[:200]),
                    "wall_s": round(time.time() - t0, 1)})
    with open(outpath, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    g = (rec.get("gates") or {}).get("0.0001") or {}
    print(json.dumps({"pid": pid, "arm": arm, "status": rec.get("status"),
                      "rho_pe": g.get("rho_pe"), "rho_proxy": g.get("rho_proxy")}),
          rec.get("engine_candidates"), flush=True)


if __name__ == "__main__":
    main()
