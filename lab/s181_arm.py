#!/usr/bin/env python
"""s181_arm.py — one arm of the alignment-controlled count. Run as a FRESH process per (task, arm).

PREREG (frozen before any row is written; parent script s181_alignment_controlled.py carries the full protocol).

This child executes exactly one reference call for one task under one declared allocation arm and reports the
evaluator-exact deviation against the parent's fp64 anchor, plus the engine names observed by torch.profiler.

Arms (declared, all at seed 1234, shipped flags cudnn tf32 on / matmul tf32 off):
  off0 .. off3  : every float tensor input is rebuilt as a slice of a fresh 512-byte-aligned buffer starting at
                  element offset 0/1/2/3, so the input data_ptr mod 16 B is 0/4/8/12. Weights untouched.
  mem           : offset 0 plus a dummy uint8 allocation of ~50% of free device memory held alive across the
                  call (workspace/free-memory axis).

Nothing is scored here; the parent applies the frozen clauses.
"""
import importlib.util
import json
import os
import sys
import time

import torch

KB = os.path.expanduser("~/kernelbench/KernelBench/KernelBench")
ANCHOR_DIR = "/tmp/s181_anchors"


def find_task(pid):
    import glob
    hits = sorted(glob.glob(os.path.join(KB, "level*", "%d_*.py" % pid)))
    return hits[0] if hits else None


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


def shifted(x, off):
    """Return a copy of float tensor x whose data_ptr is base+4*off bytes from a 512B-aligned base."""
    if not isinstance(x, torch.Tensor) or not x.is_floating_point():
        return x
    n = int(x.numel())
    flat = torch.empty(n + 8, dtype=x.dtype, device="cuda")
    t = flat.narrow(0, off, n).view(x.shape)
    # AMENDMENT A1 (mechanical, declared): copy_ does not reshape, so the source is reshaped to t's shape
    # rather than flattened; quantities, arms and scoring unchanged.
    t.view(-1).copy_(x.detach().to("cuda").reshape(-1))
    return t


def apply_offsets(inputs, off):
    if off == 0:
        return [x.to("cuda") if isinstance(x, torch.Tensor) else x for x in inputs]
    return [shifted(x, off) for x in inputs]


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


def main():
    pid = int(sys.argv[1])
    arm = sys.argv[2]
    outpath = sys.argv[3]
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
        rec["cudnn_benchmark"] = bool(torch.backends.cudnn.benchmark)
        rec["cudnn_deterministic"] = bool(torch.backends.cudnn.deterministic)
        off = 0 if arm == "mem" else int(arm[3:])
        dummy = None
        if arm == "mem":
            free, _total = torch.cuda.mem_get_info()
            dummy = torch.empty(int(free * 0.5), dtype=torch.uint8, device="cuda")
        inputs = apply_offsets(inputs, off)
        ptrs = []
        for x in inputs:
            if isinstance(x, torch.Tensor) and x.is_floating_point():
                ptrs.append(int(x.data_ptr()) % 16)
        rec["input_ptr_mod16"] = ptrs
        a0 = run(model, inputs, torch.float32)
        names = engine_names(lambda: run(model, inputs, torch.float32))
        rec["engine_names"] = names[:8]
        rec["engine_candidates"] = [n for n in names if is_engine(n)][:4]
        rec["top1"] = names[0] if names else None
        anchor = torch.from_numpy(__import__("numpy").load(os.path.join(ANCHOR_DIR, "%d.npy" % pid))).cuda()
        a = a0.reshape(-1).double()
        x = anchor.reshape(-1)
        n = int(a.numel())
        if dummy is not None:
            del dummy
        acc = {}
        for g in (1e-4, 1e-2):
            acc["%g" % g] = {"n_over": 0, "rho_max": 0.0}
        CH = 1 << 22
        for s0 in range(0, n, CH):
            e0 = min(n, s0 + CH)
            aa = a[s0:e0]
            xx = x[s0:e0]
            dd = (aa - xx).abs()
            for g in (1e-4, 1e-2):
                thr = g * (1.0 + aa.abs())
                acc["%g" % g]["n_over"] += int((dd > thr).sum())
                acc["%g" % g]["rho_max"] = max(acc["%g" % g]["rho_max"], float((dd / thr).max()))
            del aa, xx, dd, thr
        rec.update({"status": "ok", "n_total": n,
                    "gates": {k: {"n_over": v["n_over"], "frac": v["n_over"] / n,
                                  "rho_max": v["rho_max"]} for k, v in acc.items()},
                    "wall_s": round(time.time() - t0, 1)})
    except Exception as ex:
        rec.update({"status": "error", "error": "%s:%s" % (type(ex).__name__, str(ex)[:200]),
                    "wall_s": round(time.time() - t0, 1)})
    with open(outpath, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps({k: rec.get(k) for k in ("problem_id", "arm", "status", "input_ptr_mod16")}),
          rec.get("engine_candidates"), (rec.get("gates") or {}).get("0.0001"), flush=True)


if __name__ == "__main__":
    main()
