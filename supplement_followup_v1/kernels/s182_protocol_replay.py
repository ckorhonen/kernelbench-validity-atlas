#!/usr/bin/env python
"""s182_protocol_replay.py — DECLARED POST-HOC extension of s181 (not part of s181's frozen scoring).

Question raised by s181: alignment (4 pointer offsets, bit-identical rho on 10/10) and workspace pressure
(6/6) are both INERT, yet the recorded s105c rows report rho_strict ~1-5 on tasks that s180/s181 measure at
rho ~0.002-0.06 in a fresh process with the same flags (cudnn tf32 on, matmul tf32 off). The remaining
candidate is the HARNESS PROTOCOL: s71_full_audit.py (the producer of the recorded map) builds the task with
seed 0 -> get_init_inputs() -> get_inputs() -> seed 0 -> Model(*init_args), i.e. inputs drawn BEFORE the model,
and runs the reference as the first CUDA op in the process. s180/s181 use seed 1234 -> Model(*get_init_inputs())
-> get_inputs().

This leg replays s71's exact sequence on 4 FLIP rows and 1 CTRL row from s181 and reports BOTH statistics:
  per_element_rho = max |d| / (g*(1+|X|))      (the s180/s181 statistic)
  global_proxy    = max |d| / (g*(1+max|X|))  (the s71/s105c proxy, the number recorded in the map)
so the comparison is against the recorded number on its own definition, not a mismatched one.

Frozen reading (declared before running):
  R1 If per_element_rho under the s71 protocol is within 5% of the s180/s181 value on all 5 rows, the
     recorded 55/200 population is NOT reproducible from the committed producer on today's stack -> the map's
     headline is a snapshot of a process state that no longer exists; record as INSTRUMENT_DRIFT and report.
  R2 If it is TF32-scale (>= 1) on the FLIP rows, the flip is a protocol effect (construction order) and the
     next discriminator is which part of the construction path changes the dispatch -> PROTOCOL_EFFECT.
  R3 If it is TF32-scale on some rows only, report per row; no aggregate claim.
No kill clauses: this leg is diagnostic and its outcome routes the next tick.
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
OUT = os.path.join(os.path.expanduser("~/kb-lab"), "results", "s182_protocol_replay.jsonl")
ANCHOR_DIR = "/tmp/s181_anchors"
PIDS = [(47, "FLIP"), (16, "FLIP"), (17, "FLIP"), (10, "FLIP"), (54, "CTRL")]


def find_task(pid):
    hits = sorted(glob.glob(os.path.join(KB, "level*", "%d_*.py" % pid)))
    return hits[0] if hits else None


def load_task(path):
    name = "kb_" + os.path.basename(path).replace(".py", "").replace("-", "_")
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


def run_ref(model, inputs, dtype):
    model = model.to(device="cuda", dtype=dtype).eval()
    with torch.no_grad():
        xs = [x.cuda().to(dtype) if isinstance(x, torch.Tensor) and x.is_floating_point()
              else (x.cuda() if isinstance(x, torch.Tensor) else x) for x in inputs]
        return first_tensor(model(*xs))


def main():
    torch.cuda.init()
    t0 = time.time()
    with open(OUT, "w") as fh:
        for pid, kind in PIDS:
            rec = {"problem_id": pid, "kind": kind, "protocol": "s71"}
            try:
                path = find_task(pid)
                torch.manual_seed(0)
                torch.cuda.empty_cache()
                mod = load_task(path)
                init_args = mod.get_init_inputs() if hasattr(mod, "get_init_inputs") else []
                inputs = mod.get_inputs()
                torch.manual_seed(0)
                model = mod.Model(*init_args)
                torch.backends.cudnn.allow_tf32 = True
                torch.backends.cuda.matmul.allow_tf32 = False
                a0 = run_ref(model, inputs, torch.float32)
                torch.backends.cudnn.allow_tf32 = False
                torch.backends.cuda.matmul.allow_tf32 = False
                x64 = run_ref(model, inputs, torch.float64)
                a = a0.reshape(-1).double()
                x = x64.reshape(-1).double()
                n = int(a.numel())
                g = 1e-4
                mx = float(x.abs().max())
                n_over = 0
                rho_ew = 0.0
                dmax = 0.0
                CH = 1 << 22
                for s0 in range(0, n, CH):
                    e0 = min(n, s0 + CH)
                    aa = a[s0:e0]
                    xx = x[s0:e0]
                    dd = (aa - xx).abs()
                    thr = g * (1.0 + aa.abs())
                    n_over += int((dd > thr).sum())
                    rho_ew = max(rho_ew, float((dd / thr).max()))
                    dmax = max(dmax, float(dd.max()))
                    del aa, xx, dd, thr
                rec.update({"status": "ok", "n_total": n, "per_element_rho": rho_ew,
                            "frac": n_over / n, "global_proxy": dmax / (g * (1.0 + mx)),
                            "max_abs_dev": dmax, "ref_max_abs": mx})
            except Exception as ex:
                rec.update({"status": "error", "error": "%s:%s" % (type(ex).__name__, str(ex)[:200])})
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(json.dumps({k: rec.get(k) for k in ("problem_id", "status", "per_element_rho",
                                                      "global_proxy", "frac")}), flush=True)
            del model, inputs, a0, x64
            torch.cuda.empty_cache()
    print("wall_s", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
