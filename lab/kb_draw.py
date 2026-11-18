#!/usr/bin/env python3
"""kb_draw — the shared-draw helper. One place that knows both draw protocols, so no leg can silently
compare a model evaluated on one draw against a frac measured on another (the s122 defect class).

Protocols:
  "s110"  — the map producer: one manual_seed(seed), then get_init_inputs(), get_inputs(), Model(*init).
            This is the protocol under which every recorded map frac was produced.
  "reseed"— s120/s121/s122: manual_seed(seed) -> Model init, manual_seed(seed) -> inputs.

Every leg that compares a prediction to a recorded frac must call build(..., protocol="s110").
"""
import copy
import importlib.util
import os
import sys

import torch

KB = os.path.expanduser("~/kernelbench/KernelBench")
if os.path.isdir(os.path.join(KB, "KernelBench", "level2")):
    KB = os.path.join(KB, "KernelBench")
PROTOCOLS = ("s110", "reseed")


def load_task(level, pid):
    import glob
    hits = sorted(glob.glob(os.path.join(KB, f"level{level}", f"{pid}_*.py")))
    if not hits:
        raise FileNotFoundError(pid)
    spec = importlib.util.spec_from_file_location(f"kb_l{level}_{pid}", hits[0])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, os.path.basename(hits[0])


def build(level, pid, seed, protocol="s110", device="cuda", dtype=torch.float32):
    """Return (model, inputs, task_file) built under the named protocol."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {PROTOCOLS}, got {protocol!r}")
    mod, fname = load_task(level, pid)
    if protocol == "s110":
        torch.manual_seed(seed)
        init = mod.get_init_inputs() if hasattr(mod, "get_init_inputs") else []
        inputs = mod.get_inputs()
        m = mod.Model(*init)
    else:
        torch.manual_seed(seed)
        init = mod.get_init_inputs() if hasattr(mod, "get_init_inputs") else []
        m = mod.Model(*init)
        torch.manual_seed(seed)
        inputs = mod.get_inputs()
    if dtype == torch.float32:
        for p in m.parameters():
            p.data = p.data.float()
    m = m.to(dtype=dtype, device=device).eval()
    ins = [t.to(dtype=dtype, device=device) if torch.is_tensor(t) else t for t in inputs]
    return m, ins, fname


def fp64_anchor(m, ins, chunk=16):
    """Chunked fp64 anchor of the same (weights, inputs) pair; batch-parallel models only."""
    m64 = copy.deepcopy(m).double()
    in64 = [t.double() if torch.is_tensor(t) else t for t in ins]
    outs = []
    with torch.no_grad():
        n = in64[0].shape[0] if torch.is_tensor(in64[0]) else 1
        for i in range(0, n, chunk):
            sl = slice(i, min(i + chunk, n))
            outs.append(torch.as_tensor(m64(*[t[sl] if torch.is_tensor(t) else t for t in in64])))
    return torch.cat(outs, 0).double()


def frac_vs_anchor(ref, anchor, atol=1e-4, rtol=1e-4):
    ref = torch.as_tensor(ref).double()
    d = (ref - anchor).abs()
    gate = atol + rtol * anchor.abs()
    r = d / gate
    return dict(frac=float((r > 1).double().mean()), n_over=int((r > 1).sum()),
                rho_ew=float(r.max()), n_elems=int(anchor.numel()))
