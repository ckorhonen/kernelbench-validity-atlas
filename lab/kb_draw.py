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


def _slice_rows(ins, i, j, n):
    """Slice a tensor only when its dim0 equals the batch count being chunked.

    The pre-s127 rule sliced every tensor on dim 0, which turned a matmul's second operand
    (K, N) into (chunk, N) and aborted every 2-D model (s126: L1/9, L1/7). Non-batch tensors
    (weights, biases, second operands whose dim0 is K) are passed whole.
    """
    out = []
    for t in ins:
        if torch.is_tensor(t) and t.dim() > 0 and t.shape[0] == n:
            out.append(t[i:j])
        else:
            out.append(t)
    return out


LAST_ANCHOR_INFO = {}


def fp64_anchor_ex(m, ins, chunk=16, check_rows=2):
    """(anchor, info) variant; see fp64_anchor for the convention."""
    global LAST_ANCHOR_INFO
    out, info = _anchor_impl(m, ins, chunk, check_rows)
    LAST_ANCHOR_INFO = info
    return out, info


def fp64_anchor(m, ins, chunk=16):
    """Backward-compatible signature: returns the anchor tensor only.

    The chunking convention and self-check are recorded in module-level LAST_ANCHOR_INFO.
    """
    out, info = _anchor_impl(m, ins, chunk, 2)
    global LAST_ANCHOR_INFO
    LAST_ANCHOR_INFO = info
    return out


def _anchor_impl(m, ins, chunk=16, check_rows=2):
    """Chunked fp64 anchor of the same (weights, inputs) pair.

    Chunks along dim 0 of the first input and slices only tensors that share that dim0.
    Verifies the produced block shape against the fp32 model on the same slice, and checks
    two rows of the concatenated result against a direct fp64 call on that slice.
    Returns (anchor, info) where info records the chunking convention and the self-check.
    Falls back to a whole-model fp64 call if the chunked path raises or mismatches.
    """
    m64 = copy.deepcopy(m).double()
    in64 = [t.double() if torch.is_tensor(t) else t for t in ins]
    info: dict = dict(chunk=chunk, path="chunked", self_check=None, n=None, shape=None)
    with torch.no_grad():
        n = in64[0].shape[0] if torch.is_tensor(in64[0]) and in64[0].dim() > 0 else None
        if n is None or n <= chunk:
            out = torch.as_tensor(m64(*in64)).double()
            info["path"] = "whole"
            info["shape"] = list(out.shape)
            return out, info
        try:
            probe = torch.as_tensor(m(*_slice_rows(ins, 0, min(check_rows, n), n))).shape
        except Exception as e:  # cannot map rows -> whole-model path
            out = torch.as_tensor(m64(*in64)).double()
            info.update(path="whole_probe_failed", shape=list(out.shape), self_check=f"{type(e).__name__}: {e}")
            return out, info
        try:
            outs = []
            for i in range(0, n, chunk):
                j = min(i + chunk, n)
                blk = torch.as_tensor(m64(*_slice_rows(in64, i, j, n)))
                if blk.shape[0] != j - i:
                    raise RuntimeError(f"anchor block {i}:{j} has dim0 {blk.shape[0]} != {j - i}")
                outs.append(blk)
            out = torch.cat(outs, 0).double()
            if list(out.shape[1:]) != list(probe[1:]):
                raise RuntimeError(f"anchor tail {list(out.shape[1:])} != fp32 probe {list(probe[1:])}")
            # self-check: a direct fp64 call on one interior slice must reproduce those rows
            i0 = max(0, min(n - check_rows, (n // 2) // chunk * chunk))
            direct = torch.as_tensor(m64(*_slice_rows(in64, i0, i0 + check_rows, n))).double()
            num = (out[i0:i0 + check_rows] - direct).abs().max()
            den = direct.abs().max().clamp_min(1e-30)
            info["self_check"] = dict(row=i0, rel=float(num / den))
            info["n"] = int(n)
            info["shape"] = list(out.shape)
            return out, info
        except RuntimeError as e:
            # output does not map row-wise onto dim0 of the first input (reduction-style models such
            # as L2/75 collapse the batch dim): fall back to a whole-model fp64 call, declared.
            out = torch.as_tensor(m64(*in64)).double()
            info.update(path="whole_chunk_mismatch", shape=list(out.shape),
                        self_check=f"{type(e).__name__}: {e}")
            return out, info


def anchor_rho_stream(m, ins, ref, atol=1e-4, rtol=1e-4, chunk=8, check_rows=2):
    """Streamed reference-vs-fp64-anchor comparison for populations too large to hold an fp64 copy.

    Computes the same statistic as frac_vs_anchor(fp64_anchor(m, ins), ref) but one chunk at a time,
    so peak memory is the fp32 reference plus one fp64 chunk rather than the whole fp64 tensor.
    Returns dict(path, rho_ew, frac, n_over, n_elems, self_check). Falls back to the whole-model
    anchor when the output does not map row-wise onto dim0 of the first input.
    """
    m64 = copy.deepcopy(m).double()
    in64 = [t.double() if torch.is_tensor(t) else t for t in ins]
    ref = torch.as_tensor(ref)
    n = in64[0].shape[0] if torch.is_tensor(in64[0]) and in64[0].dim() > 0 else None
    info = dict(path="streamed", chunk=chunk, n=n, self_check=None)
    with torch.no_grad():
        if n is None or n <= chunk:
            anchor, ainfo = _anchor_impl(m, ins, chunk, check_rows)
            out = frac_vs_anchor(ref, anchor, atol, rtol)
            out.update(path="whole", anchor_path=ainfo.get("path"), self_check=(ainfo.get("self_check") or {}).get("rel"))
            return out
        try:
            probe = torch.as_tensor(m(*_slice_rows(ins, 0, min(check_rows, n), n))).shape
        except Exception:
            anchor, ainfo = _anchor_impl(m, ins, chunk, check_rows)
            out = frac_vs_anchor(ref, anchor, atol, rtol)
            out.update(path="whole_probe_failed", self_check=(ainfo.get("self_check") or {}).get("rel"))
            return out
        rho_max = 0.0; n_over = 0; n_elems = 0
        for i in range(0, n, chunk):
            j = min(i + chunk, n)
            blk = torch.as_tensor(m64(*_slice_rows(in64, i, j, n))).double()
            if blk.shape[0] != j - i:
                raise RuntimeError(f"anchor block {i}:{j} dim0 {blk.shape[0]} != {j - i}")
            if list(blk.shape[1:]) != list(probe[1:]):
                raise RuntimeError(f"anchor tail {list(blk.shape[1:])} != probe {list(probe[1:])}")
            r = (ref[i:j].double() - blk).abs() / (atol + rtol * blk.abs())
            rho_max = max(rho_max, float(r.max()))
            n_over += int((r > 1).sum()); n_elems += int(r.numel())
            del blk, r
        i0 = max(0, min(n - check_rows, (n // 2) // chunk * chunk))
        direct = torch.as_tensor(m64(*_slice_rows(in64, i0, i0 + check_rows, n))).double()
        num = (direct - ref[i0:i0 + check_rows].double()).abs().max()
        den = direct.abs().max().clamp_min(1e-30)
        info["self_check"] = dict(row=i0, rel=float(num / den))
        return dict(path="streamed", rho_ew=rho_max, frac=n_over / max(n_elems, 1),
                    n_over=n_over, n_elems=n_elems, self_check=info["self_check"]["rel"],
                    chunk=chunk, n=int(n))


def frac_vs_anchor(ref, anchor, atol=1e-4, rtol=1e-4):
    ref = torch.as_tensor(ref).double()
    d = (ref - anchor).abs()
    gate = atol + rtol * anchor.abs()
    r = d / gate
    return dict(frac=float((r > 1).double().mean()), n_over=int((r > 1).sum()),
                rho_ew=float(r.max()), n_elems=int(anchor.numel()))
