#!/usr/bin/env python3
"""s122: GPU attribution of the boundary tail — reference vs chunked fp64 anchor.

Frozen prereg: lab/s122_prereg.md (committed BEFORE this runner executes).
Run on spark GPU:  ~/kernelbench/.venv/bin/python s122_fp64_anchor.py
"""
import copy
import glob
import importlib.util
import json
import math
import os
import sys
import time
import traceback

import torch
import torch.nn.functional as F

KB = os.path.expanduser("~/kernelbench/KernelBench")
if os.path.isdir(os.path.join(KB, "KernelBench", "level2")):
    KB = os.path.join(KB, "KernelBench")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
ATOL = RTOL = 1e-4
CHUNK = 16
SUBSAMPLE = 200_000

ROWS = [
    dict(level=2, pid=95, role="target", map_frac=2.3113489151000977e-3, rho_ew=1.9859459325148932),
    dict(level=2, pid=25, role="target", map_frac=4.5240715481430964e-4, rho_ew=1.7572122943236397),
    dict(level=2, pid=81, role="control", map_frac=1.6009807586669922e-4, rho_ew=1.4735331203961504),
    dict(level=2, pid=77, role="control", map_frac=3.125e-2, rho_ew=1.1470089282607188),
]


def load_task(level, pid):
    hits = sorted(glob.glob(os.path.join(KB, f"level{level}", f"{pid}_*.py")))
    if not hits:
        raise FileNotFoundError(pid)
    spec = importlib.util.spec_from_file_location(f"kb_l{level}_{pid}", hits[0])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, os.path.basename(hits[0])


def reduce_depth(m):
    """K of the heaviest reduction module; 0 if none found."""
    best, kind = 0, None
    for mod in m.modules():
        if isinstance(mod, torch.nn.Linear):
            k = mod.in_features
            if k > best:
                best, kind = k, "linear"
        elif isinstance(mod, torch.nn.Conv2d):
            k = mod.in_channels * mod.kernel_size[0] * mod.kernel_size[1]
            if k > best:
                best, kind = k, "conv2d"
        elif isinstance(mod, (torch.nn.ConvTranspose2d, torch.nn.ConvTranspose3d)):
            k = mod.in_channels
            for s in mod.kernel_size:
                k *= s
            if k > best:
                best, kind = k, type(mod).__name__
    return best, kind


def abs_cond(m, inputs):
    """L1(|terms|) per output element via an absolute-value matmul/conv (fp32, TF32 off)."""
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, torch.nn.Linear):
                w = mod.weight.detach().abs()
                x = inputs[0].detach().abs()
                return F.linear(x, w, None)
            if isinstance(mod, torch.nn.Conv2d):
                w = mod.weight.detach().abs()
                x = inputs[0].detach().abs()
                return F.conv2d(x, w, None, mod.stride, mod.padding, mod.dilation, mod.groups)
            if isinstance(mod, torch.nn.ConvTranspose2d):
                w = mod.weight.detach().abs()
                x = inputs[0].detach().abs()
                return F.conv_transpose2d(x, w, None, mod.stride, mod.padding,
                                          mod.output_padding, mod.groups, mod.dilation)
            if isinstance(mod, torch.nn.ConvTranspose3d):
                w = mod.weight.detach().abs()
                x = inputs[0].detach().abs()
                return F.conv_transpose3d(x, w, None, mod.stride, mod.padding,
                                          mod.output_padding, mod.groups, mod.dilation)
    return None


def spearman(a, b):
    n = min(a.numel(), SUBSAMPLE)
    idx = torch.linspace(0, a.numel() - 1, n).long()
    x = a.flatten()[idx].double()
    y = b.flatten()[idx].double()
    rx = x.argsort().argsort().double()
    ry = y.argsort().argsort().double()
    rx -= rx.mean()
    ry -= ry.mean()
    den = (rx.pow(2).sum() * ry.pow(2).sum()).sqrt()
    return float((rx * ry).sum() / den) if den > 0 else None


def q(t, ps):
    t = t.flatten().double()
    return {p: float(torch.quantile(t, p)) for p in ps}


def run_row(row):
    rec = dict(row)
    t0 = time.time()
    try:
        mod, fname = load_task(row["level"], row["pid"])
        rec["task_file"] = fname
        rec["flags"] = {
            "matmul_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_tf32": bool(torch.backends.cudnn.allow_tf32),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "deterministic": bool(torch.backends.cudnn.deterministic),
        }
        torch.manual_seed(0)
        m = mod.Model(*mod.get_init_inputs()).eval().cuda()
        for p in m.parameters():
            p.data = p.data.float()
        torch.manual_seed(0)
        inputs = [t.float().cuda() if torch.is_tensor(t) else t for t in mod.get_inputs()]
        rec["K"], rec["K_kind"] = reduce_depth(m)

        with torch.no_grad():
            ref = torch.as_tensor(m(*inputs)).float()
            ref2 = torch.as_tensor(m(*inputs)).float()
            rec["K1_max_delta_ref2"] = float((ref - ref2).abs().max())
            rec["K1_pass"] = rec["K1_max_delta_ref2"] == 0.0

            # chunked fp64 anchor
            m64 = copy.deepcopy(m).double()
            in64 = [t.double() if torch.is_tensor(t) else t for t in inputs]
            n = ref.shape[0]
            outs = []
            ta = time.time()
            for i in range(0, n, CHUNK):
                sl = slice(i, min(i + CHUNK, n))
                outs.append(torch.as_tensor(m64(*[t[sl] if torch.is_tensor(t) else t for t in in64])))
            anchor = torch.cat(outs, 0).double()
            rec["anchor_s"] = round(time.time() - ta, 1)
            rec["anchor_shape"] = list(anchor.shape)

            # K2: CPU fp64 recompute on a 2-sample subsample
            try:
                m64c = copy.deepcopy(m).double().cpu()
                in64c = [t[:2].double().cpu() if torch.is_tensor(t) else t for t in in64]
                with torch.no_grad():
                    a_cpu = torch.as_tensor(m64c(*in64c)).double()
                num = (a_cpu - anchor[:a_cpu.shape[0]].cpu().double()).abs().max()
                den = a_cpu.abs().max().clamp_min(1e-30)
                rec["K2_rel"] = float(num / den)
                rec["K2_pass"] = rec["K2_rel"] <= 1e-9
            except Exception as e:
                rec["K2_pass"] = None
                rec["K2_error"] = f"{type(e).__name__}: {e}"

            d = (ref.double() - anchor).abs()
            gate = ATOL + RTOL * anchor.abs()
            ratio = d / gate
            rel = d / anchor.abs().clamp_min(1e-30)
            rec["n_elems"] = int(anchor.numel())
            rec["ref_max_abs"] = float(anchor.abs().max())
            rec["frac_ref_over_gate"] = float((ratio > 1).double().mean())
            rec["n_over_gate"] = int((ratio > 1).sum())
            rec["ratio_q"] = q(ratio, [0.5, 0.9, 0.99, 0.999])
            rec["ratio_max"] = float(ratio.max())
            rec["rel_q"] = q(rel, [0.5, 0.9, 0.99, 0.999])
            rec["rel_max"] = float(rel.max())
            rec["bits_eff_raw"] = -math.log2(max(rec["rel_q"][0.5], 1e-300))

            cond = abs_cond(m, inputs)
            if cond is not None:
                cond = torch.as_tensor(cond).double()
                if cond.shape != anchor.shape:
                    cond = cond.reshape(anchor.shape)
                cond_rel = cond / anchor.abs().clamp_min(1e-30)
                rec["cond_rel_q"] = q(cond_rel, [0.5, 0.9, 0.99])
                rec["spearman_rel_cond"] = spearman(rel, cond_rel)
                rec["spearman_ratio_cond"] = spearman(ratio, cond_rel)
                K = rec["K"] or 0
                cr = rec["cond_rel_q"][0.5]
                rec["M_tf32"] = (2.0 ** -11) * math.sqrt(K) * cr
                rec["M_acc"] = (2.0 ** -24) * math.sqrt(K) * cr
                q50 = rec["rel_q"][0.5]
                if rec["M_tf32"] > 0 and rec["M_acc"] > 0 and q50 > 0:
                    rec["d_tf32"] = abs(math.log2(q50 / rec["M_tf32"]))
                    rec["d_acc"] = abs(math.log2(q50 / rec["M_acc"]))
            else:
                rec["cond_rel_q"] = None

            # frozen verdict
            fr = rec["frac_ref_over_gate"]
            mf = rec["map_frac"]
            in_band = mf > 0 and 0.5 <= fr / mf <= 2.0
            if not rec.get("K2_pass", False):
                rec["verdict"] = "BRANCH_ANCHOR_INVALID"
            elif not in_band:
                rec["verdict"] = "BRANCH_REFERENCE_NOT_OWNED"
            elif rec.get("d_acc") is not None and rec["d_acc"] + 1 < rec["d_tf32"]:
                rec["verdict"] = "BRANCH_REFERENCE_OWNED_ACCUM"
            elif rec.get("d_tf32") is not None and rec["d_tf32"] + 1 < rec["d_acc"]:
                rec["verdict"] = "BRANCH_REFERENCE_OWNED_ROUND"
            else:
                rec["verdict"] = "BRANCH_MIXED"
        rec["status"] = "ok"
    except Exception as e:
        rec.update(status="error", error=f"{type(e).__name__}: {e}",
                   traceback=traceback.format_exc()[-1500:])
    rec["t_s"] = round(time.time() - t0, 1)
    return rec


def main():
    os.makedirs(OUT, exist_ok=True)
    print("device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    recs = []
    for row in ROWS:
        r = run_row(row)
        recs.append(r)
        print(json.dumps({k: r.get(k) for k in
                          ("level", "pid", "status", "K", "frac_ref_over_gate", "map_frac",
                           "bits_eff_raw", "d_tf32", "d_acc", "verdict", "t_s", "error")},
                         default=str))
    with open(os.path.join(OUT, "s122_fp64_anchor.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r, default=str) + "\n")
    json.dump(recs, open(os.path.join(OUT, "s122_fp64_anchor.json"), "w"), indent=1, default=str)
    print("done", len(recs))


if __name__ == "__main__":
    main()
