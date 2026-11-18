#!/usr/bin/env python3
"""s122b: s122 rerun under the map's reference flag protocol + declared cond-shape fix.

Frozen addendum: lab/s122b_prereg.md (committed BEFORE this runner executes).
Run on spark GPU:  ~/kernelbench/.venv/bin/python s122b_fp64_anchor.py
"""
import copy
import json
import math
import os
import sys
import time
import traceback

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from s122_fp64_anchor import (  # noqa: E402
    ATOL, RTOL, CHUNK, SUBSAMPLE, ROWS, load_task, reduce_depth, abs_cond, spearman, q,
)

OUT = os.path.join(HERE, "results")
CFG = (True, True)  # (cudnn_tf32, matmul_tf32) == s110_band.py map protocol


def reduce_cond(cond, anchor):
    """Mean-reduce cond over axes where the anchor is size-1 (declared addendum fix)."""
    c = cond
    while c.dim() > anchor.dim():
        c = c.mean(dim=1)
    for d in range(anchor.dim()):
        if anchor.shape[d] == 1 and c.shape[d] != 1:
            c = c.mean(dim=d, keepdim=True)
    return c


def run_row(row):
    rec = dict(row)
    t0 = time.time()
    try:
        mod, fname = load_task(row["level"], row["pid"])
        rec["task_file"] = fname
        torch.backends.cudnn.allow_tf32 = CFG[0]
        torch.backends.cuda.matmul.allow_tf32 = CFG[1]
        rec["cfg"] = {"cudnn_tf32": CFG[0], "matmul_tf32": CFG[1]}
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

            m64 = copy.deepcopy(m).double()
            in64 = [t.double() if torch.is_tensor(t) else t for t in inputs]
            n = ref.shape[0]
            outs, ta = [], time.time()
            for i in range(0, n, CHUNK):
                sl = slice(i, min(i + CHUNK, n))
                outs.append(torch.as_tensor(m64(*[t[sl] if torch.is_tensor(t) else t for t in in64])))
            anchor = torch.cat(outs, 0).double()
            rec["anchor_s"] = round(time.time() - ta, 1)

            try:
                m64c = copy.deepcopy(m).double().cpu()
                in64c = [t[:2].double().cpu() if torch.is_tensor(t) else t for t in in64]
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
                cond = reduce_cond(torch.as_tensor(cond).double(), anchor)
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

            fr, mf = rec["frac_ref_over_gate"], rec["map_frac"]
            in_band = mf > 0 and 0.5 <= fr / mf <= 2.0
            rec["frac_ratio_to_map"] = fr / mf if mf else None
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
                   traceback=traceback.format_exc()[-1200:])
    rec["t_s"] = round(time.time() - t0, 1)
    return rec


def main():
    os.makedirs(OUT, exist_ok=True)
    print("device", torch.cuda.get_device_name(0))
    recs = []
    for row in ROWS:
        r = run_row(row)
        recs.append(r)
        print(json.dumps({k: r.get(k) for k in
                          ("pid", "status", "K", "frac_ref_over_gate", "map_frac",
                           "frac_ratio_to_map", "bits_eff_raw", "d_tf32", "d_acc",
                           "spearman_rel_cond", "verdict", "t_s", "error")}, default=str))
    with open(os.path.join(OUT, "s122b_fp64_anchor.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r, default=str) + "\n")
    json.dump(recs, open(os.path.join(OUT, "s122b_fp64_anchor.json"), "w"), indent=1, default=str)
    print("done", len(recs))


if __name__ == "__main__":
    main()
