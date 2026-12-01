#!/usr/bin/env python3
"""s137b — repeat control for s137: does the same nominal setting reproduce bit-identically in-process?

Prereg (frozen before run): for each of the 3 s137 tasks, one draw, two settings chosen a priori
(setting 3 = cudnn T / matmul T / 'highest', setting 8 = cudnn T / matmul T / 'high'), two repeats each.
Control passes if all 12 repeat pairs are bit-identical. If a repeat fails, s137's clusters understate
realizations and the branch must be read as a lower bound.

Emits results/s137b_repeat.jsonl.
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kb_draw

TASKS = [(1, 14), (2, 39), (2, 62)]
SETTINGS = [dict(cudnn_tf32=True, matmul_tf32=True, precision="highest"),
            dict(cudnn_tf32=True, matmul_tf32=True, precision="high")]
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def set_setting(s):
    torch.backends.cudnn.allow_tf32 = s["cudnn_tf32"]
    torch.backends.cuda.matmul.allow_tf32 = s["matmul_tf32"]
    torch.set_float32_matmul_precision(s["precision"])


def main():
    rows = []
    for level, pid in TASKS:
        m, ins, fname = kb_draw.build(level, pid, 0, protocol="s110")
        for si, s in enumerate(SETTINGS):
            set_setting(s)
            with torch.no_grad():
                a = m(*ins).detach().clone()
                b = m(*ins).detach().clone()
            torch.cuda.synchronize()
            rows.append(dict(task=f"L{level}/{pid}", setting=si, nominal=s,
                             bit_identical=bool(torch.equal(a, b)),
                             maxabs=float((a - b).abs().max())))
            del a, b
            torch.cuda.empty_cache()
        del m, ins
        torch.cuda.empty_cache()
    with open(os.path.join(OUT_DIR, "s137b_repeat.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n_ok = sum(1 for r in rows if r["bit_identical"])
    print("repeat bit-identical", n_ok, "/", len(rows))
    print(json.dumps(dict(control="K1_repeat", n=len(rows), n_bit_identical=n_ok,
                          passed=(n_ok == len(rows)), rows=rows), indent=1))


if __name__ == "__main__":
    main()
