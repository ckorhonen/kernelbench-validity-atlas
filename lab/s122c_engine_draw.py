#!/usr/bin/env python3
"""s122c (declared post-hoc diagnostic, no verdict): does the reference's own frac on the two conv
rows follow the engine chosen on that draw? 3 draws per row, profiler only, no timing claim.

Prereg basis: lab/s122_prereg.md + lab/s122b_prereg.md. This leg is post-hoc and labelled.
Run on spark GPU:  ~/kernelbench/.venv/bin/python s122c_engine_draw.py
"""
import copy
import json
import os
import re
import sys
import time
import traceback

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from s122_fp64_anchor import ATOL, RTOL, CHUNK, load_task  # noqa: E402

OUT = os.path.join(HERE, "results")
CFG = (True, True)
DRAWS = [0, 1, 2]
ROWS = [(2, 25), (2, 77), (2, 95), (2, 81)]
CLASSES = [
    ("WINOGRAD", re.compile(r"winograd", re.I)),
    ("TF32_TENSOROP", re.compile(r"tf32|tensorop|1688|16816|h1688", re.I)),
    ("FP32_SIMT", re.compile(r"sgemm|simt|fprop_implicit_gemm_indexed_wo_smem_(?!tf32)|cutlass", re.I)),
]


def classify(names):
    for lab, pat in CLASSES:
        for n in names:
            if pat.search(n):
                return lab, n
    return ("OTHER", names[0] if names else None)


def run(level, pid, draw):
    rec = dict(level=level, pid=pid, draw=draw, seed=draw)
    t0 = time.time()
    try:
        mod, fname = load_task(level, pid)
        rec["task_file"] = fname
        torch.backends.cudnn.allow_tf32 = CFG[0]
        torch.backends.cuda.matmul.allow_tf32 = CFG[1]
        torch.manual_seed(draw)
        m = mod.Model(*mod.get_init_inputs()).eval().cuda()
        for p in m.parameters():
            p.data = p.data.float()
        torch.manual_seed(draw)
        inputs = [t.float().cuda() if torch.is_tensor(t) else t for t in mod.get_inputs()]
        with torch.no_grad():
            from torch.profiler import profile, ProfilerActivity
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                ref = torch.as_tensor(m(*inputs)).float()
                torch.cuda.synchronize()
            evts = [(e.key, float(e.self_device_time_total)) for e in prof.key_averages()
                    if e.self_device_time_total > 0]
            evts.sort(key=lambda t: -t[1])
            rec["top"] = [(n[:110], round(v / 1000.0, 1)) for n, v in evts[:4]]
            lab, name = classify([n for n, _ in evts])
            rec["engine_class"] = lab
            rec["engine_name"] = (name or "")[:160]
            rec["n_kernels"] = len(evts)

            m64 = copy.deepcopy(m).double()
            in64 = [t.double() if torch.is_tensor(t) else t for t in inputs]
            outs = []
            for i in range(0, ref.shape[0], CHUNK):
                sl = slice(i, min(i + CHUNK, ref.shape[0]))
                outs.append(torch.as_tensor(m64(*[t[sl] if torch.is_tensor(t) else t for t in in64])))
            anchor = torch.cat(outs, 0).double()
            d = (ref.double() - anchor).abs()
            gate = ATOL + RTOL * anchor.abs()
            r = d / gate
            rec["frac"] = float((r > 1).double().mean())
            rec["n_over"] = int((r > 1).sum())
            rec["n_elems"] = int(anchor.numel())
            rec["rho_ew"] = float(r.max())
        rec["status"] = "ok"
    except Exception as e:
        rec.update(status="error", error=f"{type(e).__name__}: {e}",
                   tb=traceback.format_exc()[-800:])
    rec["t_s"] = round(time.time() - t0, 1)
    return rec


def main():
    os.makedirs(OUT, exist_ok=True)
    recs = []
    for level, pid in ROWS:
        for d in DRAWS:
            r = run(level, pid, d)
            recs.append(r)
            print(json.dumps({k: r.get(k) for k in
                              ("pid", "draw", "status", "engine_class", "frac", "n_over", "rho_ew")},
                             default=str), flush=True)
    with open(os.path.join(OUT, "s122c_engine_draw.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r, default=str) + "\n")
    json.dump(recs, open(os.path.join(OUT, "s122c_engine_draw.json"), "w"), indent=1, default=str)
    print("done", len(recs))


if __name__ == "__main__":
    main()
