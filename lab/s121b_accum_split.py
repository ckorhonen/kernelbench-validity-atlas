#!/usr/bin/env python3
"""s121b (DECLARED POST-HOC, diagnostic only, no verdict claim): separate TF32 operand rounding
from CPU fp32 accumulation order as the source of s120/s121's predicted fraction.

For each row: x_round_fp64 = model with TF32-rounded operands evaluated in fp64 accumulate;
x_plain_fp64 = unrounded operands in fp64. d = |x_round_fp64 - x_plain_fp64|, gate from x_plain_fp64.
If frac stays high the rounding term owns the prediction; if it collapses the CPU fp32 accumulate was
inflating it. Also reports the fp32-accumulate counterpart (s120 construction) for reference.

CPU only:  CUDA_VISIBLE_DEVICES="" ~/kernelbench/.venv/bin/python s121b_accum_split.py
"""
import copy
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from s120_tail_falsifier import load_task, to_tf32  # noqa: E402

OUT = os.path.join(HERE, "results")
ATOL = RTOL = 1e-4
torch.set_num_threads(int(os.environ.get("S120_THREADS", "20")))
ROWS = [(2, 95), (2, 25), (2, 77), (2, 81)]


def frac(x_a, x_b):
    a = torch.as_tensor(x_a).double().flatten()
    b = torch.as_tensor(x_b).double().flatten()
    d = (a - b).abs()
    gate = ATOL + RTOL * b.abs()
    return dict(frac=float((d > gate).double().mean()), n_over=int((d > gate).sum()),
                max_ratio=float((d / gate).max()), maxabs_d=float(d.max()), n=int(b.numel()))


def run(level, pid):
    rec = dict(level=level, pid=pid)
    t0 = time.time()
    try:
        mod, fname = load_task(level, pid)
        rec["task_file"] = fname
        torch.manual_seed(0)
        init = mod.get_init_inputs()
        m = mod.Model(*init).eval()
        for p in m.parameters():
            p.data = p.data.float()
        torch.manual_seed(0)
        inputs = [t.float() if torch.is_tensor(t) else t for t in mod.get_inputs()]
        with torch.no_grad():
            x_plain32 = m(*inputs)
            m_r = copy.deepcopy(m)
            for p in m_r.parameters():
                p.data = to_tf32(p.data)
            for b in m_r.buffers():
                b.data = to_tf32(b.data)
            x_round32 = m_r(*[to_tf32(t) if torch.is_tensor(t) else t for t in inputs])
            m64 = copy.deepcopy(m).double()
            m64r = copy.deepcopy(m_r).double()
            in64 = [t.double() if torch.is_tensor(t) else t for t in inputs]
            x_plain64 = m64(*in64)
            x_round64 = m64r(*in64)
        rec["status"] = "ok"
        rec["fp32_accum_rounded_vs_plain"] = frac(x_round32, x_plain32)
        rec["fp64_accum_rounded_vs_plain"] = frac(x_round64, x_plain64)
        rec["fp64_vs_fp32_plain"] = frac(x_plain64, x_plain32)
    except Exception as e:
        rec.update(status="error", error=f"{type(e).__name__}: {e}")
    rec["t_s"] = round(time.time() - t0, 1)
    return rec


def main():
    os.makedirs(OUT, exist_ok=True)
    recs = []
    for i, (lv, pid) in enumerate(ROWS, 1):
        rec = run(lv, pid)
        recs.append(rec)
        print(f"[{i}/{len(ROWS)}] L{lv}-{pid} {rec['status']} "
              f"fp32acc={rec.get('fp32_accum_rounded_vs_plain',{}).get('frac')} "
              f"fp64acc={rec.get('fp64_accum_rounded_vs_plain',{}).get('frac')} t={rec['t_s']}s", flush=True)
        with open(os.path.join(OUT, "s121b_accum_split.jsonl"), "w") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")
    json.dump(dict(label="DECLARED POST-HOC diagnostic, no frozen verdict", rows=recs),
              open(os.path.join(OUT, "s121b_accum_split.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
