#!/usr/bin/env python3
"""s124 band-vs-column: V_b10 prediction on all 16 s110 band draws for the in-domain boundary rows.

Frozen prereg: lab/s124_prereg.md (committed before the first cell).
CPU only:  CUDA_VISIBLE_DEVICES="" python s124_band_model.py <shard> <nshards>
"""
import copy
import json
import os
import sys
import time
import traceback

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kb_draw  # noqa: E402

OUT = os.path.join(HERE, "results")
ATOL = RTOL = 1e-4
BITS = 10
NDRAW = 16
torch.set_num_threads(int(os.environ.get("S124_THREADS", "6")))

SHARD = int(sys.argv[1]) if len(sys.argv) > 1 else 0
NSHARDS = int(sys.argv[2]) if len(sys.argv) > 2 else 1


def round_bits(x, b):
    if x.dtype != torch.float32:
        return x
    shift = 23 - b
    if shift <= 0:
        return x
    flat = x.contiguous().reshape(-1)
    xi = flat.view(torch.int32)
    lsb = (xi >> shift) & 1
    half = (1 << (shift - 1)) - 1
    mask = ~((1 << shift) - 1)
    r = (xi + half + lsb) & mask
    return r.view(torch.float32).reshape(x.shape)


def predict(m, ins):
    m2 = copy.deepcopy(m)
    with torch.no_grad():
        for p in m2.parameters():
            p.data = round_bits(p.data, BITS)
        for buf in m2.buffers():
            buf.data = round_bits(buf.data, BITS)
        ins2 = [round_bits(t, BITS) if torch.is_tensor(t) else t for t in ins]
        x_ref = m(*ins)
        x_v = m2(*ins2)
    x_ref = torch.as_tensor(x_ref).double().flatten()
    x_v = torch.as_tensor(x_v).double().flatten()
    d = (x_v - x_ref).abs()
    gate = ATOL + RTOL * x_ref.abs()
    r = d / gate
    return dict(frac_pred=float((r > 1).double().mean()), n_over=int((r > 1).sum()),
                maxabs_d=float(d.max()), max_ratio=float(r.max()),
                n_elems=int(x_ref.numel()), ref_max_abs=float(x_ref.abs().max()))


def main():
    s123 = [json.loads(l) for l in open(os.path.join(OUT, "s123_shared_draw.jsonl"))]
    rows = [r for r in s123 if r.get("status") == "ok" and r.get("label") == "TF32_TENSOROP"]
    rows.sort(key=lambda r: (r["level"], r["pid"]))
    rows = [r for i, r in enumerate(rows) if i % NSHARDS == SHARD]
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"s124_band_model_sh{SHARD}.jsonl")
    open(path, "w").close()
    n = 0
    for i, row in enumerate(rows, 1):
        lv, pid = row["level"], row["pid"]
        for d in range(NDRAW):
            t0 = time.time()
            rec = dict(level=lv, pid=pid, draw=d, seed=d, protocol="s110",
                       label=row.get("label"), op_class=row.get("op_class"))
            try:
                m, ins, fname = kb_draw.build(lv, pid, d, protocol="s110", device="cpu")
                rec["task_file"] = fname
                rec["V_b10"] = predict(m, ins)
                rec["status"] = "ok"
                if d == 0:
                    ref = (row.get("V_b10") or {}).get("frac_pred")
                    got = rec["V_b10"]["frac_pred"]
                    rec["k1_rel_s123"] = abs(got - ref) / ref if ref else None
            except Exception as e:
                rec.update(status="error", error=f"{type(e).__name__}: {e}",
                           tb=traceback.format_exc()[-400:])
            rec["t_s"] = round(time.time() - t0, 1)
            with open(path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            n += 1
            print(f"[sh{SHARD} {i}/{len(rows)} d{d}] L{lv}-{pid} {rec['status']} "
                  f"pred={(rec.get('V_b10') or {}).get('frac_pred')} t={rec['t_s']}s", flush=True)
    print(f"shard {SHARD} done {n} cells", flush=True)


if __name__ == "__main__":
    main()
