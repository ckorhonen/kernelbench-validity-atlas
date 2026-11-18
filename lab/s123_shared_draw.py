#!/usr/bin/env python3
"""s123 shared-draw rescore: s120's tail model and s121's component decomposition run on the SAME draw the
map producer used (protocol="s110"), so prediction and recorded frac are not cross-protocol.

Frozen prereg: lab/s123_prereg.md (committed before the first row).
CPU only:  CUDA_VISIBLE_DEVICES="" ~/kernelbench/.venv/bin/python s123_shared_draw.py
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
SEED = 0
torch.set_num_threads(int(os.environ.get("S123_THREADS", "20")))
BITS_MAIN = 10
BITS_SENS = (12, 14)


def round_bits(x, b):
    """Round fp32 tensor to b explicit mantissa bits, RNE on the dropped bits. b=10 reproduces s120's to_tf32."""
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


def predict(m, ins, bits, weight=True, inp=True):
    """frac of elements over the 1e-4 gate for the rounded-model variant vs the same model unrounded."""
    m2 = copy.deepcopy(m)
    with torch.no_grad():
        if weight:
            for p in m2.parameters():
                p.data = round_bits(p.data, bits)
            for buf in m2.buffers():
                buf.data = round_bits(buf.data, bits)
        ins2 = [round_bits(t, bits) if (inp and torch.is_tensor(t)) else t for t in ins]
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
    rows = json.load(open(os.path.join(HERE, "s120_rows.json")))
    os.makedirs(OUT, exist_ok=True)
    recs = []
    for i, row in enumerate(rows, 1):
        rec = dict(level=row["level"], pid=row["pid"], op_class=row.get("op_class"),
                   label=row.get("label"), rho_ew=row.get("rho_ew"), frac_meas=row.get("frac_meas"),
                   protocol="s110", seed=SEED)
        t0 = time.time()
        try:
            m, ins, fname = kb_draw.build(row["level"], row["pid"], SEED, protocol="s110", device="cpu")
            rec["task_file"] = fname
            rec["V_b10"] = predict(m, ins, BITS_MAIN)
            if row.get("frac_meas", 0) > 0 and row.get("label") == "TF32_TENSOROP":
                for b in BITS_SENS:
                    rec[f"V_b{b}"] = predict(m, ins, b)
            rec["status"] = "ok"
        except Exception as e:
            rec.update(status="error", error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-600:])
        rec["t_s"] = round(time.time() - t0, 1)
        recs.append(rec)
        with open(os.path.join(OUT, "s123_shared_draw.jsonl"), "w") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")
        fp = (rec.get("V_b10") or {}).get("frac_pred")
        print(f"[{i}/{len(rows)}] L{row['level']}-{row['pid']} {rec['status']} pred={fp} meas={row.get('frac_meas')} "
              f"t={rec['t_s']}s", flush=True)
    print("leg A done", len(recs), flush=True)

    # leg B: component decomposition on the shared draw (s121's population)
    PIDS = [(2, 95), (2, 25), (2, 77), (2, 81), (1, 81), (2, 26)]
    by_key = {(r["level"], r["pid"]): r for r in recs}
    crecs = []
    for i, (lv, pid) in enumerate(PIDS, 1):
        rec = dict(level=lv, pid=pid, protocol="s110", seed=SEED)
        row = next((r for r in rows if r["level"] == lv and r["pid"] == pid), {})
        rec.update(frac_meas=row.get("frac_meas"), rho_ew=row.get("rho_ew"),
                   label=row.get("label"), op_class=row.get("op_class"))
        t0 = time.time()
        try:
            m, ins, fname = kb_draw.build(lv, pid, SEED, protocol="s110", device="cpu")
            rec["task_file"] = fname
            rec["V_w"] = predict(m, ins, BITS_MAIN, weight=True, inp=False)
            rec["V_x"] = predict(m, ins, BITS_MAIN, weight=False, inp=True)
            rec["V_b"] = predict(m, ins, BITS_MAIN, weight=True, inp=True)
            rec["s123_V_b10"] = (by_key.get((lv, pid)) or {}).get("V_b10", {}).get("frac_pred")
            rec["status"] = "ok"
        except Exception as e:
            rec.update(status="error", error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-600:])
        rec["t_s"] = round(time.time() - t0, 1)
        crecs.append(rec)
        with open(os.path.join(OUT, "s123_component.jsonl"), "w") as fh:
            for r in crecs:
                fh.write(json.dumps(r) + "\n")
        print(f"[B{i}/{len(PIDS)}] L{lv}-{pid} {rec['status']} V_w={(rec.get('V_w') or {}).get('frac_pred')} "
              f"V_x={(rec.get('V_x') or {}).get('frac_pred')} V_b={(rec.get('V_b') or {}).get('frac_pred')} "
              f"meas={rec['frac_meas']} t={rec['t_s']}s", flush=True)
    print("leg B done", len(crecs), flush=True)


if __name__ == "__main__":
    main()
