#!/usr/bin/env python3
"""s120 tail falsifier: CPU TF32-input-rounding emulation vs measured frac_1e-4.

Frozen prereg: lab/s120_prereg.md. No fitted parameters.
Run on spark CPU:  CUDA_VISIBLE_DEVICES="" ~/kernelbench/.venv/bin/python s120_tail_falsifier.py
"""
import copy
import glob
import importlib.util
import json
import os
import sys
import time
import traceback

import torch

KB = os.path.expanduser("~/kernelbench/KernelBench/KernelBench")
if not os.path.isdir(KB):
    KB = os.path.expanduser("~/kernelbench/KernelBench")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
ATOL = RTOL = 1e-4
torch.set_num_threads(int(os.environ.get("S120_THREADS", "20")))


def to_tf32(x):
    """Round fp32 tensor to TF32 (10 explicit mantissa bits) with RNE on the 13 dropped bits."""
    if x.dtype != torch.float32:
        return x
    flat = x.contiguous().reshape(-1)
    xi = flat.view(torch.int32)
    lsb = (xi >> 13) & 1
    r = (xi + 0x0FFF + lsb) & ~0x1FFF
    return r.view(torch.float32).reshape(x.shape)


def load_task(level, pid):
    pat = os.path.join(KB, f"level{level}", f"{pid}_*.py")
    hits = sorted(glob.glob(pat))
    if not hits:
        raise FileNotFoundError(pat)
    spec = importlib.util.spec_from_file_location(f"kb_l{level}_{pid}", hits[0])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, os.path.basename(hits[0])


def run_row(row):
    rec = dict(row)
    t0 = time.time()
    try:
        mod, fname = load_task(row["level"], row["pid"])
        rec["task_file"] = fname
        torch.manual_seed(0)
        init = mod.get_init_inputs()
        m = mod.Model(*init).eval()
        for p in m.parameters():
            p.data = p.data.float()
        torch.manual_seed(0)
        inputs = [t.float() if torch.is_tensor(t) else t for t in mod.get_inputs()]
        m_tf = copy.deepcopy(m)
        with torch.no_grad():
            for p in m_tf.parameters():
                p.data = to_tf32(p.data)
            for b in m_tf.buffers():
                b.data = to_tf32(b.data)
            in_tf = [to_tf32(t) if torch.is_tensor(t) else t for t in inputs]
            x_ref = m(*inputs)
            x_tf = m_tf(*in_tf)
        if not torch.is_tensor(x_ref):
            x_ref = torch.as_tensor(x_ref)
            x_tf = torch.as_tensor(x_tf)
        x_ref = x_ref.double().flatten()
        x_tf = x_tf.double().flatten()
        d = (x_tf - x_ref).abs()
        gate = ATOL + RTOL * x_ref.abs()
        n = int(x_ref.numel())
        rec.update(
            status="ok",
            n_elems=n,
            frac_pred=float((d > gate).double().mean()),
            maxabs_d=float(d.max()),
            max_ratio=float((d / gate).max()),
            ref_max_abs=float(x_ref.abs().max()),
            absx_q={str(q): float(torch.quantile(x_ref.abs(), q)) for q in (0.5, 0.9, 0.99, 0.999, 0.9999)},
        )
    except Exception as e:
        rec.update(status="error", error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-600:])
    rec["t_s"] = round(time.time() - t0, 1)
    return rec


def spearman(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = rank(xs), rank(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def main():
    rows = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "s120_rows.json")))
    os.makedirs(OUT, exist_ok=True)
    recs = []
    for i, row in enumerate(rows, 1):
        rec = run_row(row)
        recs.append(rec)
        print(f"[{i}/{len(rows)}] {row['level']}-{row['pid']} {row['op_class']} {rec['status']} "
              f"frac_pred={rec.get('frac_pred')} frac_meas={row['frac_meas']} t={rec['t_s']}s", flush=True)
        with open(os.path.join(OUT, "s120_tail_falsifier.jsonl"), "w") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")

    ok = [r for r in recs if r["status"] == "ok"]
    in_dom = [r for r in ok if r["label"] == "TF32_TENSOROP"]
    out_dom = [r for r in ok if r["label"] != "TF32_TENSOROP"]
    scored = [r for r in in_dom if r["frac_meas"] > 0]
    zero = [r for r in in_dom if r["frac_meas"] == 0]
    ratios = [r["frac_pred"] / r["frac_meas"] for r in scored]
    bad_ratio = sum(1 for q in ratios if not (0.5 <= q <= 2.0))
    zero_pass = sum(1 for r in zero if r["frac_pred"] <= 1e-4)
    rho_rank = spearman([r["frac_pred"] for r in in_dom], [r["frac_meas"] for r in in_dom]) if len(in_dom) >= 3 else float("nan")

    k1_fire = rho_rank < 0.5
    k2_fire = bad_ratio >= 4
    if k1_fire or k2_fire:
        verdict = "TAIL_FAILS"
    else:
        verdict = "TAIL_COMPOSES"

    summary = dict(
        prereg="lab/s120_prereg.md",
        n_rows=len(rows), n_ok=len(ok), n_error=len(rows) - len(ok),
        n_in_domain=len(in_dom), n_out_domain=len(out_dom),
        n_scored_positive=len(scored), n_zero=len(zero),
        rho_rank=rho_rank, k1_fire=k1_fire,
        ratios={f"L{r['level']}-{r['pid']}": round(r["frac_pred"] / r["frac_meas"], 3) for r in scored},
        n_bad_ratio=bad_ratio, k2_fire=k2_fire,
        zero_rows_pass=f"{zero_pass}/{len(zero)}",
        out_domain={f"L{r['level']}-{r['pid']}": dict(frac_pred=r["frac_pred"], frac_meas=r["frac_meas"],
                                                      ratio=(r["frac_pred"] / r["frac_meas"] if r["frac_meas"] else None))
                    for r in out_dom},
        verdict=verdict,
        errors={f"L{r['level']}-{r['pid']}": r.get("error") for r in recs if r["status"] != "ok"},
    )
    json.dump(summary, open(os.path.join(OUT, "s120_tail_falsifier_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1)[:2500])


if __name__ == "__main__":
    main()
