#!/usr/bin/env python3
"""s121 component decomposition: which operand's TF32 rounding carries s120's magnitude failures.

Frozen prereg: lab/s121_prereg.md (committed before this runner executes).
CPU only:  CUDA_VISIBLE_DEVICES="" ~/kernelbench/.venv/bin/python s121_component.py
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
PIDS = [(2, 95), (2, 25), (2, 77), (2, 81), (1, 81), (2, 26)]
FAILING = [(2, 95), (2, 25), (2, 77)]
CONTROLS_IN = [(2, 81), (1, 81)]
CONTROL_OUT = [(2, 26)]


def predict(mod, inputs, weights_tf, inputs_tf):
    m2 = copy.deepcopy(mod)
    with torch.no_grad():
        if weights_tf:
            for p in m2.parameters():
                p.data = to_tf32(p.data)
            for b in m2.buffers():
                b.data = to_tf32(b.data)
        ins = [to_tf32(t) if (inputs_tf and torch.is_tensor(t)) else t for t in inputs]
        x_ref = mod(*inputs)
        x_v = m2(*ins)
    x_ref = torch.as_tensor(x_ref).double().flatten()
    x_v = torch.as_tensor(x_v).double().flatten()
    d = (x_v - x_ref).abs()
    gate = ATOL + RTOL * x_ref.abs()
    return dict(
        frac_pred=float((d > gate).double().mean()),
        n_over=int((d > gate).sum()),
        maxabs_d=float(d.max()),
        max_ratio=float((d / gate).max()),
        n_elems=int(x_ref.numel()),
        ref_max_abs=float(x_ref.abs().max()),
    )


def run(level, pid):
    rec = dict(level=level, pid=pid, t_s=None)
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
        rec["status"] = "ok"
        rec["V_w"] = predict(m, inputs, True, False)
        rec["V_x"] = predict(m, inputs, False, True)
        rec["V_b"] = predict(m, inputs, True, True)
    except Exception as e:
        rec.update(status="error", error=f"{type(e).__name__}: {e}")
    rec["t_s"] = round(time.time() - t0, 1)
    return rec


def main():
    s120_rows = {(r["level"], r["pid"]): r for r in json.load(open(os.path.join(HERE, "s120_rows.json")))}
    s120_recs = {}
    p = os.path.join(OUT, "s120_tail_falsifier.jsonl")
    if os.path.exists(p):
        for line in open(p):
            r = json.loads(line)
            s120_recs[(r["level"], r["pid"])] = r
    os.makedirs(OUT, exist_ok=True)
    recs = []
    for i, (lv, pid) in enumerate(PIDS, 1):
        rec = run(lv, pid)
        row = s120_rows.get((lv, pid), {})
        rec["frac_meas"] = row.get("frac_meas")
        rec["rho_ew"] = row.get("rho_ew")
        rec["label"] = row.get("label")
        rec["op_class"] = row.get("op_class")
        s120 = s120_recs.get((lv, pid), {})
        rec["s120_frac_pred"] = s120.get("frac_pred")
        recs.append(rec)
        print(f"[{i}/{len(PIDS)}] L{lv}-{pid} {rec['status']} "
              f"V_w={rec.get('V_w',{}).get('frac_pred')} V_x={rec.get('V_x',{}).get('frac_pred')} "
              f"V_b={rec.get('V_b',{}).get('frac_pred')} meas={rec['frac_meas']} t={rec['t_s']}s", flush=True)
        with open(os.path.join(OUT, "s121_component.jsonl"), "w") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")

    ok = [r for r in recs if r["status"] == "ok"]
    # K1 tie-out on V_b vs s120
    tie = []
    for r in ok:
        a, b = r.get("V_b", {}).get("frac_pred"), r.get("s120_frac_pred")
        rel = abs(a - b) / b if (a is not None and b) else None
        tie.append(dict(row=f"L{r['level']}-{r['pid']}", rel=rel))
    k1_fail = [t for t in tie if t["rel"] is None or t["rel"] > 1e-6]

    def explanatory(rec, variant):
        fm = rec.get("frac_meas") or 0.0
        fp = rec.get(variant, {}).get("frac_pred")
        if not fm or fp is None:
            return None
        q = fp / fm
        return (0.5 <= q <= 2.0), q

    localised, mixed, unexplained = [], [], []
    per_row = {}
    for r in ok:
        key = f"L{r['level']}-{r['pid']}"
        e = {v: explanatory(r, v) for v in ("V_w", "V_x", "V_b")}
        per_row[key] = {v: (None if e[v] is None else dict(explains=e[v][0], ratio=round(e[v][1], 4))) for v in e}
        if (r["level"], r["pid"]) in FAILING:
            ex = [v for v in ("V_w", "V_x") if e[v] and e[v][0]]
            if len(ex) == 1:
                localised.append(key)
            elif len(ex) == 0:
                unexplained.append(key)
            else:
                mixed.append(key)

    if k1_fail:
        verdict = "INSTRUMENT_FAILED"
    elif localised:
        verdict = "COMPONENT_LOCALISED"
    elif unexplained and len(unexplained) == len(FAILING):
        verdict = "COMPONENT_UNEXPLAINED"
    else:
        verdict = "COMPONENT_MIXED"

    ctrl = {f"L{r['level']}-{r['pid']}": per_row[f"L{r['level']}-{r['pid']}"]["V_b"] for r in ok
            if (r["level"], r["pid"]) in CONTROLS_IN + [CONTROL_OUT]}
    summary = dict(prereg="lab/s121_prereg.md", n_ok=len(ok), k1_tieout=tie, k1_fail=k1_fail,
                   per_row=per_row, localised=localised, mixed=mixed, unexplained=unexplained,
                   controls=ctrl, verdict=verdict,
                   errors={f"L{r['level']}-{r['pid']}": r.get("error") for r in recs if r["status"] != "ok"})
    json.dump(summary, open(os.path.join(OUT, "s121_component_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1)[:3000])


if __name__ == "__main__":
    main()
