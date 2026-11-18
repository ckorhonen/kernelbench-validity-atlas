#!/usr/bin/env python3
"""s122e (declared post-hoc diagnostic, no verdict): s120's TF32-input model evaluated under the
s110 draw protocol, so model and measured frac share one draw.

CPU only:  CUDA_VISIBLE_DEVICES="" ~/kernelbench/.venv/bin/python s122e_model_same_draw.py
"""
import json
import os
import sys
import time
import traceback

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from s120_tail_falsifier import load_task  # noqa: E402
from s121_component import predict  # noqa: E402

OUT = os.path.join(HERE, "results")
RECORDED = {(2, 95): 0.0023113489151000977, (2, 25): 0.00045240715481430964,
            (2, 77): 0.03125, (2, 81): 0.0001600980758669922}
RESEEDED = {(2, 95): 0.002213120460510254, (2, 25): 2.421879843759688e-07,
            (2, 77): 0.0078125, (2, 81): 0.00017142295837402344}
S120_PRED = {(2, 95): 0.0485, (2, 25): 3.6e-7, (2, 77): 0.0078, (2, 81): None}


def run(level, pid):
    rec = dict(level=level, pid=pid, recorded_frac=RECORDED[(level, pid)],
               reseeded_frac=RESEEDED[(level, pid)], s120_pred=S120_PRED[(level, pid)])
    t0 = time.time()
    try:
        mod, fname = load_task(level, pid)
        rec["task_file"] = fname
        torch.manual_seed(0)
        init = mod.get_init_inputs() if hasattr(mod, "get_init_inputs") else []
        inputs = mod.get_inputs()
        m = mod.Model(*init).eval()
        for p in m.parameters():
            p.data = p.data.float()
        inputs = [t.float() if torch.is_tensor(t) else t for t in inputs]
        rec["V_w"] = predict(m, inputs, True, False)["frac_pred"]
        rec["V_x"] = predict(m, inputs, False, True)["frac_pred"]
        rec["V_b"] = predict(m, inputs, True, True)["frac_pred"]
        for k in ("V_w", "V_x", "V_b"):
            rec[f"ratio_{k}_to_recorded"] = (rec[k] / rec["recorded_frac"]
                                            if rec["recorded_frac"] else None)
            rec[f"ratio_{k}_to_reseeded"] = (rec[k] / rec["reseeded_frac"]
                                            if rec["reseeded_frac"] else None)
        rec["status"] = "ok"
    except Exception as e:
        rec.update(status="error", error=f"{type(e).__name__}: {e}",
                   tb=traceback.format_exc()[-600:])
    rec["t_s"] = round(time.time() - t0, 1)
    return rec


def main():
    os.makedirs(OUT, exist_ok=True)
    recs = []
    for level, pid in RECORDED:
        r = run(level, pid)
        recs.append(r)
        print(json.dumps({k: r.get(k) for k in
                          ("pid", "status", "recorded_frac", "V_w", "V_x", "V_b",
                           "ratio_V_b_to_recorded", "ratio_V_b_to_reseeded", "s120_pred",
                           "t_s", "error")}, default=str), flush=True)
    json.dump(recs, open(os.path.join(OUT, "s122e_model_same_draw.json"), "w"), indent=1, default=str)
    print("done", len(recs))


if __name__ == "__main__":
    main()
