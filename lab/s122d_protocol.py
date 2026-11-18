#!/usr/bin/env python3
"""s122d (declared post-hoc diagnostic, no verdict): reproduce the map producer's draw protocol.

s110_band.py draws under ONE manual_seed(d): get_init_inputs(), then get_inputs(), then Model(*init)
(weight init consumes the same stream). s120/s121/s122 reseed before get_inputs(), so the same
"draw 0" is a DIFFERENT (weights, inputs) pair. This leg runs the s110 protocol verbatim and checks
whether the recorded draw-0 fracs reproduce.

Run on spark GPU:  ~/kernelbench/.venv/bin/python s122d_protocol.py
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
from s122_fp64_anchor import ATOL, RTOL, CHUNK, load_task  # noqa: E402

OUT = os.path.join(HERE, "results")
RECORDED = {  # s110_band.jsonl draw-0 strict fracs, read back from the committed artifact
    (2, 95): 0.0023113489151000977,
    (2, 25): 0.00045240715481430964,
    (2, 77): 0.03125,
    (2, 81): 0.0001600980758669922,
}
DRAWS = [0, 1]


def run(level, pid, draw):
    rec = dict(level=level, pid=pid, draw=draw, seed=draw,
               recorded_frac=RECORDED[(level, pid)])
    t0 = time.time()
    try:
        mod, fname = load_task(level, pid)
        rec["task_file"] = fname
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        # --- s110_band.py protocol verbatim: one seed, inputs before model construction
        torch.manual_seed(draw)
        init = mod.get_init_inputs() if hasattr(mod, "get_init_inputs") else []
        inputs = mod.get_inputs()
        model = mod.Model(*init).cuda().eval()
        ins = [x.cuda() if torch.is_tensor(x) else x for x in inputs]
        with torch.no_grad():
            ref = torch.as_tensor(model(*ins)).float()
            m64 = copy.deepcopy(model).double()
            in64 = [t.double() if torch.is_tensor(t) else t for t in ins]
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
            rec["rho_ew"] = float(r.max())
            rec["rel_q50"] = float((d / anchor.abs().clamp_min(1e-30)).flatten().double()
                                   .quantile(0.5))
        rec["reproduced"] = bool(abs(rec["frac"] - rec["recorded_frac"]) <= 1e-12)
        rec["ratio"] = rec["frac"] / rec["recorded_frac"] if rec["recorded_frac"] else None
        rec["status"] = "ok"
    except Exception as e:
        rec.update(status="error", error=f"{type(e).__name__}: {e}",
                   tb=traceback.format_exc()[-800:])
    rec["t_s"] = round(time.time() - t0, 1)
    return rec


def main():
    os.makedirs(OUT, exist_ok=True)
    recs = []
    for level, pid in RECORDED:
        for d in DRAWS:
            r = run(level, pid, d)
            recs.append(r)
            print(json.dumps({k: r.get(k) for k in
                              ("pid", "draw", "status", "frac", "recorded_frac", "ratio",
                               "reproduced", "rho_ew", "t_s", "error")}, default=str), flush=True)
    with open(os.path.join(OUT, "s122d_protocol.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r, default=str) + "\n")
    json.dump(recs, open(os.path.join(OUT, "s122d_protocol.json"), "w"), indent=1, default=str)
    print("done", len(recs))


if __name__ == "__main__":
    main()
