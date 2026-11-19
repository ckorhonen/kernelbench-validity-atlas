#!/usr/bin/env python3
"""s127: close the s126 instrument debt (2-D matmul anchor) and score gemm rows at both gates.
Frozen prereg: lab/s127_prereg.md, committed before execution.
"""
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import kb_draw

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
ROWS = [(1, 9, "HIGH", "repair"), (1, 7, "HIGH", "repair"),
        (1, 66, "HIGH", "tieout"), (2, 34, "HIGH", "tieout")]
GATES = [1e-4, 1e-2]


def set_flags(matmul_tf32, cudnn_tf32):
    torch.backends.cuda.matmul.allow_tf32 = bool(matmul_tf32)
    torch.backends.cudnn.allow_tf32 = bool(cudnn_tf32)


def rho_ew(a, b, g):
    a = torch.as_tensor(a).double()
    b = torch.as_tensor(b).double()
    if a.shape != b.shape:
        a = a.reshape(b.shape)
    d = (a - b).abs()
    gate = g + g * b.abs()
    r = d / gate
    return dict(rho=float(r.max()), frac=float((r > 1).double().mean()), n_over=int((r > 1).sum()))


def timeit(fn, reps=7):
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.time()
        out = fn()
        torch.cuda.synchronize()
        ts.append(time.time() - t0)
    ts.sort()
    return ts[len(ts) // 2], out


def run_row(level, pid, stratum, kind):
    rec = dict(level=level, pid=pid, stratum=stratum, kind=kind)
    t0 = time.time()
    try:
        set_flags(True, True)
        m, ins, fname = kb_draw.build(level, pid, seed=0, protocol="s110")
        rec["task_file"] = fname
        rec["in_shapes"] = [list(t.shape) for t in ins if torch.is_tensor(t)]
        with torch.no_grad():
            refB = torch.as_tensor(m(*ins)).float()
            refB2 = torch.as_tensor(m(*ins)).float()
            rec["K1_bit_identical"] = bool((refB - refB2).abs().max() == 0.0)
            rec["out_shape"] = list(refB.shape)
            del refB2
            set_flags(False, True)
            refA = torch.as_tensor(m(*ins)).float()
            set_flags(True, True)
            anchor, ainfo = kb_draw.fp64_anchor_ex(m, ins, chunk=16)
            rec["anchor"] = ainfo
            rec["ref_dev"] = {f"{g:g}": rho_ew(refB, anchor, g) for g in GATES}
            rec["refA_vs_refB"] = {f"{g:g}": rho_ew(refA, refB, g) for g in GATES}
            rec["refA_dev"] = {f"{g:g}": rho_ew(refA, anchor, g) for g in GATES}
            if kind == "repair":
                anchor2, ainfo2 = kb_draw.fp64_anchor_ex(m, ins, chunk=64)
                d = (anchor - anchor2).abs()
                rec["anchor_chunk_invariance"] = dict(
                    rel=float(d.max() / anchor.abs().max().clamp_min(1e-30)),
                    info=ainfo2)
                del anchor2, d
            arms = {}
            for name, mm, cc in [("compile_B", True, True), ("compile_off", False, False)]:
                set_flags(mm, cc)
                try:
                    cm = torch.compile(m, dynamic=False)
                    with torch.no_grad():
                        cm(*ins)
                    tmed, out = timeit(lambda: cm(*ins))
                    arms[name] = dict(time_med_s=tmed, ok=True)
                    out = torch.as_tensor(out).float()
                    arms[name]["vs_ref"] = {f"{g:g}": rho_ew(out, refB, g) for g in GATES}
                    arms[name]["vs_anchor"] = {f"{g:g}": rho_ew(out, anchor, g) for g in GATES}
                    del out
                except Exception as e:
                    arms[name] = dict(ok=False, error=f"{type(e).__name__}: {e}")
                set_flags(True, True)
            tmed_ref, _ = timeit(lambda: m(*ins))
            rec["ref_time_med_s"] = tmed_ref
            set_flags(False, True)
            tmed_refA, _ = timeit(lambda: m(*ins))
            rec["refA_time_med_s"] = tmed_refA
            set_flags(True, True)
            rec["arms"] = arms
            # classification at each gate, anchor = ground truth
            cls = {}
            for g in GATES:
                k = f"{g:g}"
                row = {}
                for name in ("compile_B", "compile_off"):
                    a = arms.get(name, {})
                    if not a.get("ok"):
                        row[name] = "instrument_failed"
                        continue
                    pass_ref = a["vs_ref"][k]["frac"] == 0.0
                    pass_anchor = a["vs_anchor"][k]["frac"] == 0.0
                    row[name] = ("pass_both" if pass_ref and pass_anchor else
                                 "false_accept" if pass_ref and not pass_anchor else
                                 "false_reject" if pass_anchor and not pass_ref else "fail_both")
                cls[k] = row
            rec["classification"] = cls
        rec["ok"] = True
    except Exception as e:
        rec["ok"] = False
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc()[-1800:]
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


def main():
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "s127_consequence_gemm.jsonl")
    with open(path, "w") as f:
        for level, pid, stratum, kind in ROWS:
            rec = run_row(level, pid, stratum, kind)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(json.dumps({k: rec.get(k) for k in ("level", "pid", "kind", "ok", "error", "wall_s")}), flush=True)
    print("done", path)


if __name__ == "__main__":
    main()
