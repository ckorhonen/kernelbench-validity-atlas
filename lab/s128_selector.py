#!/usr/bin/env python3
"""s128: reference-conditional admissibility selector vs arm-class baseline.
Frozen prereg: lab/s128_prereg.md (committed before execution)."""
import json, os, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import kb_draw

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
ROWS = [
    (1, 54, "conv", 4.854, 244047872),
    (1, 63, "conv", 5.346, 2139103232),
    (2, 4, "conv", 3.513, 528515072),
    (2, 32, "conv", 3.517, 4129024),
    (1, 57, "conv_transpose", 5.029, 538970112),
    (1, 68, "conv_transpose", 3.316, 312508416),
    (1, 74, "conv_transpose", 3.296, 268460032),
    (2, 10, "conv_transpose", 1.323, 8192),
    (1, 6, "gemm", 3.370, 65536),
    (2, 30, "gemm", 13.237, 8388608),
    (2, 53, "gemm", 1.378, 16777216),
    (2, 75, "gemm", 7.786, 8388608),
    (1, 50, "conv", 0.010, 74342400),
    (2, 43, "conv", 0.089, 262144),
    (1, 72, "conv_transpose", 0.001, 28311552),
    (2, 49, "conv_transpose", 0.006, 134217728),
    (1, 8, "gemm", 0.584, 48581805),
    (2, 9, "gemm", 0.000, 8388608),
    (2, 64, "gemm", 0.006, 1024),
    (1, 11, "elementwise", 1.365, 805306368),
    (1, 23, "softmax", 0.000, 1610612736),
    (1, 31, "other", 0.000, 1610612736),
    (1, 44, "pool", 0.001, 536879104),
    (1, 52, "reduction", 0.000, 524160),
    (1, 92, "reduction", 0.045, 1073741824),
    (2, 48, "conv", 1.100, 110215168),
    (2, 14, "gemm", 1647.794, 1024),
    (2, 18, "gemm", 122.316, 1024),
    (1, 66, "conv", 4.839, 108437504),
]
GATES = [1e-4, 1e-2]
ARM_PROC = {"compile_B": (True, True), "compile_off": (False, False), "ref_A": (False, True)}
REF_PROC = (True, True)

def set_flags(matmul_tf32, cudnn_tf32):
    torch.backends.cuda.matmul.allow_tf32 = bool(matmul_tf32)
    torch.backends.cudnn.allow_tf32 = bool(cudnn_tf32)

def rho_ew(a, b, g):
    a = torch.as_tensor(a).double(); b = torch.as_tensor(b).double()
    if a.shape != b.shape: a = a.reshape(b.shape)
    d = (a - b).abs(); gate = g + g * b.abs()
    r = d / gate
    return dict(rho=float(r.max()), frac=float((r > 1).double().mean()), n_over=int((r > 1).sum()))

def timeit(fn, reps=5):
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.time(); out = fn(); torch.cuda.synchronize(); ts.append(time.time() - t0)
    ts.sort()
    return ts[len(ts)//2], out

def profile_label(m, ins):
    from torch.profiler import profile, ProfilerActivity
    try:
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            with torch.no_grad():
                m(*ins)
        ev = [e for e in prof.key_averages() if e.self_device_time_total > 0]
        if not ev: return None
        ev.sort(key=lambda e: -e.self_device_time_total)
        return ev[0].key
    except Exception as e:
        return f"PROFILE_FAIL {type(e).__name__}"

def run_row(level, pid, op_class, recorded_rho):
    rec = dict(level=level, pid=pid, op_class=op_class, recorded_rho=recorded_rho)
    t0 = time.time()
    try:
        set_flags(*REF_PROC)
        m, ins, fname = kb_draw.build(level, pid, seed=0, protocol="s110")
        rec["task_file"] = fname
        rec["label_B_top1"] = profile_label(m, ins)
        with torch.no_grad():
            refB = torch.as_tensor(m(*ins)).float()
            refB2 = torch.as_tensor(m(*ins)).float()
            rec["K1_bit_identical"] = bool((refB - refB2).abs().max() == 0.0)
            del refB2
            set_flags(False, True)
            refA = torch.as_tensor(m(*ins)).float()
            set_flags(*REF_PROC)
            anchor = kb_draw.fp64_anchor(m, ins, chunk=16)
            info = kb_draw.LAST_ANCHOR_INFO
            rec["anchor"] = dict(path=info.get("path"), self_rel=(info.get("self_check") or {}).get("rel"),
                                 shape=info.get("shape"))
            rec["ref_dev"] = {f"{g:g}": rho_ew(refB, anchor, g) for g in GATES}
            rec["refA_vs_refB"] = {f"{g:g}": rho_ew(refA, refB, g) for g in GATES}
            rec["refA_dev"] = {f"{g:g}": rho_ew(refA, anchor, g) for g in GATES}
            # chunk invariance control on the first conv row handled by caller flag
            arms = {"ref_A": dict(out=refA, ok=True, time_med_s=None)}
            for name in ("compile_B", "compile_off"):
                set_flags(*ARM_PROC[name])
                try:
                    cm = torch.compile(m, dynamic=False)
                    with torch.no_grad():
                        cm(*ins)
                    tmed, out = timeit(lambda: cm(*ins))
                    arms[name] = dict(out=out, time_med_s=tmed, ok=True)
                except Exception as e:
                    arms[name] = dict(out=None, ok=False, error=f"{type(e).__name__}: {e}")
                set_flags(*REF_PROC)
            tmed_ref, _ = timeit(lambda: m(*ins))
            rec["ref_time_med_s"] = tmed_ref
            scoring = {}
            for name, a in arms.items():
                if not a.get("ok"):
                    scoring[name] = dict(ok=False, error=a.get("error")); continue
                y = a["out"]; row = dict(ok=True, time_med_s=a.get("time_med_s"))
                for g in GATES:
                    vs_ref = rho_ew(y, refB, g); vs_anchor = rho_ew(y, anchor, g)
                    pass_ref = vs_ref["rho"] <= 1.0; pass_anchor = vs_anchor["rho"] <= 1.0
                    row[f"{g:g}"] = dict(vs_ref=vs_ref, vs_anchor=vs_anchor,
                                         pass_ref=bool(pass_ref), pass_anchor=bool(pass_anchor),
                                         false_reject=bool((not pass_ref) and pass_anchor),
                                         false_accept=bool(pass_ref and (not pass_anchor)))
                scoring[name] = row
                del y
            rec["scoring"] = scoring
            rec["ok"] = True
        del refB, refA, anchor
        torch.cuda.empty_cache()
        rec["wall_s"] = round(time.time()-t0, 1)
    except Exception as e:
        rec["ok"] = False
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc()[-1200:]
        rec["wall_s"] = round(time.time()-t0, 1)
        torch.cuda.empty_cache()
    return rec

def main():
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "s128_selector.jsonl")
    print(f"PREREG lab/s128_prereg.md; {len(ROWS)} rows x 3 arms", flush=True)
    with open(path, "w") as f:
        for level, pid, op_class, rho_rec, tot in ROWS:
            rec = run_row(level, pid, op_class, rho_rec)
            f.write(json.dumps(rec)+"\n"); f.flush()
            print(f"L{level}/{pid} {op_class} ok={rec.get('ok')} {rec.get('wall_s')}s", flush=True)
    print("done", path)

if __name__ == "__main__":
    main()
