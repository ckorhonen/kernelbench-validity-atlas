#!/usr/bin/env python3
"""s128 single-row runner (one process per row: isolates OOM; driver sets a wall cap).
Usage: s128_one.py LEVEL PID OP_CLASS RECORDED_RHO OUT_JSONL"""
import json, os, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import kb_draw

GATES = [1e-4, 1e-2]
REF_PROC = (True, True)
ARM_PROC = {"compile_B": (True, True), "compile_off": (False, False), "ref_A": (False, True)}
BIG = 4e8


def set_flags(mm, cc):
    torch.backends.cuda.matmul.allow_tf32 = bool(mm)
    torch.backends.cudnn.allow_tf32 = bool(cc)


def rho_ew(a, b, g):
    a = torch.as_tensor(a).double(); b = torch.as_tensor(b).double()
    if a.shape != b.shape: a = a.reshape(b.shape)
    r = (a - b).abs() / (g + g * b.abs())
    return dict(rho=float(r.max()), frac=float((r > 1).double().mean()), n_over=int((r > 1).sum()))


def timeit(fn, reps=5):
    torch.cuda.synchronize(); ts = []
    for _ in range(reps):
        t0 = time.time(); out = fn(); torch.cuda.synchronize(); ts.append(time.time() - t0)
    ts.sort(); return ts[len(ts)//2], out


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


def vs_anchor(m, ins, y, total, g):
    """Anchor comparison; streamed for large populations so no full fp64 copy is held.
    Falls back to a whole-model fp64 call when the chunked path cannot map rows."""
    def whole():
        import copy as _c
        m64 = _c.deepcopy(m).double()
        in64 = [t.double() if torch.is_tensor(t) else t for t in ins]
        with torch.no_grad():
            anchor = torch.as_tensor(m64(*in64)).double()
        out = kb_draw.frac_vs_anchor(y, anchor, atol=g, rtol=g)
        out["path"] = "whole_fallback"; out["self_rel"] = None
        del anchor
        return out
    try:
        if total > BIG:
            r = kb_draw.anchor_rho_stream(m, ins, y, atol=g, rtol=g, chunk=8)
            return dict(rho=r["rho_ew"], frac=r["frac"], n_over=r["n_over"],
                        path=r["path"], self_rel=r.get("self_check"))
        anchor = kb_draw.fp64_anchor(m, ins, chunk=16)
        info = kb_draw.LAST_ANCHOR_INFO
        out = kb_draw.frac_vs_anchor(y, anchor, atol=g, rtol=g)
        out["rho"] = out.pop("rho_ew")
        out["path"] = info.get("path"); out["self_rel"] = (info.get("self_check") or {}).get("rel")
        del anchor
        return out
    except Exception:
        return whole()


def run(level, pid, op_class, recorded_rho, total):
    rec = dict(level=level, pid=pid, op_class=op_class, recorded_rho=recorded_rho, total=total)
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
            rec["ref_dev"] = {f"{g:g}": vs_anchor(m, ins, refB, total, g) for g in GATES}
            rec["refA_vs_refB"] = {f"{g:g}": rho_ew(refA, refB, g) for g in GATES}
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
                    vr = rho_ew(y, refB, g)
                    va = vs_anchor(m, ins, y, total, g)
                    pr = vr["rho"] <= 1.0; pa = va["rho"] <= 1.0
                    row[f"{g:g}"] = dict(vs_ref=vr, vs_anchor=va, pass_ref=bool(pr), pass_anchor=bool(pa),
                                         false_reject=bool((not pr) and pa),
                                         false_accept=bool(pr and (not pa)))
                scoring[name] = row
                del y
            rec["scoring"] = scoring
            rec["ok"] = True
        rec["wall_s"] = round(time.time()-t0, 1)
    except Exception as e:
        rec["ok"] = False; rec["error"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc()[-1200:]
        rec["wall_s"] = round(time.time()-t0, 1)
    return rec


if __name__ == "__main__":
    level, pid, op_class, rr, total = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), int(sys.argv[5])
    out = sys.argv[6]
    rec = run(level, pid, op_class, rr, total)
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"L{level}/{pid} {op_class} ok={rec.get('ok')} {rec.get('wall_s')}s {rec.get('error','')}", flush=True)
