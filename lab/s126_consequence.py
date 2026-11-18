#!/usr/bin/env python3
"""s126: candidate-consequence matrix. Frozen prereg: lab/s126_prereg.md (committed before execution)."""
import copy, json, os, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import kb_draw

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
ROWS = [
    (1, 9, "HIGH"), (1, 66, "HIGH"), (1, 7, "HIGH"), (2, 34, "HIGH"),
    (1, 81, "BND"), (2, 48, "BND"), (2, 77, "BND"), (2, 100, "BND"),
    (2, 49, "LOW"), (1, 72, "LOW"), (1, 12, "LOW"), (2, 57, "LOW"),
    (2, 14, "COMP"), (2, 18, "COMP"),
]
GATES = [1e-4, 1e-2]

def set_flags(matmul_tf32, cudnn_tf32):
    torch.backends.cuda.matmul.allow_tf32 = bool(matmul_tf32)
    torch.backends.cudnn.allow_tf32 = bool(cudnn_tf32)

def rho_ew(a, b, g):
    a = torch.as_tensor(a).double(); b = torch.as_tensor(b).double()
    if a.shape != b.shape: a = a.reshape(b.shape)
    d = (a - b).abs(); gate = g + g * b.abs()
    r = d / gate
    return dict(rho=float(r.max()), frac=float((r > 1).double().mean()), n_over=int((r > 1).sum()))

def timeit(fn, reps=7):
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.time(); out = fn(); torch.cuda.synchronize(); ts.append(time.time() - t0)
    ts.sort()
    return ts[len(ts)//2], out

def run_row(level, pid, stratum):
    rec = dict(level=level, pid=pid, stratum=stratum)
    t0 = time.time()
    try:
        set_flags(True, True)
        m, ins, fname = kb_draw.build(level, pid, seed=0, protocol="s110")
        rec["task_file"] = fname
        with torch.no_grad():
            refB = torch.as_tensor(m(*ins)).float()
            refB2 = torch.as_tensor(m(*ins)).float()
            rec["K1_bit_identical"] = bool((refB - refB2).abs().max() == 0.0)
            set_flags(False, True)
            refA = torch.as_tensor(m(*ins)).float()
            set_flags(True, True)
            anchor = kb_draw.fp64_anchor(m, ins, chunk=16)
            # K2 CPU fp64 subsample
            try:
                m64c = copy.deepcopy(m).double().cpu()
                in64c = [t[:2].double().cpu() if torch.is_tensor(t) else t for t in ins]
                with torch.no_grad():
                    a_cpu = torch.as_tensor(m64c(*in64c)).double()
                num = (a_cpu - anchor[:a_cpu.shape[0]].cpu().double()).abs().max()
                den = a_cpu.abs().max().clamp_min(1e-30)
                rec["K2_rel"] = float(num/den); rec["K2_pass"] = bool(rec["K2_rel"] <= 1e-9)
            except Exception as e:
                rec["K2_pass"] = None; rec["K2_error"] = f"{type(e).__name__}: {e}"
            # reference deviation vs anchor at both gates
            rec["ref_dev"] = {f"{g:g}": rho_ew(refB, anchor, g) for g in GATES}
            rec["refA_vs_refB"] = {f"{g:g}": rho_ew(refA, refB, g) for g in GATES}
            rec["refA_dev"] = {f"{g:g}": rho_ew(refA, anchor, g) for g in GATES}
            # compile arms
            arms = {}
            for name, mm, cc in [("compile_B", True, True), ("compile_off", False, False)]:
                set_flags(mm, cc)
                try:
                    cm = torch.compile(m, dynamic=False)
                    with torch.no_grad():
                        cm(*ins)
                    tmed, out = timeit(lambda: cm(*ins))
                    arms[name] = dict(out=out, time_med_s=tmed, ok=True)
                except Exception as e:
                    arms[name] = dict(out=None, ok=False, error=f"{type(e).__name__}: {e}")
                set_flags(True, True)
            tmed_ref, _ = timeit(lambda: m(*ins))
            rec["ref_time_med_s"] = tmed_ref
            # score every arm against refB and anchor at both gates
            scoring = {}
            cands = {"ref_A": refA}
            for name, a in arms.items():
                if a.get("ok"): cands[name] = a["out"]
            for name, y in cands.items():
                row = {}
                for g in GATES:
                    vs_ref = rho_ew(y, refB, g); vs_anchor = rho_ew(y, anchor, g)
                    pass_ref = vs_ref["rho"] <= 1.0
                    pass_anchor = vs_anchor["rho"] <= 1.0
                    row[f"{g:g}"] = dict(vs_ref=vs_ref, vs_anchor=vs_anchor,
                                         pass_ref=bool(pass_ref), pass_anchor=bool(pass_anchor),
                                         false_reject=bool((not pass_ref) and pass_anchor),
                                         false_accept=bool(pass_ref and (not pass_anchor)))
                row["time_med_s"] = arms[name]["time_med_s"] if name in arms else None
                scoring[name] = row
            rec["scoring"] = scoring
            rec["ok"] = True
        rec["wall_s"] = round(time.time()-t0, 1)
    except Exception as e:
        rec["ok"] = False
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc()[-1500:]
        rec["wall_s"] = round(time.time()-t0, 1)
    return rec

def main():
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "s126_consequence.jsonl")
    with open(path, "w") as f:
        for level, pid, stratum in ROWS:
            rec = run_row(level, pid, stratum)
            f.write(json.dumps(rec)+"\n"); f.flush()
            print(f"L{level}/{pid} {stratum} ok={rec.get('ok')} {rec.get('wall_s')}s", flush=True)
    print("done", path)

if __name__ == "__main__":
    main()
