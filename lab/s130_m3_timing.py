#!/usr/bin/env python3
"""s130: M3 tolerance-aware admissibility — interleaved timing of the accurate arm vs the shipped procedure
on four gemm rows. Frozen prereg: lab/s130_prereg.md (committed before this file ran)."""
import copy, json, os, subprocess, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import kb_draw

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
ROWS = [(1, 7), (1, 14), (2, 39), (2, 62)]
GATES = [1e-4, 1e-2]
REPS = 9
FLUSH_MB = 128

ARMS = {
    "ref_B": ("ref", True, True),
    "ref_A": ("ref", False, False),
    "compile_B": ("compile", True, True),
    "compile_off": ("compile", False, False),
}


def set_flags(mm, cc):
    torch.backends.cuda.matmul.allow_tf32 = bool(mm)
    torch.backends.cudnn.allow_tf32 = bool(cc)


def smi(fields="clocks.sm,clocks.max.sm,power.draw,temperature.gpu,utilization.gpu"):
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        return out
    except Exception as e:
        return f"err:{type(e).__name__}"


def lock_clocks():
    try:
        mx = subprocess.run(["nvidia-smi", "--query-gpu=clocks.max.sm", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, timeout=10).stdout.strip()
        mx = int(float(mx.split()[0]))
        r = subprocess.run(["nvidia-smi", f"--lock-gpu-clocks={mx}"], capture_output=True, text=True, timeout=15)
        return dict(attempted=mx, rc=r.returncode, out=(r.stdout + r.stderr).strip()[:200])
    except Exception as e:
        return dict(attempted=None, rc=None, out=f"{type(e).__name__}: {e}")


def stream_stats(m, ins, ref, gates, chunk=16):
    """Score one arm output against the fp64 anchor at both gates, streamed where possible."""
    ref = torch.as_tensor(ref)
    m64 = copy.deepcopy(m).double()
    in64 = [t.double() if torch.is_tensor(t) else t for t in ins]
    n = in64[0].shape[0] if torch.is_tensor(in64[0]) and in64[0].dim() > 0 else None
    info = dict(path="streamed", chunk=chunk, n=n, self_check=None)
    with torch.no_grad():
        try:
            if n is None or n <= chunk:
                raise RuntimeError("no_batch")
            probe = torch.as_tensor(m(*kb_draw._slice_rows(ins, 0, min(2, n), n))).shape
            st = {f"{g:g}": dict(rho=0.0, n_over=0, n_elems=0) for g in gates}
            for i in range(0, n, chunk):
                j = min(i + chunk, n)
                blk = torch.as_tensor(m64(*kb_draw._slice_rows(in64, i, j, n))).double()
                if blk.shape[0] != j - i:
                    raise RuntimeError(f"block dim0 {blk.shape[0]} != {j - i}")
                if list(blk.shape[1:]) != list(probe[1:]):
                    raise RuntimeError(f"block tail {list(blk.shape[1:])} != probe {list(probe[1:])}")
                sub = ref[i:j].double()
                if list(sub.shape) != list(blk.shape):
                    raise RuntimeError(f"ref slice {list(sub.shape)} != block {list(blk.shape)}")
                for g in gates:
                    r = (sub - blk).abs() / (g + g * blk.abs())
                    st[f"{g:g}"]["rho"] = max(st[f"{g:g}"]["rho"], float(r.max()))
                    st[f"{g:g}"]["n_over"] += int((r > 1).sum())
                    st[f"{g:g}"]["n_elems"] += int(r.numel())
                del blk, sub
            i0 = max(0, min(n - 2, (n // 2) // chunk * chunk))
            direct = torch.as_tensor(m64(*kb_draw._slice_rows(in64, i0, i0 + 2, n))).double()
            num = (direct - ref[i0:i0 + 2].double()).abs().max()
            den = direct.abs().max().clamp_min(1e-30)
            info["self_check"] = float(num / den)
            for g in gates:
                st[f"{g:g}"]["frac"] = st[f"{g:g}"]["n_over"] / max(st[f"{g:g}"]["n_elems"], 1)
                st[f"{g:g}"]["rho_ew"] = st[f"{g:g}"].pop("rho")
        except Exception as e:
            info["path"] = "whole_fallback"
            info["stream_error"] = f"{type(e).__name__}: {e}"
            anchor = kb_draw.fp64_anchor(m, ins, chunk=chunk)
            st = {}
            for g in gates:
                r = (ref.double() - anchor.double()).abs() / (g + g * anchor.double().abs())
                st[f"{g:g}"] = dict(rho_ew=float(r.max()), frac=float((r > 1).double().mean()),
                                    n_over=int((r > 1).sum()), n_elems=int(r.numel()))
            del anchor
    del m64
    torch.cuda.empty_cache()
    return st, info


def run_row(level, pid, rng, flush):
    rec = dict(level=level, pid=pid, gates=[f"{g:g}" for g in GATES], reps=REPS, arms=list(ARMS))
    t0 = time.time()
    try:
        set_flags(True, True)
        m, ins, fname = kb_draw.build(level, pid, seed=0, protocol="s110")
        rec["task_file"] = fname
        rec["n_elems_hint"] = int(sum(t.numel() for t in ins if torch.is_tensor(t)))
        rec["clock_before"] = smi()
        with torch.no_grad():
            # K0: cudnn flag inert on gemm
            set_flags(False, False)
            a00 = torch.as_tensor(m(*ins)).float()
            set_flags(False, True)
            a01 = torch.as_tensor(m(*ins)).float()
            rec["K0_cudnn_inert"] = dict(bit_identical=bool((a00 - a01).abs().max() == 0.0),
                                         maxabs=float((a00 - a01).abs().max()))
            del a01
            # ref_B twice: K1
            set_flags(True, True)
            b1 = torch.as_tensor(m(*ins)).float()
            b2 = torch.as_tensor(m(*ins)).float()
            rec["K1_refB_bit_identical"] = bool((b1 - b2).abs().max() == 0.0)
            del b1
            # score ref_B (K3 tie-out vs card handled in analysis)
            rec["score_ref_B"], rec["anchor_ref_B"] = stream_stats(m, ins, b2, GATES)
            del b2
            torch.cuda.empty_cache()

            # build callables; compile arms first (compile cost not timed)
            call = {}
            for name, (kind, mm, cc) in ARMS.items():
                set_flags(mm, cc)
                if kind == "ref":
                    call[name] = (lambda m=m, ins=ins: m(*ins))
                else:
                    t_c = time.time()
                    try:
                        cm = torch.compile(m, dynamic=False)
                        with torch.no_grad():
                            cm(*ins)
                        call[name] = (lambda cm=cm: cm(*ins))
                        rec.setdefault("compile_wall_s", {})[name] = round(time.time() - t_c, 1)
                    except Exception as e:
                        rec.setdefault("compile_error", {})[name] = f"{type(e).__name__}: {e}"
            set_flags(True, True)

            # warmups (untimed)
            for name in list(call):
                (kind, mm, cc) = ARMS[name]
                set_flags(mm, cc)
                with torch.no_grad():
                    for _ in range(3):
                        call[name]()

            # interleaved timing blocks
            times = {name: [] for name in call}
            for blk in range(REPS):
                perm = rng.permutation(len(call))
                names = list(call)
                order = [names[i] for i in perm]
                for name in order:
                    (kind, mm, cc) = ARMS[name]
                    set_flags(mm, cc)
                    flush.zero_()
                    torch.cuda.synchronize()
                    st_ev = torch.cuda.Event(enable_timing=True); en_ev = torch.cuda.Event(enable_timing=True)
                    st_ev.record()
                    with torch.no_grad():
                        out = call[name]()
                    en_ev.record()
                    torch.cuda.synchronize()
                    times[name].append(st_ev.elapsed_time(en_ev) / 1000.0)
                    del out
            rec["timing"] = {}
            for name, ts in times.items():
                ts = np.array(ts)
                med = float(np.median(ts))
                q1, q3 = float(np.percentile(ts, 25)), float(np.percentile(ts, 75))
                rec["timing"][name] = dict(n=int(ts.size), med_s=med, min_s=float(ts.min()),
                                           iqr_s=q3 - q1, cv=float(ts.std(ddof=1) / med) if med > 0 else None,
                                           first4_med=float(np.median(ts[:4])), last5_med=float(np.median(ts[4:])),
                                           samples=[round(float(x), 5) for x in ts])
            rec["clock_after"] = smi()

            # score remaining arms one at a time (memory)
            for name in ["ref_A", "compile_B", "compile_off"]:
                if name not in call:
                    continue
                (kind, mm, cc) = ARMS[name]
                set_flags(mm, cc)
                with torch.no_grad():
                    out = torch.as_tensor(call[name]()).float()
                rec[f"score_{name}"], rec[f"anchor_{name}"] = stream_stats(m, ins, out, GATES)
                del out
                torch.cuda.empty_cache()
        rec["ok"] = True
    except Exception as e:
        rec["ok"] = False
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc()[-2000:]
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


def main():
    os.makedirs(OUT, exist_ok=True)
    rec_lock = lock_clocks()
    torch.cuda.init()
    props = torch.cuda.get_device_properties(0)
    header = dict(date=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), prereg="lab/s130_prereg.md",
                  torch=torch.__version__, device=props.name, l2_mb=props.L2_cache_size / 1e6,
                  flush_mb=FLUSH_MB, clock_lock=rec_lock, smi_start=smi())
    print(json.dumps(header), flush=True)
    path = os.path.join(OUT, "s130_m3_timing.jsonl")
    with open(path, "w") as f:
        f.write(json.dumps(dict(kind="header", **header)) + "\n"); f.flush()
        rng = np.random.default_rng(130)
        flush = torch.zeros(FLUSH_MB * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")
        for level, pid in ROWS:
            rec = run_row(level, pid, rng, flush)
            f.write(json.dumps(rec) + "\n"); f.flush()
            print(f"L{level}/{pid} ok={rec.get('ok')} {rec.get('wall_s')}s err={rec.get('error','')}", flush=True)
    print("done", path)


if __name__ == "__main__":
    main()
