#!/usr/bin/env python
"""S141 class key audit, leg B — restricted-profile the 46 dominance-blind cards so the class field
can be completed on all 191 rows without a per-draw hash. GPU leg on spark (GB10 sm_120).

PREREG, frozen here BEFORE the run (P1/P3/P5):
Population: results/s141_blind_rows.json — exactly the cards whose reference.label_B is OTHER and which carry no
s114 measured_engine. No other rows are touched.
Method: the s114 engine-restricted extractor (layout and pointwise families excluded by name, compute kernel =
largest remaining device-time event, class from name patterns). Config (cudnn tf32, matmul tf32) = the shipped
default B. One fp64 whole-model anchor per row; rho/frac recomputed against it at the strict gate 1e-4.
Instrument controls: K1 bit-identity repeat on three fixed rows (L1/12, L1/33, L2/49); K2 fp64 anchor repeat on
L1/12 must be <= 1e-9 relative. Frozen kill on the instrument: if K1 or K2 fails, the leg is INSTRUMENT_FAILED and
no class claim is drawn from it.
Frozen definitions carried from leg A: HIDDEN ENGINE = compute class not in {OTHER, NO_COMPUTE} with share >= 1%.
Frozen branch for the leg: HIDDEN_ENGINE_COMMON if the hidden-engine rate on completed rows exceeds 50%;
HIDDEN_ENGINE_RARE otherwise. This is a coverage statement about the dominance label, not a verdict claim.
Wall: alarm 180 s per cell, wall cap 600 s; rows past the cap are recorded status=wall_capped and skipped.
"""
import importlib.util
import json
import os
import re
import signal
import time

import torch

KB = os.path.expanduser("~/kernelbench/KernelBench/KernelBench")
LAB = os.path.expanduser("~/kb-lab")
RES = os.path.join(LAB, "results")
OUT = os.path.join(RES, "s141_blind_profile.jsonl")
SUM = os.path.join(RES, "s141_blind_profile_summary.json")
ROWS_JSON = os.path.join(RES, "s141_blind_rows.json")
ALARM = 180
WALL_CAP = 600
CHUNK = 1 << 22
STRICT = 1e-4
K1_TARGETS = {("L1/12", "L1/33", "L2/49")}

LAYOUT = re.compile(r"nhwcToNchwKernel|nchwToNhwcKernel|Memcpy|Memset|at::native::copy|contiguous|catArrayBatchedCopy|"
                    r"at::native::cat|slice|permute|transpose|reshape|at::native::clone|::fill|zero_|at::native::pad", re.I)
POINTWISE = re.compile(r"at::native::elementwise_kernel|at::native::vectorized_elementwise_kernel|"
                       r"at::native::gpu_kernel_impl|at::native::unary_kernel|at::native::binary_kernel|"
                       r"at::native::direct_copy_kernel", re.I)
CLASS_PATTERNS = [("WINOGRAD", re.compile(r"winograd", re.I)),
                  ("TF32_TENSOROP", re.compile(r"tf32|tensorop|1688|16816|h1688", re.I)),
                  ("FP64", re.compile(r"dgrad|dgemm|dconv|fp64|double|_d_", re.I)),
                  ("FP32_SIMT", re.compile(r"fprop|implicit_gemm|sgemm|fp32|scudnn|simt", re.I)),
                  ("CUTLASS", re.compile(r"cutlass", re.I))]


class Timeout(Exception):
    pass


def _alarm(s, f):
    raise Timeout("cell exceeded %ds" % ALARM)


signal.signal(signal.SIGALRM, _alarm)


def classify(name):
    if not name:
        return "NO_COMPUTE"
    for lab, pat in CLASS_PATTERNS:
        if pat.search(name):
            return lab
    return "OTHER"


def load_task(path):
    name = "kb_" + os.path.basename(path).replace(".py", "").replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def profile_events(fn):
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    ev = [(e.key, float(e.self_device_time_total)) for e in prof.key_averages()
          if e.self_device_time_total > 0]
    ev.sort(key=lambda t: -t[1])
    return ev


def stats_vs(ref, anchor, gate):
    n_fail, mx = 0, 0.0
    rf, an = ref.detach().reshape(-1), anchor.detach().reshape(-1)
    n, i = rf.numel(), 0
    while i < n:
        j = min(n, i + CHUNK)
        d = (rf[i:j].double() - an[i:j]).abs()
        bb = gate + gate * an[i:j].abs()
        r = d / bb
        n_fail += int((r > 1).sum().item())
        mx = max(mx, float(torch.max(r, 0)[0].item()))
        i = j
    return dict(rho_ew=mx, frac=n_fail / n, total=n)


def run(model, ins, dtype, cfg):
    torch.backends.cudnn.allow_tf32 = cfg[0]
    torch.backends.cuda.matmul.allow_tf32 = cfg[1]
    m = model.to(dtype=dtype)
    xs = [x.to(dtype=dtype) if torch.is_tensor(x) else x for x in ins]
    with torch.no_grad():
        return m(*xs)


def find_task(level, pid):
    base = os.path.join(KB, "level%d" % level)
    for f in sorted(os.listdir(base)):
        if f.startswith("%d_" % pid) and f.endswith(".py"):
            return os.path.join(base, f)
    raise FileNotFoundError("level%d/%d" % (level, pid))


def extract_compute(ev):
    total = sum(t for _, t in ev) or 1.0
    cand = [(n, t) for n, t in ev if not LAYOUT.search(n) and not POINTWISE.search(n)]
    if not cand:
        return None, 0.0, 0
    cand.sort(key=lambda x: -x[1])
    return cand[0][0], cand[0][1] / total, len(cand)


def main():
    torch.cuda.init()
    rows_in = json.load(open(ROWS_JSON))
    open(OUT, "w").close()
    t0 = time.time()
    rows = []
    with open(OUT, "a") as f:
        for spec in rows_in:
            level, pid = spec["level"], spec["problem_id"]
            tid = "L%d/%d" % (level, pid)
            path = find_task(level, pid)
            rec = dict(level=level, problem_id=pid, name=os.path.basename(path), task=tid, status="ok")
            if time.time() - t0 > WALL_CAP:
                rec["status"] = "wall_capped"
                f.write(json.dumps(rec) + "\n"); f.flush(); rows.append(rec); continue
            tw = time.time()
            try:
                signal.alarm(ALARM)
                mod = load_task(path)
                torch.manual_seed(0)
                init = mod.get_init_inputs() if hasattr(mod, "get_init_inputs") else []
                inputs = mod.get_inputs()
                model = mod.Model(*init).cuda().eval()
                ins = [x.cuda() if torch.is_tensor(x) else x for x in inputs]
                ev = profile_events(lambda: run(model, ins, torch.float32, (True, True)))
                out_b = run(model, ins, torch.float32, (True, True))
                out_x = run(model, ins, torch.float64, (False, False))
                if tid in K1_TARGETS:
                    out_b2 = run(model, ins, torch.float32, (True, True))
                    rec["k1_bit_identical"] = bool(torch.equal(out_b, out_b2))
                    del out_b2
                if tid == "L1/12":
                    out_x2 = run(model, ins, torch.float64, (False, False))
                    den = float(out_x.abs().max().item()) or 1.0
                    rec["k2_anchor_rel"] = float((out_x - out_x2).abs().max().item()) / den
                    del out_x2
                signal.alarm(0)
                cname, share, ncand = extract_compute(ev)
                rec["top1_whole"] = ev[0][0] if ev else None
                rec["label_whole"] = classify(ev[0][0] if ev else None)
                rec["compute_name"] = cname
                rec["compute_share"] = round(share, 5)
                rec["n_candidates"] = ncand
                rec["compute_class"] = classify(cname)
                rec["compute_is_top1"] = bool(cname and ev and cname == ev[0][0])
                rec["n_events"] = len(ev)
                rec["strict"] = stats_vs(out_b, out_x, STRICT)
                rec["wall_s"] = round(time.time() - tw, 2)
                del model, ins, inputs, out_b, out_x
                torch.cuda.empty_cache()
            except Timeout:
                signal.alarm(0); rec["status"] = "timeout"
            except torch.cuda.OutOfMemoryError:
                signal.alarm(0); torch.cuda.empty_cache(); rec["status"] = "oom"
            except Exception as e:
                signal.alarm(0); rec["status"] = "error"; rec["err"] = repr(e)[:200]
                torch.cuda.empty_cache()
            f.write(json.dumps(rec) + "\n"); f.flush()
            rows.append(rec)
            print(tid, rec["status"], rec.get("compute_class"), (rec.get("compute_name") or "")[:60],
                  rec.get("compute_share"), (rec.get("strict") or {}).get("rho_ew"), rec.get("wall_s"), flush=True)

    ok = [r for r in rows if r.get("status") == "ok"]
    k1 = [r.get("k1_bit_identical") for r in rows if "k1_bit_identical" in r]
    k2 = next((r.get("k2_anchor_rel") for r in rows if "k2_anchor_rel" in r), None)
    instr_ok = len(k1) == len(K1_TARGETS) and all(k1) and k2 is not None and k2 <= 1e-9
    hidden = [r for r in ok if r.get("compute_class") not in (None, "OTHER", "NO_COMPUTE")
              and (r.get("compute_share") or 0) >= 0.01]
    hidden_rate = len(hidden) / len(ok) if ok else None
    if not instr_ok:
        branch = "INSTRUMENT_FAILED"
    elif hidden_rate is not None and hidden_rate > 0.50:
        branch = "HIDDEN_ENGINE_COMMON"
    else:
        branch = "HIDDEN_ENGINE_RARE"
    summary = dict(date=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), wall_s=round(time.time() - t0, 1),
                   n_cells=len(rows), n_ok=len(ok), k1=k1, k2_anchor_rel=k2, instrument_ok=instr_ok,
                   branch=branch, n_hidden_engine=len(hidden), hidden_rate=hidden_rate,
                   classes=dict((c, sum(1 for r in ok if r.get("compute_class") == c))
                                for c in ("TF32_TENSOROP", "FP32_SIMT", "WINOGRAD", "FP64", "CUTLASS",
                                          "OTHER", "NO_COMPUTE")),
                   relabel=[dict(task=r["task"], name=r["name"], label_before=r.get("label_whole"),
                                 compute_name=r.get("compute_name"), compute_class=r.get("compute_class"),
                                 compute_share=r.get("compute_share"),
                                 rho_ew=(r.get("strict") or {}).get("rho_ew"),
                                 frac=(r.get("strict") or {}).get("frac"))
                            for r in ok])
    json.dump(summary, open(SUM, "w"), indent=1)
    print(json.dumps({k: summary[k] for k in ("branch", "instrument_ok", "n_ok", "n_hidden_engine",
                                              "hidden_rate", "classes", "wall_s")}, indent=1))


if __name__ == "__main__":
    main()
