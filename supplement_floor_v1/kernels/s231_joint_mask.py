#!/usr/bin/env python3
"""s231 — joint-mask pass on the floor's coincidence claim (set identity, not fraction equality).

Prereg: lab/s231_prereg.md (committed BEFORE this script ran).
Population: the 25 distinct tasks of lab/results/s219b_evaluator_exact.jsonl (the floor paper's stratum).
Arms/flags/seeds/predicates identical to s219b so this is a re-instrumentation, not a re-definition.

Output (per task, one file — s228 D8 convention so a truncated pipe cannot lose rows):
  ~/kb-lab/results/s231_rows/<pid>.json
Then aggregate locally into lab/results/s231_joint_mask.{jsonl,summary.json}.
"""
import importlib.util, json, os, signal, sys, time, traceback

import torch

KB = os.path.expanduser("~/kernelbench/KernelBench")
SRC = os.path.expanduser("~/kb-lab/results/s219b_evaluator_exact.jsonl")
OUTDIR = os.path.expanduser("~/kb-lab/results/s231_rows")
os.makedirs(OUTDIR, exist_ok=True)

TOL = 1e-4
MEM_CAP_BYTES = 24 * 1024**3
CFG_ALARM_S = 180
CHUNK = 1 << 20


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout("config exceeded %ds" % CFG_ALARM_S)


signal.signal(signal.SIGALRM, _alarm)


def load_task(path):
    name = "kb_" + os.path.basename(path).replace(".py", "").replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def set_cfg(tf32_cudnn, tf32_matmul):
    torch.backends.cudnn.allow_tf32 = tf32_cudnn
    torch.backends.cuda.matmul.allow_tf32 = tf32_matmul


def nbytes(t):
    if not isinstance(t, torch.Tensor):
        return 0
    return t.numel() * t.element_size()


def cast_inputs(x, dtype, device):
    if isinstance(x, torch.Tensor):
        if x.is_floating_point():
            return x.to(device=device, dtype=dtype)
        return x.to(device=device)
    if isinstance(x, (list, tuple)):
        return type(x)(cast_inputs(v, dtype, device) for v in x)
    if isinstance(x, dict):
        return {k: cast_inputs(v, dtype, device) for k, v in x.items()}
    return x


def first_tensor(o):
    if isinstance(o, torch.Tensor):
        return o
    if isinstance(o, (list, tuple)):
        for v in o:
            t = first_tensor(v)
            if t is not None:
                return t
    return None


def run_ref(model, inputs, dtype, device):
    model = model.to(device=device, dtype=dtype)
    model.eval()
    with torch.no_grad():
        out = model(*[cast_inputs(x, dtype, device) for x in inputs])
    return first_tensor(out)


def flat2d(t):
    """Flatten to 2-D chunkable view without copying the whole tensor."""
    if t.ndim == 0:
        return t.reshape(1, 1)
    return t.reshape(-1, t.shape[-1])


def mask_counts(a, b, c, tol):
    """Elementwise over flattened a,b,c (fp32 tensors cast to fp64):
       S_B = |b-c| > thr(c) ; S_R = |a-c| > thr(c) ; S_BA = |b-a| > thr(a)
    Returns counts of each set, their intersections and differences. No full-size masks kept.
    """
    fa, fb, fc = flat2d(a).double(), flat2d(b).double(), flat2d(c).double()
    if not (fa.shape == fb.shape == fc.shape):
        raise RuntimeError("shape mismatch %s %s %s" % (fa.shape, fb.shape, fc.shape))
    nB = nR = nBA = nBR = nBonly = nRonly = nBA_outside = nBA_and_R = 0
    total = 0
    rows = fa.shape[0]
    for i in range(0, rows, CHUNK):
        A = fa[i:i + CHUNK]
        B = fb[i:i + CHUNK]
        X = fc[i:i + CHUNK]
        thrX = tol + tol * X.abs()
        thrA = tol + tol * A.abs()
        mB = (B - X).abs() > thrX
        mR = (A - X).abs() > thrX
        mBA = (B - A).abs() > thrA
        nB += int(mB.sum())
        nR += int(mR.sum())
        nBA += int(mBA.sum())
        nBR += int((mB & mR).sum())
        nBonly += int((mB & ~mR).sum())
        nRonly += int((mR & ~mB).sum())
        nBA_and_R += int((mBA & mR).sum())
        nBA_outside += int((mBA & ~mR & ~mB).sum())
        total += A.numel()
    return {
        "total": total,
        "nB": nB, "nR": nR, "nBA": nBA,
        "nB_and_R": nBR, "nB_only": nBonly, "nR_only": nRonly,
        "nBA_and_R": nBA_and_R, "nBA_outside_both": nBA_outside,
        "jaccard_B_R": (nBR / (nB + nR - nBR)) if (nB + nR - nBR) > 0 else None,
        "jaccard_BA_R": (nBA_and_R / (nBA + nR - nBA_and_R)) if (nBA + nR - nBA_and_R) > 0 else None,
        "frac_B_only_of_B": (nBonly / nB) if nB else None,
        "frac_BA_and_R_of_BA": (nBA_and_R / nBA) if nBA else None,
    }


def main():
    torch.cuda.init()
    dev = "cuda"
    src = [json.loads(l) for l in open(SRC)]
    src = [r for r in src if r.get("status") == "ok"]
    # distinct-task denominator: dedupe on (level,pid) keeping the first, as the paper does
    seen = set()
    tasks = []
    for r in src:
        k = (r["level"], r["pid"])
        if k in seen:
            continue
        seen.add(k)
        tasks.append(r)
    print("tasks", len(tasks), flush=True)

    for rec in tasks:
        pid, level, fname = rec["pid"], rec["level"], rec["name"]
        outp = os.path.join(OUTDIR, "%s_L%d.json" % (pid, level))
        if os.path.exists(outp):
            try:
                if json.load(open(outp)).get("status") == "ok":
                    print("skip", outp, flush=True)
                    continue
            except Exception:
                pass
        path = os.path.join(KB, "KernelBench", "level%d" % level, fname)
        out = {"pid": pid, "level": level, "name": fname, "op_class": rec.get("op_class"),
               "s219b_evaluator_fail_frac": rec.get("evaluator", {}).get("fail_frac"),
               "s219b_A_vs_anchor_frac": rec.get("A_vs_anchor", {}).get("frac")}
        try:
            torch.manual_seed(0)
            torch.cuda.empty_cache()
            mod = load_task(path)
            init_args = mod.get_init_inputs() if hasattr(mod, "get_init_inputs") else []
            inputs = mod.get_inputs()
            in_bytes = sum(nbytes(v) for v in inputs if isinstance(v, torch.Tensor))
            torch.manual_seed(0)
            model = mod.Model(*init_args)
            out_bytes = rec.get("fp64_est_bytes", 0) // 8 * 4  # rough, used only for the cap check
            est = 8 * (in_bytes // 4 + out_bytes // 4)
            signal.alarm(CFG_ALARM_S)
            set_cfg(True, False)
            A = run_ref(model, inputs, torch.float32, dev)
            set_cfg(False, False)
            B = run_ref(model, inputs, torch.float32, dev)
            signal.alarm(0)
            if A is None or B is None or A.shape != B.shape:
                raise RuntimeError("A/B missing or shape mismatch")
            if est > MEM_CAP_BYTES:
                out["anchor"] = "inadmissible:working_set"
                out["status"] = "no_anchor"
                print(json.dumps({"pid": pid, "status": "no_anchor"}), flush=True)
                json.dump(out, open(outp, "w"))
                del A, B
                torch.cuda.empty_cache()
                continue
            signal.alarm(CFG_ALARM_S)
            set_cfg(False, False)
            X = run_ref(model, inputs, torch.float64, dev)
            signal.alarm(0)
            if X is None or X.shape != A.shape:
                raise RuntimeError("anchor missing or shape mismatch")
            out["anchor"] = "admissible"
            out["masks"] = mask_counts(A, B, X, TOL)
            del X, A, B
            model.float()
            torch.cuda.empty_cache()
            out["status"] = "ok"
        except Timeout as e:
            out["status"] = "timeout"; out["error"] = str(e)
        except Exception as e:
            out["status"] = "error"; out["error"] = "%s: %s" % (type(e).__name__, str(e)[:300])
            print(traceback.format_exc(), flush=True)
        finally:
            signal.alarm(0)
        json.dump(out, open(outp, "w"))
        m = out.get("masks", {})
        print(json.dumps({"pid": pid, "status": out["status"], "J_BR": m.get("jaccard_B_R"),
                          "J_BA_R": m.get("jaccard_BA_R"), "nB": m.get("nB"), "nR": m.get("nR"),
                          "nBA": m.get("nBA")}), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
