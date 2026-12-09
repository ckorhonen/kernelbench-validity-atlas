#!/usr/bin/env python3
"""s219b — evaluator-exact re-test of the s219 floor direction (real allclose, real tensors).

Prereg: lab/s219b_prereg.md (frozen before this script was written).
Input: lab/results/s219_floor_direction.json (the 27 rows) and lab/results/s71_full_audit.jsonl.
Output: lab/results/s219b_evaluator_exact.jsonl + summary json. GPU leg on spark.

Runs, per task, exactly what the benchmark runs: default reference A, tf32-off candidate B, fp64 anchor X,
then torch.allclose(B, A, atol=1e-4, rtol=1e-4) — the evaluator's predicate, not a maxabs proxy.
"""
import importlib.util, json, os, re, signal, sys, time, traceback, hashlib
import torch

KB = os.path.expanduser("~/kernelbench/KernelBench")
OUT = os.path.expanduser("~/kb-lab/results/s219b_evaluator_exact.jsonl")
SUM = os.path.expanduser("~/kb-lab/results/s219b_evaluator_exact_summary.json")
PREREG = os.path.expanduser("~/kb-lab/s219b_prereg.md")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

MEM_CAP_BYTES = 24 * 1024**3
CFG_ALARM_S = 120
TOL = 1e-4
MAJORITY = 14


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout("config exceeded %ds" % CFG_ALARM_S)


signal.signal(signal.SIGALRM, _alarm)


def load_task(path):
    name = "kb_" + os.path.basename(path).replace(".py", "").replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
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


def ew_stats(a, b, atol, rtol, chunk_rows=1 << 20):
    """a fp32 tensor vs b fp64 tensor; count elements where |a-b| > atol+rtol*|b|."""
    a64 = a.double()
    if a64.ndim == 0:
        d = (a64 - b).abs()
        thr = atol + rtol * b.abs()
        return {"count": int((d > thr).sum()), "total": 1, "frac": float((d > thr).float()),
                "maxabs": float(d), "rho_global": float(d / (atol + rtol * float(b.abs())))}
    fa = a64.reshape(-1, a64.shape[-1])
    fb = b.reshape(-1, b.shape[-1])
    cnt = 0
    mx = 0.0
    refmx = 0.0
    for i in range(0, fa.shape[0], chunk_rows):
        d = (fa[i:i + chunk_rows] - fb[i:i + chunk_rows]).abs()
        thr = atol + rtol * fb[i:i + chunk_rows].abs()
        cnt += int((d > thr).sum())
        m = float(d.max())
        if m > mx:
            mx = m
        r = float(fb[i:i + chunk_rows].abs().max())
        if r > refmx:
            refmx = r
    total = fa.shape[0] * fa.shape[1]
    return {"count": cnt, "total": int(total), "frac": cnt / total, "maxabs": mx,
            "rho_global": mx / (atol + rtol * refmx)}


def evaluator_predicate(cand, ref):
    """Exactly the benchmark's call: torch.allclose(cand, ref, atol=t, rtol=t) at fp32."""
    c = cand.float(); r = ref.float()
    if c.shape != r.shape:
        return {"passes": False, "reason": "shape_mismatch"}
    ok = bool(torch.allclose(c, r, atol=TOL, rtol=TOL))
    # per-element failing count with the same predicate, chunked
    cnt = 0
    total = 0
    fc = c.reshape(-1, c.shape[-1]) if c.ndim else c.reshape(1, 1)
    fr = r.reshape(-1, r.shape[-1]) if r.ndim else r.reshape(1, 1)
    for i in range(0, fc.shape[0], 1 << 20):
        a = fc[i:i + (1 << 20)].double()
        b = fr[i:i + (1 << 20)].double()
        d = (a - b).abs()
        thr = TOL + TOL * b.abs()
        cnt += int((d > thr).sum())
        total += a.numel()
    return {"passes": ok, "fail_elements": cnt, "total_elements": total,
            "fail_frac": cnt / max(1, total)}


def main():
    torch.cuda.init()
    dev = "cuda"
    prereg_sha = hashlib.sha256(open(PREREG, "rb").read()).hexdigest()
    s219 = json.load(open(os.path.expanduser("~/kb-lab/results/s219_floor_direction.json")))
    s71 = {r["problem_id"]: r for r in (json.loads(l) for l in
                                        open(os.path.expanduser("~/kb-lab/results/s71_full_audit.jsonl")))}
    T = TOL
    deep = [x for x in s219["rows"] if x.get("exceed_strict") and x["A_over_t"] and x["A_over_t"] > 5.0]
    target = [x for x in deep if x.get("B_passes_vs_A") is False]
    print("targets", len(target), "deep", len(deep), flush=True)

    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            try:
                r = json.loads(l)
            except Exception:
                continue
            if r.get("status") == "ok":
                done.add(r["pid"])
    rows = []
    excluded = []
    t_start = time.time()
    for x in target:
        pid = x["pid"]
        if pid in done:
            print("skip done", pid, flush=True)
            continue
        base = s71[pid]
        level = base["level"]; f = base["name"]
        path = os.path.join(KB, "KernelBench", "level%d" % level, f)
        rec = {"pid": pid, "level": level, "name": f, "op_class": base.get("op_class"),
               "s219_A_over_t": x["A_over_t"], "s219_B_over_t": x["B_over_t"], "s219_AB_over_t": x["AB_over_t"],
               "s71_AB_maxabs": base.get("A_vs_B", {}).get("ew_1e-4", {}).get("maxabs"),
               "s71_bit_identical": base.get("A_vs_B_bit_identical")}
        try:
            torch.manual_seed(0)
            torch.cuda.empty_cache()
            mod = load_task(path)
            init_args = mod.get_init_inputs() if hasattr(mod, "get_init_inputs") else []
            inputs = mod.get_inputs()
            in_bytes = sum(nbytes(v) for v in inputs if isinstance(v, torch.Tensor))
            torch.manual_seed(0)
            model = mod.Model(*init_args)
            out_bytes = base.get("output_bytes", 0)
            est = 8 * (in_bytes // 4 + out_bytes // 4)
            rec["fp64_est_bytes"] = int(est)
            signal.alarm(CFG_ALARM_S)
            set_cfg(True, False)
            A = run_ref(model, inputs, torch.float32, dev)
            set_cfg(False, False)
            B = run_ref(model, inputs, torch.float32, dev)
            signal.alarm(0)
            if A is None or B is None or A.shape != B.shape:
                raise RuntimeError("A/B missing or shape mismatch")
            rec["A_vs_B"] = ew_stats(A, B.double(), TOL, TOL)
            if est > MEM_CAP_BYTES:
                rec["anchor"] = "inadmissible:working_set"
                excluded.append({"pid": pid, "reason": "fp64 working set > 24 GiB"})
                rec["evaluator"] = evaluator_predicate(B, A)
            else:
                signal.alarm(CFG_ALARM_S)
                set_cfg(False, False)
                X = run_ref(model, inputs, torch.float64, dev)
                signal.alarm(0)
                if X is None or X.shape != A.shape:
                    raise RuntimeError("anchor missing or shape mismatch")
                rec["anchor"] = "admissible"
                rec["ref_max_abs"] = float(X.abs().max())
                rec["A_vs_anchor"] = ew_stats(A, X, TOL, TOL)
                rec["B_vs_anchor"] = ew_stats(B, X, TOL, TOL)
                rec["A_vs_anchor_gate"] = ew_stats(A, X, 1e-2, 1e-2)
                rec["B_vs_anchor_gate"] = ew_stats(B, X, 1e-2, 1e-2)
                rec["evaluator"] = evaluator_predicate(B, A)
                rec["evaluator_vs_anchor"] = evaluator_predicate(B, X)
                del X
            del A, B
            model.float()
            torch.cuda.empty_cache()
            rec["status"] = "ok"
        except Timeout as e:
            rec["status"] = "timeout"; rec["error"] = str(e)
            excluded.append({"pid": pid, "reason": "timeout"})
        except Exception as e:
            rec["status"] = "error"; rec["error"] = "%s: %s" % (type(e).__name__, str(e)[:300])
            excluded.append({"pid": pid, "reason": rec["error"]})
            print(traceback.format_exc(), flush=True)
        finally:
            signal.alarm(0)
        rows.append(rec)
        with open(OUT, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps({k: rec.get(k) for k in ("pid", "name", "status", "A_over_t", "evaluator")}), flush=True)

    # K1: A_vs_B maxabs must reproduce s71 on every ok row (rel 1e-6) unless s71 says bit-identical (then exact 0)
    k1 = []
    for r in rows:
        if r["status"] != "ok":
            continue
        got = r["A_vs_B"]["maxabs"]
        want = r.get("s71_AB_maxabs")
        if want is None:
            k1.append({"pid": r["pid"], "note": "no s71 value"})
            continue
        if want == 0.0:
            ok = got == 0.0
        else:
            ok = abs(got - want) / want <= 1e-6
        k1.append({"pid": r["pid"], "got": got, "want": want, "ok": ok})
    k1_ok = all(e.get("ok", True) for e in k1)

    prior = []
    if os.path.exists(OUT):
        for l in open(OUT):
            try:
                prior.append(json.loads(l))
            except Exception:
                pass
    rows = prior
    ok_rows = [r for r in rows if r["status"] == "ok" and "evaluator" in r]
    rejected = [r for r in ok_rows if r["evaluator"]["passes"] is False]
    n_ok = len(ok_rows)
    summary = {
        "prereg": "lab/s219b_prereg.md", "prereg_sha": prereg_sha,
        "gate": TOL, "target_n": len(target), "ok_n": n_ok, "excluded": excluded,
        "K1_ok": k1_ok, "K1_rows": k1,
        "evaluator_exact_rejects_n": len(rejected),
        "evaluator_exact_rejects_frac": (len(rejected) / n_ok) if n_ok else None,
        "majority_bar": MAJORITY,
        "rows": [{k: r.get(k) for k in ("pid", "name", "op_class", "s219_A_over_t", "s219_B_over_t",
                                        "A_vs_anchor", "B_vs_anchor", "A_vs_anchor_gate", "B_vs_anchor_gate",
                                        "evaluator", "evaluator_vs_anchor")} for r in ok_rows],
    }
    if not k1_ok:
        verdict = "INSTRUMENT_FAILED"
    elif len(rejected) >= MAJORITY:
        verdict = "EVALUATOR_EXACT_REJECTS"
    else:
        verdict = "EVALUATOR_EXACT_WEAKER"
    summary["verdict"] = verdict
    with open(SUM, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))
    print("VERDICT", verdict)


if __name__ == "__main__":
    main()
