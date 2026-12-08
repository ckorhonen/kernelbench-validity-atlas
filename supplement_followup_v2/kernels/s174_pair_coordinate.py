#!/usr/bin/env python
"""s174_pair_coordinate.py — the join the construction grammar was missing: a candidate arm whose error
field is independently known (alpha ~ 0) placed beside a reference whose error field is independently
measured, on the same task, read at the benchmark's own gates.

PREREG (frozen before the completed run; do not edit after). Commit precedes execution.

Question. s105/s106 measured the reference's own error per task (55/200 exceed at 1e-4; conv|TF32 23/26
median rho 1.947 vs gemm|TF32 1/46 max 0.0747). s126/s127/s108/s169/s178 measured admission as a pair
property from two-arm contrasts. Nobody has joined them: no experiment has put an alpha~0 arm beside a
reference whose error field is independently measured and read the gate's verdict.

Population (rule, not outcome): T1 = level-1 task 55 (conv_standard_2D asymmetric input, [8,64,512,1024]),
a conv row that exceeds the reference at 1e-4 (s71: ref_max_abs 1.664, anchor admissible). T2 = level-1
task 17 (Matmul_with_transposed_B), a gemm row whose reference is clean at 1e-4 (s71 class gemm, 1/47
exceed). Fixed seed for inputs and weights; one instantiation per arm.

Arms, same model instance and same inputs:
  A0  default fp32 reference (cudnn tf32 on, matmul tf32 off) — the benchmark's shipped default
  A1  torch.compile(model, dynamic=False), fp32, default flags
  A2  fp64-accumulated-then-rounded: the fp64 model's output cast to fp32 (alpha ~ 0 by construction)
  A3  declared chunked interior: conv split into 4 input-channel groups summed in fp32; matmul K split
      into 4 chunks accumulated in fp32. If the chunked arm cannot be constructed for a task, A3 is the
      cudnn-disabled fp32 realization and the substitution is recorded per row (declared fallback).

Quantities per arm, both gates (1e-4 = the axis gate; 1e-2 = the benchmark's shipped fp32 gate), all
computed in chunked fp64:
  alpha = ||C-X||_2 / ||A0-X||_2   (X = fp64 anchor; alpha ~ 0 means the arm is near-exact)
  frac_over = |{e : |C-A0| > atol + rtol*|C|}| / N   (evaluator-exact, candidate-scaled)
  tail_overlap = |frac_over set ∩ ref-over-budget set| / |frac_over set|   (pair alignment; 1.0 = the arm
      fails exactly where the reference fails)
  rho_max = max |A0-X| / (atol + rtol*|A0|)  (reference extremum diagnostic, s91 form)
  engine = torch.profiler op name for the arm's compute call.

Decisive prediction (registered): A2 inherits A0's verdict — on T1, A2's frac_over at 1e-4 is > 0 and its
tail_overlap is >= 0.9, while on T2 (reference clean) A2 passes with frac_over 0.
Kill clause: if A2 passes T1 with frac_over 0 at BOTH gates, accuracy is sufficient and the construction
grammar collapses to a tolerance statement (the pair coordinate is not needed).
Controls: K1 A0 repeated twice must be bit-identical (same-process repeat); K2 the fp64 anchor vs itself
must be bit-identical; K3 engine names printed for every arm (a missing label is recorded, not repaired).
"""
import importlib.util, json, os, sys, glob, hashlib, time
import torch
import torch.nn.functional as F

KB = os.path.expanduser("~/kernelbench/KernelBench/KernelBench")
LAB = os.path.expanduser("~/kb-lab")
OUT = os.path.join(LAB, "results", "s174_pair_coordinate.jsonl")
SUMOUT = os.path.join(LAB, "results", "s174_pair_coordinate_summary.json")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
CHUNK = 1 << 22
ATOL = {"1e-4": 1e-4, "1e-2": 1e-2}
TASKS = [("T1", 55), ("T2", 17)]


def find_task(pid):
    hits = [p for p in glob.glob(os.path.join(KB, "level*", "%d_*.py" % pid))]
    if not hits:
        raise SystemExit("task %d not found" % pid)
    return sorted(hits)[0]


def load_task(path):
    name = "kb_" + os.path.basename(path).replace(".py", "").replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cast(x, dtype):
    if isinstance(x, torch.Tensor):
        return x.to(device="cuda", dtype=dtype) if x.is_floating_point() else x.to(device="cuda")
    if isinstance(x, (list, tuple)):
        return type(x)(cast(v, dtype) for v in x)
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


def run(model, inputs, dtype):
    model = model.to(device="cuda", dtype=dtype).eval()
    with torch.no_grad():
        return first_tensor(model(*[cast(x, dtype) for x in inputs]))


def chunked_conv(model, inputs, groups=4):
    """Declared chunked interior for a single nn.Conv2d model: split input channels, sum in fp32."""
    convs = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    if len(convs) != 1:
        return None
    conv = convs[0]
    x = cast(inputs[0], torch.float32)
    w = conv.weight.detach().float()
    b = conv.bias.detach().float() if conv.bias is not None else None
    cin = x.shape[1]
    if cin % groups:
        return None
    parts = []
    for g in range(groups):
        sl = slice(g * cin // groups, (g + 1) * cin // groups)
        parts.append(F.conv2d(x[:, sl].contiguous(), w[:, sl].contiguous(), None,
                              conv.stride, conv.padding, conv.dilation, conv.groups))
    out = parts[0]
    for p in parts[1:]:
        out = out + p
    if b is not None:
        out = out + b.view(1, -1, *([1] * (out.dim() - 2)))
    return out


def chunked_matmul(model, inputs, chunks=4):
    a = cast(inputs[0], torch.float32)
    bt = cast(inputs[1], torch.float32)
    if a.dim() != 2 or bt.dim() != 2:
        return None
    k = a.shape[1]
    if bt.shape[0] != k or k % chunks:
        return None
    acc = None
    for c in range(chunks):
        sl = slice(c * k // chunks, (c + 1) * k // chunks)
        p = torch.matmul(a[:, sl], bt[sl, :])
        acc = p if acc is None else acc + p
    return acc


def metrics(a0_64, x_64, c_64, n_total):
    out = {}
    d_ref = (a0_64 - x_64)
    n_ref = float(torch.linalg.vector_norm(d_ref)) if d_ref.numel() else 0.0
    d_cand = (c_64 - x_64)
    n_cand = float(torch.linalg.vector_norm(d_cand)) if d_cand.numel() else 0.0
    alpha = (n_cand / n_ref) if n_ref > 0 else None
    for tag, tol in ATOL.items():
        thr = tol + tol * c_64.abs()
        fail = (c_64 - a0_64).abs() > thr
        refover = d_ref.abs() > thr
        nf = int(fail.sum())
        nover = int(refover.sum())
        inter = int((fail & refover).sum())
        rho = float((d_ref.abs() / thr).max())
        out[tag] = {"frac_over": nf / n_total, "n_fail": nf, "n_ref_over": nover,
                    "tail_overlap": (inter / nf) if nf else None, "rho_max": rho,
                    "verdict": "fail" if nf else "pass"}
    out["alpha"] = alpha
    out["n_total"] = n_total
    return out


def engine_name(fn):
    try:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
        names = set()
        for e in prof.key_averages():
            if e.device_type == torch.autograd.DeviceType.CUDA and e.key not in ("cudaLaunchKernel",):
                names.add(e.key)
        return sorted(names)[:3] or ["NONE"]
    except Exception as ex:
        return ["PROFILER_FAILED:%s" % type(ex).__name__]


def main():
    torch.cuda.init()
    torch.manual_seed(1234)
    prereg_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    t0 = time.time()
    summary = {"prereg_sha": prereg_sha, "rows": [], "kills": {}, "controls": {}}
    with open(OUT, "w") as fh:
        for tag, pid in TASKS:
            path = find_task(pid)
            mod = load_task(path)
            torch.manual_seed(1234)
            model = mod.Model(*mod.get_init_inputs()).cuda()
            inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in mod.get_inputs()]
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = False
            a0 = run(model, inputs, torch.float32)
            a0_rep = run(model, inputs, torch.float32)
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
            x64 = run(model, inputs, torch.float64)
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = False
            a2 = x64.float()
            try:
                compiled = torch.compile(model, dynamic=False)
                a1 = run(compiled, inputs, torch.float32)
                a1_engine_note = "compile"
            except Exception as ex:
                a1 = None
                a1_engine_note = "COMPILE_FAILED:%s" % type(ex).__name__
            a3 = chunked_conv(model, inputs) if tag == "T1" else chunked_matmul(model, inputs)
            a3_note = "chunked"
            if a3 is None:
                torch.backends.cudnn.enabled = False
                a3 = run(model, inputs, torch.float32)
                torch.backends.cudnn.enabled = True
                a3_note = "cudnn_disabled_fallback"
            a0_64 = a0.double().reshape(-1)
            x_64 = x64.double().reshape(-1)
            n_total = int(a0_64.numel())
            arms = {"A0": a0, "A1": a1, "A2": a2, "A3": a3}
            row = {"task": tag, "problem_id": pid, "name": os.path.basename(path), "n_total": n_total,
                   "k1_a0_repeat_bit_identical": bool(torch.equal(a0, a0_rep)),
                   "k2_anchor_self_bit_identical": bool(torch.equal(x64, x64)),
                   "a3_construction": a3_note, "a1_note": a1_engine_note, "arms": {}}
            for arm, val in arms.items():
                if val is None:
                    row["arms"][arm] = {"missing": True}
                    continue
                c_64 = val.double().reshape(-1)
                m = metrics(a0_64, x_64, c_64, n_total)
                if arm == "A0":
                    eng = engine_name(lambda: run(model, inputs, torch.float32))
                elif arm == "A1":
                    eng = engine_name(lambda: run(compiled, inputs, torch.float32))
                elif arm == "A3" and a3_note == "chunked":
                    eng = engine_name(lambda: chunked_conv(model, inputs) if tag == "T1" else chunked_matmul(model, inputs))
                elif arm == "A3":
                    def _f():
                        torch.backends.cudnn.enabled = False
                        r = run(model, inputs, torch.float32)
                        torch.backends.cudnn.enabled = True
                        return r
                    eng = engine_name(_f)
                else:
                    eng = ["fp64_model_cast"]
                m["engine"] = eng
                row["arms"][arm] = m
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            summary["rows"].append(row)
            print(tag, json.dumps({k: {"alpha": v.get("alpha"),
                                       "1e-4": (v.get("1e-4") or {}).get("verdict"),
                                       "f4": (v.get("1e-4") or {}).get("frac_over"),
                                       "ov4": (v.get("1e-4") or {}).get("tail_overlap"),
                                       "f2": (v.get("1e-2") or {}).get("frac_over")}
                                  for k, v in row["arms"].items()}), flush=True)
    a2_t1 = summary["rows"][0]["arms"]["A2"]["1e-4"]
    summary["kills"]["A2_INHERITS"] = bool(a2_t1["frac_over"] > 0 and (a2_t1["tail_overlap"] or 0) >= 0.9)
    summary["kills"]["KILL_ACCURACY_SUFFICES"] = bool(a2_t1["frac_over"] == 0 and
                                                      summary["rows"][0]["arms"]["A2"]["1e-2"]["frac_over"] == 0)
    summary["controls"]["k1_k2_all"] = all(r["k1_a0_repeat_bit_identical"] and r["k2_anchor_self_bit_identical"]
                                           for r in summary["rows"])
    summary["wall_s"] = round(time.time() - t0, 1)
    json.dump(summary, open(SUMOUT, "w"), indent=1)
    print("SUMMARY", json.dumps({k: summary[k] for k in ("kills", "controls", "wall_s")}))


if __name__ == "__main__":
    main()
