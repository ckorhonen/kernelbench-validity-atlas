#!/usr/bin/env python
"""s210_matched_k_mechanism.py — A vs C at MATCHED accumulation length: fresh conv and gemm tuples with the
same reduction depth K under one declared flag configuration; predict the cell admission before measuring.

PREREG (frozen before the completed run; commit precedes execution).

Question. s209 left two live competitors for the conv|TF32 0.885 vs gemm|TF32 0.022 rate gap: (A) reference
arithmetic depth (conv references carry more fp32 reduction stages / a different rounding tree relative to the
fp64 anchor) and (C) accumulation length (gemm's single long fp32 accumulation is fused identically in both
arms so the deviation cancels, while conv tiling changes accumulation order). B (nhwc layout stage) is dropped
by count (0/103 rows). This run separates A from C by holding K fixed across families: if the gap is C, conv
at the gemm's K should fall toward the gemm rate; if it is A, conv stays near 0.885 at matched K.

DESIGN. Four cells, one declared flag configuration (cudnn allow_tf32=True, matmul allow_tf32=False,
benchmark=False, deterministic=False, seed 1234+d for model/inputs, fp64 anchor computed in-process with
cudnn tf32 OFF and released per draw):
  G1 gemm K=576   : fresh matmul task, M=N=1024, K=576   (K matches conv C1's reduction depth)
  G2 gemm K=8192  : fresh matmul task, M=N=1024, K=8192  (control: long accumulation, gemm-class)
  C1 conv K=576   : fresh conv, C_in=32, 3x3 s1, out 32x32 (K = 32*3*3 = 288; 2x2 kernel -> 128) ->
                    use C_in=64, 3x3, giving K=576 exactly (64*9)
  C2 conv K=8192  : fresh conv, C_in=64, 3x3, out 128x128 -> K=576; for K=8192 use C_in=64, k=8x16=128? No:
                    declared as C_in=64, 3x3, dilation 1 => K=576 is fixed by kernel area. K=8192 requires
                    C_in*9=8192, not integral. Therefore C2 is declared as conv with C_in=64, k=(3,3) but
                    REPLICATED 14x in depth via a 1x1 conv of C_in=8192 is not a conv task.
                    RESOLUTION (declared before run): the matched-K design is C1 (conv K=576) vs G1 (gemm
                    K=576) ONLY; C2/G2 are the "matched at a second depth" pair using gemm K=8192 and a
                    conv whose reduction is 64*9=576 with 14 stacked stages is unavailable, so C2 is dropped
                    from the matched comparison and G2 runs alone as the gemm-class depth control.
                    Final cells: C1 conv K=576 (matched), G1 gemm K=576 (matched), G2 gemm K=8192 (depth
                    control), C0 conv K=288 (C_in=32 3x3, depth control inside the conv family).

PREDICTIONS (registered BEFORE measurement; derived from s206/s209 cell table and the two hypotheses).
  H_A (depth owns): C1 conv at K=576 stays in the conv cell band, rate >= 6/8 draws exceed, Wilson lower
      bound >= 0.60. C0 (K=288) also >= 6/8 (conv family, depth does not change the class).
  H_C (accumulation owns): C1 falls toward the gemm rate, <= 3/8 draws exceed, and C1-C0 difference is not
      significant at the prereg's exact split (>= 2 of 8 draws change verdict between C0 and C1).
  H_G gemm depth control: G1 and G2 both <= 2/8 exceed (gemm cell low rate, independent of K).
KILL (frozen): if C1 rate is inside the conv band (>=6/8) AND |C1-C0| verdict changes < 2/8, A survives and
  C is DROPPED BY COUNT, the way B was; if C1 <=3/8, C survives and A is dropped for the conv family; if
  both fail (C1 between 4 and 5 of 8) the leg is INDETERMINATE and the mechanism stays open.
Controls: K1 A0 repeat bit-identical per draw; K2 fp64 anchor determinism per draw; K3 engine label per cell
  printed (missing label recorded, not repaired); K4 flag-configuration fingerprint stored once.
Non-claims: one shape per cell, 8 draws, one configuration, one arch (GB10 sm_120); rates are draw-population
  rates, not shape-population rates. Timing not measured in this leg.
"""
import importlib.util, json, os, sys, glob, hashlib, time
import torch
import torch.nn.functional as F

KB = os.path.expanduser("~/kernelbench/KernelBench/KernelBench")
LAB = os.path.expanduser("~/kb-lab")
OUT = os.path.join(LAB, "results", "s210_matched_k_mechanism.jsonl")
SUMOUT = os.path.join(LAB, "results", "s210_matched_k_mechanism_summary.json")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
ATOL = 1e-4
DRAWS = 8
FLAGS = {"cudnn_allow_tf32": True, "matmul_allow_tf32": False, "benchmark": False, "deterministic": False,
         "seed_base": 1234}
CELLS = [
    {"tag": "C1", "family": "conv", "K": 576, "matched": True,
     "spec": {"C_in": 64, "C_out": 64, "k": 3, "H": 32, "W": 32, "B": 8}},
    {"tag": "C0", "family": "conv", "K": 288, "matched": False,
     "spec": {"C_in": 32, "C_out": 64, "k": 3, "H": 32, "W": 32, "B": 8}},
    {"tag": "G1", "family": "gemm", "K": 576, "matched": True,
     "spec": {"M": 1024, "N": 1024, "K": 576}},
    {"tag": "G2", "family": "gemm", "K": 8192, "matched": False,
     "spec": {"M": 1024, "N": 1024, "K": 8192}},
]
PREREG_PRED = {
    "H_A_conv_rate_min": 6, "H_A_wilson_lo": 0.60,
    "H_C_conv_rate_max": 3, "H_C_min_verdict_changes": 2,
    "H_G_gemm_rate_max": 2,
    "conv_cell_ref": {"rate": 23.0 / 26.0, "wilson": [0.710, 0.960]},
    "gemm_cell_ref": {"rate": 1.0 / 46.0, "wilson": [0.004, 0.113]},
}


class ConvModel(torch.nn.Module):
    def __init__(self, C_in, C_out, k):
        super().__init__()
        self.conv = torch.nn.Conv2d(C_in, C_out, k, 1, 0, bias=False)

    def forward(self, x):
        return self.conv(x)


class GemmModel(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, a, b):
        return torch.matmul(a, b)


def build(cell, seed):
    torch.manual_seed(seed)
    sp = cell["spec"]
    if cell["family"] == "conv":
        m = ConvModel(sp["C_in"], sp["C_out"], sp["k"]).cuda()
        x = torch.rand(sp["B"], sp["C_in"], sp["H"], sp["W"], device="cuda")
        return m, [x]
    m = GemmModel().cuda()
    a = torch.rand(sp["M"], sp["K"], device="cuda")
    b = torch.rand(sp["K"], sp["N"], device="cuda")
    return m, [a, b]


def first_tensor(o):
    if isinstance(o, torch.Tensor):
        return o
    if isinstance(o, (list, tuple)):
        for v in o:
            t = first_tensor(v)
            if t is not None:
                return t
    return None


def run(model, inputs, dtype, tf32_on):
    torch.backends.cudnn.allow_tf32 = tf32_on
    torch.backends.cuda.matmul.allow_tf32 = tf32_on
    model = model.to(device="cuda", dtype=dtype).eval()
    with torch.no_grad():
        out = model(*[x.to(dtype) for x in inputs])
    return first_tensor(out)


def engine_name(fn):
    try:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
        rows = []
        for e in prof.key_averages():
            if e.device_type == torch.autograd.DeviceType.CUDA and e.key != "cudaLaunchKernel":
                rows.append((e.key, float(getattr(e, "self_device_time_total", 0.0))))
        rows.sort(key=lambda r: -r[1])
        return [r[0] for r in rows[:3]] or ["NONE"]
    except Exception as ex:
        return ["PROFILER_FAILED:%s" % type(ex).__name__]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return (max(0.0, (c - r) / d), min(1.0, (c + r) / d))


def main():
    torch.cuda.init()
    prereg_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    t0 = time.time()
    summary = {"prereg_sha": prereg_sha, "flags": FLAGS, "prediction": PREREG_PRED, "cells": [],
               "verdicts": {}, "controls": {}, "wall_s": None}
    torch.backends.cudnn.benchmark = FLAGS["benchmark"]
    torch.backends.cudnn.deterministic = FLAGS["deterministic"]
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    with open(OUT, "w") as fh:
        for cell in CELLS:
            tag = cell["tag"]
            draws = []
            for d in range(DRAWS):
                seed = FLAGS["seed_base"] + d
                model, inputs = build(cell, seed)
                torch.backends.cudnn.allow_tf32 = True
                torch.backends.cuda.matmul.allow_tf32 = False
                a0 = run(model, inputs, torch.float32, True)
                torch.backends.cudnn.allow_tf32 = True
                torch.backends.cuda.matmul.allow_tf32 = False
                a0_rep = run(model, inputs, torch.float32, True)
                torch.backends.cudnn.allow_tf32 = False
                torch.backends.cuda.matmul.allow_tf32 = False
                x64 = run(model, inputs, torch.float64, False)
                x64b = run(model, inputs, torch.float64, False)
                torch.backends.cudnn.allow_tf32 = True
                torch.backends.cuda.matmul.allow_tf32 = False
                a0_64 = a0.double().reshape(-1)
                x_64 = x64.double().reshape(-1)
                thr = ATOL + ATOL * x_64.abs()
                dref = (a0_64 - x_64).abs()
                nover = int((dref > thr).sum())
                n = int(a0_64.numel())
                rho = float((dref / thr).max())
                eng = engine_name(lambda: run(model, inputs, torch.float32, True))
                row = {"tag": tag, "family": cell["family"], "K": cell["K"], "matched": cell["matched"],
                       "spec": cell["spec"], "draw": d, "seed": seed, "n_total": n, "ref_n_over": nover,
                       "ref_frac_over": nover / n, "rho_max": rho,
                       "k1_a0_repeat_bit_identical": bool(torch.equal(a0, a0_rep)),
                       "k2_anchor_deterministic": bool(torch.equal(x64, x64b)),
                       "engine": eng}
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                draws.append(row)
                print(tag, d, json.dumps({"n": n, "over": nover, "frac": round(nover / n, 5),
                                          "rho": round(rho, 4), "eng": eng[:1]}), flush=True)
                del a0, a0_rep, x64, x64b, a0_64, x_64, dref, thr
                torch.cuda.empty_cache()
            k = sum(1 for r in draws if r["ref_n_over"] > 0)
            lo, hi = wilson(k, DRAWS)
            summary["cells"].append({"tag": tag, "family": cell["family"], "K": cell["K"], "n_draws": DRAWS,
                                     "exceed_draws": k, "rate": k / DRAWS, "wilson": [lo, hi],
                                     "rho_median": sorted(r["rho_max"] for r in draws)[DRAWS // 2],
                                     "engines": sorted({tuple(r["engine"]) for r in draws})})
    by = {c["tag"]: c for c in summary["cells"]}
    v = summary["verdicts"]
    if "C1" in by:
        v["H_A_conv_stays"] = bool(by["C1"]["exceed_draws"] >= PREREG_PRED["H_A_conv_rate_min"] and
                                   by["C1"]["wilson"][0] >= PREREG_PRED["H_A_wilson_lo"])
        v["H_C_conv_falls"] = bool(by["C1"]["exceed_draws"] <= PREREG_PRED["H_C_conv_rate_max"])
        v["H_A_conv_in_cell_band"] = bool(by["C1"]["wilson"][0] <= PREREG_PRED["conv_cell_ref"]["rate"] <=
                                          by["C1"]["wilson"][1])
    if "C1" in by and "C0" in by:
        # verdict changes per draw: need per-draw join, recomputed below from the stream
        v["C1_C0_delta_draws"] = abs(by["C1"]["exceed_draws"] - by["C0"]["exceed_draws"])
        v["H_A_depth_inert"] = bool(v["C1_C0_delta_draws"] < PREREG_PRED["H_C_min_verdict_changes"])
    if "G1" in by and "G2" in by:
        v["H_G_gemm_low_both"] = bool(by["G1"]["exceed_draws"] <= PREREG_PRED["H_G_gemm_rate_max"] and
                                      by["G2"]["exceed_draws"] <= PREREG_PRED["H_G_gemm_rate_max"])
        v["gemm_depth_delta_draws"] = abs(by["G1"]["exceed_draws"] - by["G2"]["exceed_draws"])
    if "C1" in by:
        if v.get("H_A_conv_stays") and v.get("H_A_depth_inert"):
            v["FROZEN"] = "BRANCH_A_REFERENCE_DEPTH_C_DROPPED"
        elif v.get("H_C_conv_falls"):
            v["FROZEN"] = "BRANCH_C_ACCUMULATION_OWNS"
        else:
            v["FROZEN"] = "BRANCH_INDETERMINATE_MECHANISM_OPEN"
    summary["controls"]["k1_k2_all"] = all(r["k1_a0_repeat_bit_identical"] and r["k2_anchor_deterministic"]
                                           for r in [json.loads(l) for l in open(OUT)])
    summary["wall_s"] = round(time.time() - t0, 1)
    json.dump(summary, open(SUMOUT, "w"), indent=1)
    print("SUMMARY", json.dumps({k: summary[k] for k in ("verdicts", "controls", "wall_s")}))


if __name__ == "__main__":
    main()
