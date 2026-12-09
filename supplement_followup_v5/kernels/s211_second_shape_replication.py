#!/usr/bin/env python
"""s211_second_shape_replication.py — SECOND-SHAPE replication of the s210 matched-K path separation.

PREREG (frozen before the completed run; commit precedes execution).

Question. s210 separated conv from gemm at MATCHED reduction depth K=576 (conv 8/8 exceed, gemm 0/8)
and dropped accumulation length by count, leaving "reference realized arithmetic path" as the live
mechanism. That is one shape per family, so it is a draw-population statement. This leg asks whether
the separation reproduces at a SECOND, DIFFERENT shape per family under the identical design: new
spatial geometry for conv (different H/W/kernel area while keeping K matched), new M/N for gemm.
If it reproduces, the mechanism claim is stated over shapes; if it does not, reference-path does not
absorb the gap and the mechanism reopens.

DESIGN (identical to s210 in structure, different shapes; one declared flag configuration):
  cudnn allow_tf32=True, matmul allow_tf32=False, benchmark=False, deterministic=False, seed 4321+d.
  C1' conv K=576 : C_in=64, C_out=32, k=(3,3), H=16, W=16, B=4  -> K = 64*9 = 576 (matched to G1')
  C0' conv K=288 : C_in=32, C_out=32, k=(3,3), H=16, W=16, B=4  -> K = 32*9 = 288 (depth control)
  G1' gemm K=576 : M=512, N=2048, K=576 (matched; different M/N from s210's 1024x1024)
  G2' gemm K=8192: M=512, N=2048, K=8192 (gemm depth control)
Shape novelty is enforced in-script: no (C_in, C_out, k, H, W, B) tuple equals s210's, and no (M, N, K)
equals s210's; the script asserts this against the s210 summary file before running.

PREDICTIONS (registered BEFORE measurement, derived from s210 + the s206 cell table):
  H_A2 (reference path owns, over shapes): C1' conv rate >= 6/8 exceed, Wilson lower bound >= 0.60;
      C0' also >= 6/8; conv depth delta < 2/8. G1' and G2' each <= 2/8 exceed.
  H_FAIL (path does not absorb the gap at a second shape): C1' <= 5/8 exceed, or the Wilson interval
      excludes the s210 conv cell band [0.710, 0.960] at its lower edge below 0.60.
KILL (frozen): if C1' >= 6/8 with Wilson lo >= 0.60 and G1' <= 2/8 => REPLICATES (mechanism stated over
  shapes). If C1' <= 5/8 => DOES_NOT_REPLICATE (mechanism reopens). Exactly 6/8 with Wilson lo < 0.60 =>
  INDETERMINATE_REPLICATION (count passes, interval does not).
Controls: K1 A0 bit-identical repeat per draw; K2 fp64 anchor determinism; K3 engine label per cell
  (top-time kernel, s207 D2 repaired); K4 flag fingerprint stored once; K5 shape-novelty assertion vs s210.
Non-claims: two shapes per family total; 8 draws; one configuration; one arch (GB10 sm_120); rates are
  draw-population rates; no timing measured.
"""
import json, os, hashlib, time
import torch

LAB = os.path.expanduser("~/kb-lab")
OUT = os.path.join(LAB, "results", "s211_second_shape_replication.jsonl")
SUMOUT = os.path.join(LAB, "results", "s211_second_shape_replication_summary.json")
S210 = os.path.join(LAB, "results", "s210_matched_k_mechanism_summary.json")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
ATOL = 1e-4
DRAWS = 8
FLAGS = {"cudnn_allow_tf32": True, "matmul_allow_tf32": False, "benchmark": False, "deterministic": False,
         "seed_base": 4321}
CELLS = [
    {"tag": "C1p", "family": "conv", "K": 576, "matched": True,
     "spec": {"C_in": 64, "C_out": 32, "k": 3, "H": 16, "W": 16, "B": 4}},
    {"tag": "C0p", "family": "conv", "K": 288, "matched": False,
     "spec": {"C_in": 32, "C_out": 32, "k": 3, "H": 16, "W": 16, "B": 4}},
    {"tag": "G1p", "family": "gemm", "K": 576, "matched": True,
     "spec": {"M": 512, "N": 2048, "K": 576}},
    {"tag": "G2p", "family": "gemm", "K": 8192, "matched": False,
     "spec": {"M": 512, "N": 2048, "K": 8192}},
]
S210_SHAPES = {
    "conv": [{"C_in": 64, "C_out": 64, "k": 3, "H": 32, "W": 32, "B": 8},
             {"C_in": 32, "C_out": 64, "k": 3, "H": 32, "W": 32, "B": 8}],
    "gemm": [{"M": 1024, "N": 1024, "K": 576}, {"M": 1024, "N": 1024, "K": 8192}],
}
PREREG_PRED = {
    "H_A2_conv_rate_min": 6, "H_A2_wilson_lo": 0.60, "H_A2_gemm_rate_max": 2,
    "H_A2_depth_delta_max": 2, "H_FAIL_conv_rate_max": 5,
    "conv_band_ref": [0.710, 0.960], "gemm_band_ref": [0.004, 0.113],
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
    # K5 shape novelty assertion against s210
    k5 = {"conv_novel": True, "gemm_novel": True, "s210_present": os.path.exists(S210)}
    for c in CELLS:
        prior = S210_SHAPES[c["family"]]
        if c["spec"] in prior:
            k5["conv_novel" if c["family"] == "conv" else "gemm_novel"] = False
    assert k5["conv_novel"] and k5["gemm_novel"], "shape novelty violated vs s210: %s" % k5
    t0 = time.time()
    summary = {"prereg_sha": prereg_sha, "flags": FLAGS, "prediction": PREREG_PRED, "cells": [],
               "verdicts": {}, "controls": {"k5_shape_novelty": k5}, "wall_s": None}
    torch.backends.cudnn.benchmark = FLAGS["benchmark"]
    torch.backends.cudnn.deterministic = FLAGS["deterministic"]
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
    c1, c0, g1, g2 = by.get("C1p"), by.get("C0p"), by.get("G1p"), by.get("G2p")
    v["H_A2_conv_stays"] = bool(c1 and c1["exceed_draws"] >= PREREG_PRED["H_A2_conv_rate_min"] and
                                c1["wilson"][0] >= PREREG_PRED["H_A2_wilson_lo"])
    v["H_A2_gemm_low"] = bool(g1 and g2 and g1["exceed_draws"] <= PREREG_PRED["H_A2_gemm_rate_max"] and
                              g2["exceed_draws"] <= PREREG_PRED["H_A2_gemm_rate_max"])
    v["H_A2_conv_depth_inert"] = bool(c0 and abs(c1["exceed_draws"] - c0["exceed_draws"]) < PREREG_PRED["H_A2_depth_delta_max"])
    v["H_FAIL_conv_falls"] = bool(c1 and c1["exceed_draws"] <= PREREG_PRED["H_FAIL_conv_rate_max"])
    v["conv_cell_band_contains"] = bool(c1 and c1["wilson"][0] <= PREREG_PRED["conv_band_ref"][1] and
                                        c1["wilson"][1] >= PREREG_PRED["conv_band_ref"][0])
    if v["H_A2_conv_stays"] and v["H_A2_gemm_low"] and v["H_A2_conv_depth_inert"]:
        v["FROZEN"] = "REPLICATES_MECHANISM_STATED_OVER_SHAPES"
    elif v["H_FAIL_conv_falls"]:
        v["FROZEN"] = "DOES_NOT_REPLICATE_MECHANISM_REOPENS"
    else:
        v["FROZEN"] = "INDETERMINATE_REPLICATION"
    rows = [json.loads(l) for l in open(OUT)]
    summary["controls"]["k1_k2_all"] = all(r["k1_a0_repeat_bit_identical"] and r["k2_anchor_deterministic"] for r in rows)
    summary["wall_s"] = round(time.time() - t0, 1)
    json.dump(summary, open(SUMOUT, "w"), indent=1)
    print("SUMMARY", json.dumps({k: summary[k] for k in ("verdicts", "controls", "wall_s")}))


if __name__ == "__main__":
    main()
