#!/usr/bin/env python
"""s212_engine_instrument.py — D3 repair: single-launch kernel census with argmax + margin, re-read of
the s210/s211 conv cells, and the discriminating third conv geometry that straddles the two observed
dispatch paths.

PREREG (frozen before the run; this commit precedes execution).

Why. s211 recorded D3: engine_name() sorted by summed self_device_time_total over a multi-iteration
window and returned rows[:3], so the "top-time kernel" claim was really a SET whose ordering flipped
between draws (C1p draw 0 cutlass first, draw 2 copy first). The consequence s211 drew -- "reference
path is shape-conditional inside the conv family" -- therefore rests on a dispatch key the instrument
cannot yet produce. This leg repairs the instrument, then uses it.

Instrument (repaired). One profile of ONE forward call, torch.profiler events (not key_averages),
counting launches per kernel name and summing per-kernel device time over that single call. Report:
  n_launch per name, share = self device time / total device time, argmax_name, argmax_share,
  margin = argmax_share / second_share, n_kernel_names.
Claim rule (pre-declared): a cell's dispatch key is the argmax kernel name ONLY IF argmax_share >= 0.30
  AND margin >= 1.25 over the runner-up; otherwise the key is "MULTI:<n>_names" and the cell is declared
  UNDECIDED (a set, not a key). This rule is applied to every cell before any mechanism reading.

Cells (all one declared flag configuration: cudnn allow_tf32=True, matmul allow_tf32=False,
benchmark=False, deterministic=False):
  R-C1s210  conv  C_in=64,C_out=64,k=3,H=32,W=32,B=8   K=576  (s210's exceeding cell)
  R-C0s210  conv  C_in=32,C_out=64,k=3,H=32,W=32,B=8   K=288  (s210's passing cell)
  R-C1ps211 conv  C_in=64,C_out=32,k=3,H=16,W=16,B=4   K=576  (s211's exceeding cell)
  R-C0ps211 conv  C_in=32,C_out=32,k=3,H=16,W=16,B=4   K=288  (s211's passing cell)
  D-C3      conv  C_in=48,C_out=64,k=3,H=24,W=24,B=6   K=432  (discriminating: between the two K levels,
                                                              output extent between the two observed cells)
Each cell is profiled on 4 independent draws (seed 4321+d) with weights and inputs redrawn, so the
  dispatch key is measured per draw, not once.

PREDICTIONS (registered before measurement):
  P1  The repaired instrument gives a DECIDED key (argmax_share>=0.30, margin>=1.25) on the s210 cells
      that s211's set could not resolve, i.e. at least 2 of the 4 read-back cells decide.
  P2  The two exceeding cells (R-C1s210, R-C1ps211) share ONE argmax kernel name, and it is a tensor-op
      / tf32 conv engine, not a layout/pointwise kernel.
  P3  The two passing cells do NOT share that name with the exceeding cells: s211's C0p (magma+winograd)
      differs from s210's C0 (cutlass tf32 fprop) -- this is the shape-conditional dispatch claim
      stated as a measured key rather than a set difference.
KILL (frozen):
  KILL_INSTRUMENT_UNDECIDED if fewer than 2 of 4 read-back cells decide => the repair did not buy a key
    and the shape-conditional path claim stays open (report as such, no mechanism claim).
  KILL_P1_FALSE if the two exceeding cells do not share an argmax name => the path claim is per-shape,
    not per-family, and s210's "family is a proxy for path" is withdrawn to "per-tuple".
  KILL_P3_FALSE if the passing cells DO share the exceeding cells' argmax name => dispatch does not
    explain the gate flip on these cells and the mechanism reopens to arithmetic.
Controls: K1 A0 bit-identical repeat per draw; K2 fp64 anchor determinism; K3 flag fingerprint stored
  once; K4 the two exceeding cells' rho is re-measured and tied out to s210/s211 recorded values.
Non-claims: 5 cells, one arch (GB10 sm_120), one configuration, 4 draws; dispatch keys are per-draw
  observations, not a property of an op class; no timing claim beyond the profiler's device time.
"""
import json, os, hashlib, time
import torch

LAB = os.path.expanduser("~/kb-lab")
OUT = os.path.join(LAB, "results", "s212_engine_instrument.jsonl")
SUMOUT = os.path.join(LAB, "results", "s212_engine_instrument_summary.json")
S210 = os.path.join(LAB, "results", "s210_matched_k_mechanism_summary.json")
S211 = os.path.join(LAB, "results", "s211_second_shape_replication_summary.json")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
ATOL = 1e-4
DRAWS = 4
FLAGS = {"cudnn_allow_tf32": True, "matmul_allow_tf32": False, "benchmark": False, "deterministic": False,
         "seed_base": 4321}
DECIDE_SHARE = 0.30
DECIDE_MARGIN = 1.25
CELLS = [
    {"tag": "R-C1s210", "family": "conv", "K": 576, "spec": {"C_in": 64, "C_out": 64, "k": 3, "H": 32, "W": 32, "B": 8}},
    {"tag": "R-C0s210", "family": "conv", "K": 288, "spec": {"C_in": 32, "C_out": 64, "k": 3, "H": 32, "W": 32, "B": 8}},
    {"tag": "R-C1ps211", "family": "conv", "K": 576, "spec": {"C_in": 64, "C_out": 32, "k": 3, "H": 16, "W": 16, "B": 4}},
    {"tag": "R-C0ps211", "family": "conv", "K": 288, "spec": {"C_in": 32, "C_out": 32, "k": 3, "H": 16, "W": 16, "B": 4}},
    {"tag": "D-C3", "family": "conv", "K": 432, "spec": {"C_in": 48, "C_out": 64, "k": 3, "H": 24, "W": 24, "B": 6}},
]
LAYOUT_TOKENS = ("nhwc", "nchw", "copy", "elementwise", "vectorized", "memcpy", "fill")


class ConvModel(torch.nn.Module):
    def __init__(self, C_in, C_out, k):
        super().__init__()
        self.conv = torch.nn.Conv2d(C_in, C_out, k, 1, 0, bias=False)

    def forward(self, x):
        return self.conv(x)


def set_cfg(cudnn_tf32, matmul_tf32):
    torch.backends.cudnn.allow_tf32 = bool(cudnn_tf32)
    torch.backends.cuda.matmul.allow_tf32 = bool(matmul_tf32)
    torch.backends.cudnn.benchmark = bool(FLAGS["benchmark"])
    torch.backends.cudnn.deterministic = bool(FLAGS["deterministic"])


def run(model, x, dtype):
    with torch.no_grad():
        return model(x.to(dtype))


def kernel_census(fn):
    """ONE forward call under torch.profiler; per-kernel launch count and device-time share from raw
    events. Returns argmax name/share/margin and the full census. This is the D3 repair: a single
    launch window, argmax by summed device time with an explicit margin, no set-of-three truncation."""
    from torch.profiler import profile, ProfilerActivity
    try:
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
        torch.cuda.synchronize()
        census = {}
        for e in prof.events():
            if getattr(e, "device_type", None) != torch.autograd.DeviceType.CUDA:
                continue
            name = e.name or e.key or "UNKNOWN"
            if name in ("cudaLaunchKernel", "cudaDeviceSynchronize"):
                continue
            t = float(getattr(e, "device_time_total", 0.0) or getattr(e, "cuda_time_total", 0.0) or 0.0)
            d = census.setdefault(name, {"n_launch": 0, "dev_us": 0.0})
            d["n_launch"] += 1
            d["dev_us"] += t
        if not census:
            return {"argmax_name": "NONE", "argmax_share": 0.0, "margin": 0.0, "n_names": 0, "census": {}}
        total = sum(v["dev_us"] for v in census.values()) or 1.0
        ranked = sorted(census.items(), key=lambda kv: -kv[1]["dev_us"])
        top_name, top = ranked[0]
        top_share = top["dev_us"] / total
        second_share = (ranked[1][1]["dev_us"] / total) if len(ranked) > 1 else 0.0
        margin = (top_share / second_share) if second_share > 0 else float("inf")
        out_census = {k: {"n_launch": v["n_launch"], "share": v["dev_us"] / total} for k, v in ranked}
        return {"argmax_name": top_name, "argmax_share": top_share, "margin": margin,
                "n_names": len(ranked), "census": out_census}
    except Exception as ex:
        return {"argmax_name": "PROFILER_FAILED:%s" % type(ex).__name__, "argmax_share": 0.0, "margin": 0.0,
                "n_names": 0, "census": {}}


def decide(c):
    """Pre-declared decision rule, applied verbatim to every cell before any mechanism reading."""
    if c["argmax_share"] >= DECIDE_SHARE and c["margin"] >= DECIDE_MARGIN and c["argmax_name"] not in ("NONE",):
        return "DECIDED", c["argmax_name"]
    return "UNDECIDED", "MULTI:%d_names" % c["n_names"]


def is_engine(name):
    low = name.lower()
    if any(tok in low for tok in LAYOUT_TOKENS):
        return False
    return ("gemm" in low) or ("conv" in low) or ("sgemm" in low) or ("xmma" in low) or ("cutlass" in low) \
        or ("magma" in low) or ("winograd" in low) or ("implicit" in low)


def rho_stats(a0, x64):
    thr = ATOL + ATOL * x64.abs()
    d = (a0.double() - x64).abs()
    n_over = int((d > thr).sum())
    rho = float((d / thr).max())
    return n_over, rho, int(x64.numel())


def main():
    torch.cuda.init()
    prereg_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    t0 = time.time()
    summary = {"prereg_sha": prereg_sha, "flags": FLAGS, "decide_share": DECIDE_SHARE,
               "decide_margin": DECIDE_MARGIN, "rows": [], "cells": {}, "kills": {}, "controls": {}}
    prior = {}
    for path, tag in ((S210, "s210"), (S211, "s211")):
        try:
            prior[tag] = json.load(open(path))
        except Exception:
            prior[tag] = {}
    set_cfg(FLAGS["cudnn_allow_tf32"], FLAGS["matmul_allow_tf32"])
    with open(OUT, "w") as fh:
        for cell in CELLS:
            tag, spec = cell["tag"], cell["spec"]
            per_draw = []
            for d in range(DRAWS):
                seed = FLAGS["seed_base"] + d
                torch.manual_seed(seed)
                model = ConvModel(spec["C_in"], spec["C_out"], spec["k"]).cuda()
                x = torch.randn(spec["B"], spec["C_in"], spec["H"], spec["W"], device="cuda", dtype=torch.float32)
                a0 = run(model, x, torch.float32)
                a0_rep = run(model, x, torch.float32)
                model64 = ConvModel(spec["C_in"], spec["C_out"], spec["k"]).double().cuda()
                model64.load_state_dict({k: v.double() for k, v in model.state_dict().items()})
                x64 = run(model64, x, torch.float64)
                x64b = run(model64, x, torch.float64)
                n_over, rho, n_total = rho_stats(a0, x64)
                cen = kernel_census(lambda: run(model, x, torch.float32))
                key_state, key = decide(cen)
                row = {"tag": tag, "family": cell["family"], "K": cell["K"], "spec": spec, "draw": d,
                       "seed": seed, "n_total": n_total, "ref_n_over": n_over, "ref_frac_over": n_over / n_total,
                       "rho_max": rho, "argmax_name": cen["argmax_name"], "argmax_share": cen["argmax_share"],
                       "margin": cen["margin"], "n_names": cen["n_names"], "dispatch_key": key,
                       "key_state": key_state, "argmax_is_engine": bool(is_engine(cen["argmax_name"])),
                       "census": cen["census"],
                       "k1_a0_repeat_bit_identical": bool(torch.equal(a0, a0_rep)),
                       "k2_anchor_deterministic": bool(torch.equal(x64, x64b)),
                       "exceeds_1e-4": bool(rho > 1.0)}
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                per_draw.append(row)
                del model, model64, x, a0, a0_rep, x64, x64b
                torch.cuda.empty_cache()
            decided = [r for r in per_draw if r["key_state"] == "DECIDED"]
            keys = sorted(set(r["dispatch_key"] for r in decided))
            summary["cells"][tag] = {
                "K": cell["K"], "spec": spec, "n_decided": len(decided), "n_draws": len(per_draw),
                "keys": keys, "exceed_rate": sum(1 for r in per_draw if r["exceeds_1e-4"]) / len(per_draw),
                "rho_median": sorted(r["rho_max"] for r in per_draw)[len(per_draw) // 2],
                "argmax_names": sorted(set(r["argmax_name"] for r in per_draw)),
                "engine_argmax_frac": sum(1 for r in per_draw if r["argmax_is_engine"]) / len(per_draw),
            }
            summary["rows"].extend(per_draw)
    # Frozen kill clauses, evaluated on the recorded rows.
    readback = ["R-C1s210", "R-C0s210", "R-C1ps211", "R-C0ps211"]
    n_decided_cells = sum(1 for t in readback if summary["cells"][t]["n_decided"] >= 1)
    summary["kills"]["KILL_INSTRUMENT_UNDECIDED"] = bool(n_decided_cells < 2)
    exceed_tags = ["R-C1s210", "R-C1ps211"]
    pass_tags = ["R-C0s210", "R-C0ps211"]
    exceed_keys = set()
    for t in exceed_tags:
        exceed_keys |= set(summary["cells"][t]["keys"])
    pass_keys = set()
    for t in pass_tags:
        pass_keys |= set(summary["cells"][t]["keys"])
    summary["kills"]["KILL_P1_FALSE"] = bool(len(exceed_keys & pass_keys) > 0 or len(exceed_keys) == 0)
    summary["kills"]["KILL_P3_FALSE"] = bool(len(exceed_keys & pass_keys) > 0)
    summary["controls"] = {
        "K1_all_bit_identical": all(r["k1_a0_repeat_bit_identical"] for r in summary["rows"]),
        "K2_all_deterministic": all(r["k2_anchor_deterministic"] for r in summary["rows"]),
        "K4_tieout": {},
    }
    # K4: tie the two s210 cells back to the recorded rho/rate.
    try:
        s210 = prior["s210"]
        cells210 = s210.get("cells", {})
        for t, src in (("R-C1s210", "C1"), ("R-C0s210", "C0")):
            if src in cells210:
                rec = cells210[src]
                summary["controls"]["K4_tieout"][t] = {
                    "recorded_rho": rec.get("rho_median"), "measured_rho": summary["cells"][t]["rho_median"],
                    "recorded_rate": rec.get("exceed_rate"), "measured_rate": summary["cells"][t]["exceed_rate"]}
    except Exception as ex:
        summary["controls"]["K4_tieout"]["error"] = type(ex).__name__
    try:
        s211 = prior["s211"]
        cells211 = s211.get("cells", {})
        for t, src in (("R-C1ps211", "C1p"), ("R-C0ps211", "C0p")):
            if src in cells211:
                rec = cells211[src]
                summary["controls"]["K4_tieout"][t] = {
                    "recorded_rho": rec.get("rho_median"), "measured_rho": summary["cells"][t]["rho_median"],
                    "recorded_rate": rec.get("exceed_rate"), "measured_rate": summary["cells"][t]["exceed_rate"]}
    except Exception as ex:
        summary["controls"]["K4_tieout"]["s211_error"] = type(ex).__name__
    # Frozen verdict.
    if summary["kills"]["KILL_INSTRUMENT_UNDECIDED"]:
        verdict = "INSTRUMENT_UNDECIDED"
    elif summary["kills"]["KILL_P1_FALSE"] or summary["kills"]["KILL_P3_FALSE"]:
        verdict = "DISPATCH_PER_TUPLE"
    else:
        verdict = "DISPATCH_KEY_MEASURED_SHAPE_CONDITIONAL"
    summary["verdict"] = verdict
    summary["wall_s"] = round(time.time() - t0, 2)
    summary["sha_out"] = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
    with open(SUMOUT, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps({"verdict": verdict, "kills": summary["kills"], "cells": {
        k: {kk: v[kk] for kk in ("n_decided", "keys", "exceed_rate", "rho_median", "engine_argmax_frac")}
        for k, v in summary["cells"].items()}, "controls": summary["controls"], "wall_s": summary["wall_s"]},
        indent=1))


if __name__ == "__main__":
    main()
