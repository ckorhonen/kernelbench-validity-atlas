#!/usr/bin/env python3
"""s227 — pre-warm / allocator-state control on the s226 draw-unstable cells (GPU, GB10). LEADING NEXT ACTION of s226.

PREREG (frozen before any computation; this docstring IS the prereg, commit precedes run).

BACKGROUND: s226 measured within-cell rho spread 1.226/1.350/1.582 across 16 fresh-process draws per cell at fixed
shape, seed and flags, with same-seed repeats bit-identical by rho. s225 removed depth and extent. The frontier is
what owns the ~10x residual inside one compute instance. The s226 profile census shows the compute kernel
(cutlass_tensorop_s1688fprop_optimized_tf32_64x64_32x5_nhwc_align4) holds only 0.33-0.56 of device time, while
nchwToNhwc layout conversion takes 0.40-0.41 and nhwcToNchw 0.22-0.24. So the profiled forward contains a
layout->compute->layout pipeline, and the layout stages are a plausible owner of draw-to-draw arithmetic variation
if their scheduling/state (workspace, allocator order, launch order) varies per process.

QUESTION: does the s226 draw spread survive when (a) the layout kernel is warmed before the measured call so the
conversion is not inside the profiled/measured window, and (b) allocation order is fixed by an identical cache-clear
and pre-allocation sequence per draw?

DESIGN (declared, frozen): the three s226 cells, same flags (cudnn allow_tf32=True, matmul allow_tf32=False,
benchmark=False, deterministic=False), seed base 4321+d, 16 fresh processes per ARM. Three arms:
  ARM_A  replicate s226 exactly (control; expected spread reproduces 1.2-1.6x). If ARM_A does not reproduce the
         s226 spread, the verdict is VOID (day-to-day instability) and no claim is made.
  ARM_B  pre-warm: one full forward on the same inputs before the measured forward, plus an explicit
         torch.cuda.synchronize() and torch.cuda.empty_cache() before each of the two forwards. rho measured on
         the post-warm forward. This is the reflection's committed pre-warm control.
  ARM_C  allocator-state: torch.cuda.empty_cache() + a fixed-size scratch allocation/free ladder executed before
         the measured forward in a fixed order (declared sizes 1,8,64 MiB), no warm forward. Isolates cache state
         from warm-kernel state.
rho is computed EXACTLY as s212/s226 (max |a0 - a_fp64| / (1e-4 + 1e-4|a_fp64|)), fp64 anchor by weight copy.

FROZEN DECISION RULE (declared before measurement; bars reused from s226):
  Let W_A, W_B, W_C be the max within-cell spread (max rho / min rho) across the 16 draws of each arm, taken over
  the three cells as in s226.
  if ARM_A does not reproduce (W_A < 1.17 in all three cells): VOID_CONTROL_FAILED, no claim.
  elif W_B < 1.17 and W_C < 1.17: LAYOUT_STATE_OWNS_SPREAD — the draw spread is launch-order/allocator/workspace
       state entering through the layout path; the residual is not arithmetic and the census column ships with a
       draw interval only, not an unmodelled arithmetic residual.
  elif W_B < 1.17 and W_C >= 1.17: WARM_STATE_OWNS_SPREAD — warming alone collapses it while cache-clearing does not,
       so the owner is warmed-kernel/plan state (a cudnn plan or workspace reuse), not raw allocation order.
  elif W_B >= 1.17 and W_C < 1.17: ALLOCATION_ORDER_OWNS_SPREAD — clearing/cache state is sufficient; warm kernels
       are not the owner.
  else: RESIDUAL_SURVIVES_CONTROLS — neither pre-warm nor allocator order collapses the spread; the ~10.6x residual
       stays unmodelled and moves to the workspace-size sweep (s228) as the reflection planned.

KILL / INSTRUMENT CLAUSES:
  KILL_INSTRUMENT_FAILED if >4 of 144 draws fail to produce a finite rho => no verdict, debt carried.
  KILL_ENGINE_UNSTABLE if the compute-filtered argmax instance differs across draws within a cell => the verdict is
    reported with that qualifier (s226's corrected key: filter to conv/gemm-class symbols, not argmax-of-all).
  K1 same-process bit-identical repeat of a0 per draw (expected True).
  K2 fp64 anchor determinism per draw (expected True).
  K3 tie-out: ARM_A cell medians vs s226's medians (7.461/6.852/6.247), reported as diagnostic.
  K4 profile census per draw with the compute-filtered key (s226 instrument defect D6 discharged here).

Non-claims: 3 cells, one arch, one flag config, one torch build; timing is not claimed; only rho stability is.
Writes: results/s227_prewarm.jsonl, results/s227_prewarm_summary.json. Runs on spark in ~/kb-lab.
"""
import json, os, subprocess, sys, statistics as st

LAB = os.path.expanduser("~/kb-lab")
PY = os.path.expanduser("~/kernelbench/.venv/bin/python")
OUT = os.path.join(LAB, "results", "s227_prewarm.jsonl")
SUM = os.path.join(LAB, "results", "s227_prewarm_summary.json")
DRAWS = 16
ARMS = ["A", "B", "C"]
FLAGS = {"cudnn_allow_tf32": True, "matmul_allow_tf32": False, "benchmark": False, "deterministic": False,
         "seed_base": 4321}
ATOL = 1e-4
BAND = 1.17
SCRATCH_MIB = [1, 8, 64]
COMPUTE_PAT = ("implicit_gemm", "cutlass", "winograd", "magma", "s1688", "sgemm", "xmma", "cudnn::Kernel",
               "engines_precompiled::", "conv")
PLUMBING_PAT = ("nchwToNhwc", "nhwcToNchw", "Memset", "copy", "elementwise", "RowwiseMoments", "ComputeFusedParams")
CELLS = [
    {"tag": "R-C1s210", "spec": {"C_in": 64, "C_out": 64, "k": 3, "H": 32, "W": 32, "B": 8},
     "s226_rho_median": 7.461484019029565},
    {"tag": "R-C0s210", "spec": {"C_in": 32, "C_out": 64, "k": 3, "H": 32, "W": 32, "B": 8},
     "s226_rho_median": 6.851630730511316},
    {"tag": "R-C1ps211", "spec": {"C_in": 64, "C_out": 32, "k": 3, "H": 16, "W": 16, "B": 4},
     "s226_rho_median": 6.246929371270043},
]


def child_main(arm, tag, spec_json, seed):
    import torch
    spec = json.loads(spec_json)
    torch.backends.cudnn.allow_tf32 = bool(FLAGS["cudnn_allow_tf32"])
    torch.backends.cuda.matmul.allow_tf32 = bool(FLAGS["matmul_allow_tf32"])
    torch.backends.cudnn.benchmark = bool(FLAGS["benchmark"])
    torch.backends.cudnn.deterministic = bool(FLAGS["deterministic"])
    torch.manual_seed(seed)
    conv = torch.nn.Conv2d(spec["C_in"], spec["C_out"], spec["k"], 1, 0, bias=False).cuda()
    x = torch.randn(spec["B"], spec["C_in"], spec["H"], spec["W"], device="cuda", dtype=torch.float32)

    def fwd(m, inp, dt):
        with torch.no_grad():
            return m(inp.to(dt))

    # arm-specific pre-measurement state manipulation, fixed order
    if arm == "B":
        torch.cuda.empty_cache()
        fwd(conv, x, torch.float32)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    elif arm == "C":
        torch.cuda.empty_cache()
        bufs = []
        for mib in SCRATCH_MIB:
            b = torch.empty(mib * 1024 * 1024 // 4, device="cuda", dtype=torch.float32)
            bufs.append(b)
        for b in bufs:
            del b
        torch.cuda.empty_cache()

    a0 = fwd(conv, x, torch.float32)
    a0b = fwd(conv, x, torch.float32)
    m64 = torch.nn.Conv2d(spec["C_in"], spec["C_out"], spec["k"], 1, 0, bias=False).double().cuda()
    m64.load_state_dict({k: v.double() for k, v in conv.state_dict().items()})
    x64 = fwd(m64, x, torch.float64)
    x64b = fwd(m64, x, torch.float64)
    thr = ATOL + ATOL * x64.abs()
    d = (a0.double() - x64).abs()
    n_over = int((d > thr).sum())
    rho = float((d / thr).max())
    n_total = int(x64.numel())

    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fwd(conv, x, torch.float32)
    torch.cuda.synchronize()
    census = {}
    for e in prof.events():
        if getattr(e, "device_type", None) != torch.autograd.DeviceType.CUDA:
            continue
        name = e.name or e.key or "UNKNOWN"
        if name in ("cudaLaunchKernel", "cudaDeviceSynchronize"):
            continue
        t = float(getattr(e, "device_time_total", 0.0) or getattr(e, "cuda_time_total", 0.0) or 0.0)
        c = census.setdefault(name, {"n_launch": 0, "dev_us": 0.0})
        c["n_launch"] += 1
        c["dev_us"] += t
    total = sum(v["dev_us"] for v in census.values()) or 1.0
    ranked = sorted(census.items(), key=lambda kv: -kv[1]["dev_us"])
    # s226 instrument defect D6 discharged: compute-filtered key (positive filter, plumbing dropped)
    comp = [(k, v) for k, v in ranked if any(p in k for p in COMPUTE_PAT) and not any(p in k for p in PLUMBING_PAT)]
    top_name, top = (comp[0] if comp else ("NONE", {"dev_us": 0.0}))
    top_share = top["dev_us"] / total
    second = (comp[1][1]["dev_us"] / total) if len(comp) > 1 else 0.0
    row = {
        "arm": arm, "tag": tag, "seed": seed, "spec": spec, "pid": os.getpid(), "n_total": n_total,
        "ref_n_over": n_over, "ref_frac_over": n_over / n_total, "rho_max": rho,
        "exceeds_1e-4": bool(rho > 1.0),
        "compute_argmax_name": top_name, "compute_argmax_share": top_share,
        "compute_margin": (top_share / second) if second > 0 else None,
        "n_compute_names": len(comp), "n_names": len(ranked),
        "census": {k: {"n_launch": v["n_launch"], "share": v["dev_us"] / total} for k, v in ranked},
        "k1_a0_repeat_bit_identical": bool(torch.equal(a0, a0b)),
        "k2_anchor_deterministic": bool(torch.equal(x64, x64b)),
        "torch": torch.__version__,
    }
    print("ROWJSON" + json.dumps(row))


def parent_main():
    import hashlib
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    prereg_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    rows, fails = [], []
    with open(OUT, "w") as fh:
        for arm in ARMS:
            for cell in CELLS:
                for d in range(DRAWS):
                    seed = FLAGS["seed_base"] + d
                    cmd = [PY, os.path.abspath(__file__), "--child", arm, cell["tag"], json.dumps(cell["spec"]),
                           str(seed)]
                    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                    line = [ln for ln in p.stdout.splitlines() if ln.startswith("ROWJSON")]
                    if not line:
                        fails.append({"arm": arm, "tag": cell["tag"], "seed": seed,
                                      "err": (p.stderr or "")[-400:]})
                        continue
                    row = json.loads(line[0][len("ROWJSON"):])
                    rows.append(row)
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()

    arms = {}
    for arm in ARMS:
        arms[arm] = {}
        for cell in CELLS:
            sel = [r for r in rows if r["arm"] == arm and r["tag"] == cell["tag"] and r["rho_max"] == r["rho_max"]]
            if not sel:
                arms[arm][cell["tag"]] = {"n": 0}
                continue
            rhos = [r["rho_max"] for r in sel]
            engines = sorted({r["compute_argmax_name"] for r in sel})
            arms[arm][cell["tag"]] = {
                "n": len(sel), "rho_min": min(rhos), "rho_max": max(rhos),
                "rho_median": st.median(rhos), "rho_mean": st.mean(rhos),
                "rho_sd": st.pstdev(rhos) if len(rhos) > 1 else 0.0,
                "within_cell_spread": (max(rhos) / min(rhos)) if min(rhos) > 0 else None,
                "exceed_rate": sum(1 for r in sel if r["exceeds_1e-4"]) / len(sel),
                "distinct_compute_engines": engines,
                "compute_engine_stable": len(engines) == 1,
                "s226_rho_median": cell["s226_rho_median"],
                "rho_median_ratio_to_s226": st.median(rhos) / cell["s226_rho_median"],
                "k1_all_bit_identical": all(r["k1_a0_repeat_bit_identical"] for r in sel),
                "k2_all_deterministic": all(r["k2_anchor_deterministic"] for r in sel),
            }

    def maxW(arm):
        ws = [v.get("within_cell_spread") or 0.0 for v in arms[arm].values()]
        return max(ws) if ws else None

    WA, WB, WC = maxW("A"), maxW("B"), maxW("C")
    if WA is None or WA < BAND:
        verdict = "VOID_CONTROL_FAILED"
        why = "ARM_A did not reproduce the s226 spread (W_A=%.3f < %.2f)" % (WA or 0.0, BAND)
    elif WB < BAND and WC < BAND:
        verdict = "LAYOUT_STATE_OWNS_SPREAD"
        why = "both pre-warm and cache-clear collapse the spread"
    elif WB < BAND:
        verdict = "WARM_STATE_OWNS_SPREAD"
        why = "pre-warm collapses, cache-clear alone does not"
    elif WC < BAND:
        verdict = "ALLOCATION_ORDER_OWNS_SPREAD"
        why = "cache-clear collapses, pre-warm does not"
    else:
        verdict = "RESIDUAL_SURVIVES_CONTROLS"
        why = "neither control collapses the spread"
    n_fail = len(fails)
    summary = {
        "prereg_sha": prereg_sha, "flags": FLAGS, "draws_per_cell": DRAWS, "band": BAND,
        "fresh_process": True, "arms": ARMS, "scratch_mib": SCRATCH_MIB,
        "cells_spec": {c["tag"]: c["spec"] for c in CELLS},
        "arms_detail": arms, "W_A": WA, "W_B": WB, "W_C": WC,
        "verdict": verdict, "verdict_reason": why,
        "n_rows": len(rows), "n_fail": n_fail,
        "kill_instrument_failed": n_fail > 4,
        "fails": fails[:8],
    }
    json.dump(summary, open(SUM, "w"), indent=1)
    print("VERDICT", verdict, "W_A", WA, "W_B", WB, "W_C", WC, "rows", len(rows), "fails", n_fail)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child_main(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
    else:
        parent_main()
