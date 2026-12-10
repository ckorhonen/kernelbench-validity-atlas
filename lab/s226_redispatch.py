#!/usr/bin/env python3
"""s226 — fresh-process 16-redispatch dispatch-stability leg (GPU, GB10). LEADING UNRUN DEBT since s224/s225.

PREREG (frozen before any computation; this docstring IS the prereg, commit precedes run).

QUESTION (reflections WzWFx3QWoGyE3MAc/63, bUeHWyJ_vF2vheze, EHPgRx4FzCc9A5L7): s224 showed 23 instances over
85 census rows with a 16.8x rho span inside one dgrad instance; s225 killed depth and extent as explanations
(NOISE_INSIDE_ONE_DISPATCH, R2 0.121). Two readings survive: (A) dispatch noise — the reference is not a
well-defined object, so per-task rho is a draw property and the census magnitude column must carry a
within-instance interval; (B) structure I have not named — the draw is stable and something else owns the span.
This leg is the discriminating test on the three cells s214 found sharing ONE cutlass tf32 fprop instance
(R-C1s210, R-C0s210, R-C1ps211; s212 recorded argmax = cutlass_tensorop_s1688fprop_optimized_tf32_64x64_32x5_nhwc_align4).

DESIGN (declared): each draw runs in a FRESH PROCESS (one python interpreter per draw, no torch state carried),
because in-process repeats share the cudnn/cuBLAS handle cache and cannot separate process-level dispatch from
in-process caching. 16 draws per cell = 48 fresh processes. Seed base 4321+d (same family as s212), flags
identical to s210/s211/s212: cudnn allow_tf32=True, matmul allow_tf32=False, benchmark=False, deterministic=False.
rho defined EXACTLY as s212: max over elements of |a0 - a_fp64| / (1e-4 + 1e-4*|a_fp64|) on the same inputs,
fp64 anchor built by weight-copying the fp32 model into a double model. Engine string recorded per draw via
torch.profiler single-launch census (s212's repaired instrument), argmax name + share + margin, plus full census.

FROZEN DECISION RULE (declared before measurement; the 1.17x number is s214's cross-cell agreement bar, reused):
  Let W = max over the three cells of (max rho / min rho) within that cell across its 16 fresh-process draws.
  if W < 1.17:
      => DISPATCH_STABLE_NARROW_DRAW — fresh-process draw spread is below the cross-cell bar; reading (A)
         "dispatch noise owns the spread" is NOT supported; the s224 span needs a named structural coordinate,
         and the within-instance interval collapses to <=1.17x.
  else:
      => DISPATCH_UNSTABLE_DRAW — within-cell fresh-process spread >= 1.17x; reading (A) stands: the reference
         is run-dependent and every census rho must be quoted with its draw interval.

KILL / INSTRUMENT CLAUSES:
  KILL_INSTRUMENT_FAILED if >4 of 48 draws fail to produce a finite rho (OOM, profiler failure, subprocess error)
    => no verdict; debt carried.
  KILL_ENGINE_UNSTABLE if the argmax engine string differs across draws within any cell => the instance key is not
    even stable at symbol granularity, and the verdict is reported with that qualifier attached (not a kill of the
    main rule; a scoping condition).

Controls (declared, run and reported):
  K1 same-process bit-identical repeat of a0 within each draw (expected True: s212 established it).
  K2 fp64 anchor determinism within each draw (expected True).
  K3 seed-sensitivity: two draws at the same seed in separate processes must be bit-identical (determinism of the
    fresh-process path). One such pair per cell.
  K4 tie-out: cell medians compared to s212's recorded rho_median (7.642 / 7.098 / 6.360) — reported as a
    diagnostic, not a pass/fail (s212 used 4 in-process draws with seed_base 4321; this uses 16 fresh-process).
  K5 engine-string agreement with s212's recorded key for each cell, reported per cell.

Non-claims: 3 cells, one arch (GB10 sm_120), one flag configuration, one torch build (2.14.1+cu130); the verdict
is about DRAW STABILITY at these three shapes, not about dispatch determinism in general. Timing is not claimed;
the profiler's device-time share is used only to name the engine, not as a performance result.

Writes: results/s226_redispatch.jsonl (per-draw rows), results/s226_redispatch_summary.json (verdict + controls).
Runs on spark inside ~/kb-lab; driven by a parent process that shells out to the venv python per draw.
"""
import json, os, subprocess, sys, statistics as st

LAB = os.path.expanduser("~/kb-lab")
HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.expanduser("~/kernelbench/.venv/bin/python")
OUT = os.path.join(LAB, "results", "s226_redispatch.jsonl")
SUM = os.path.join(LAB, "results", "s226_redispatch_summary.json")
DRAWS = 16
FLAGS = {"cudnn_allow_tf32": True, "matmul_allow_tf32": False, "benchmark": False, "deterministic": False,
         "seed_base": 4321}
ATOL = 1e-4
CELLS = [
    {"tag": "R-C1s210", "K": 576, "spec": {"C_in": 64, "C_out": 64, "k": 3, "H": 32, "W": 32, "B": 8},
     "s212_rho_median": 7.641815647422537,
     "s212_key": "void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_optimized_tf32_64x64_32x5_nhwc_align4>(cutlass_tensorop_s1688fprop_optimized_tf32_64x64_32x5_nhwc_align4::Params)"},
    {"tag": "R-C0s210", "K": 288, "spec": {"C_in": 32, "C_out": 64, "k": 3, "H": 32, "W": 32, "B": 8},
     "s212_rho_median": 7.098064648579098, "s212_key": None},
    {"tag": "R-C1ps211", "K": 576, "spec": {"C_in": 64, "C_out": 32, "k": 3, "H": 16, "W": 16, "B": 4},
     "s212_rho_median": 6.3603316942466686,
     "s212_key": "void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_optimized_tf32_64x64_32x5_nhwc_align4>(cutlass_tensorop_s1688fprop_optimized_tf32_64x64_32x5_nhwc_align4::Params)"},
]
BAND = 1.17  # s214's cross-cell agreement bar, reused as the draw-spread bar


# ---------------- child: one fresh-process draw ----------------
def child_main(tag, spec_json, seed):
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
    top_name, top = ranked[0] if ranked else ("NONE", {"dev_us": 0.0})
    top_share = top["dev_us"] / total
    second = (ranked[1][1]["dev_us"] / total) if len(ranked) > 1 else 0.0
    margin = (top_share / second) if second > 0 else float("inf")
    row = {
        "tag": tag, "seed": seed, "spec": spec, "pid": os.getpid(), "n_total": n_total,
        "ref_n_over": n_over, "ref_frac_over": n_over / n_total, "rho_max": rho,
        "exceeds_1e-4": bool(rho > 1.0),
        "argmax_name": top_name, "argmax_share": top_share, "margin": margin,
        "n_names": len(ranked),
        "census": {k: {"n_launch": v["n_launch"], "share": v["dev_us"] / total} for k, v in ranked},
        "k1_a0_repeat_bit_identical": bool(torch.equal(a0, a0b)),
        "k2_anchor_deterministic": bool(torch.equal(x64, x64b)),
        "torch": torch.__version__,
    }
    print("ROWJSON" + json.dumps(row))


# ---------------- parent: one fresh process per draw ----------------
def parent_main():
    import hashlib
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    prereg_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    rows, fails = [], []
    with open(OUT, "w") as fh:
        for cell in CELLS:
            for d in range(DRAWS):
                seed = FLAGS["seed_base"] + d
                cmd = [PY, os.path.abspath(__file__), "--child", cell["tag"],
                       json.dumps(cell["spec"]), str(seed)]
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
                got = None
                for line in p.stdout.splitlines():
                    if line.startswith("ROWJSON"):
                        got = json.loads(line[len("ROWJSON"):])
                if got is None:
                    fails.append({"tag": cell["tag"], "seed": seed, "rc": p.returncode,
                                  "stderr_tail": (p.stderr or "")[-400:]})
                    continue
                got["K"] = cell["K"]
                fh.write(json.dumps(got) + "\n")
                fh.flush()
                rows.append(got)
            # K3: same-seed repeat in a second fresh process (determinism of the fresh path)
            cmd = [PY, os.path.abspath(__file__), "--child", cell["tag"], json.dumps(cell["spec"]),
                   str(FLAGS["seed_base"])]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            got = None
            for line in p.stdout.splitlines():
                if line.startswith("ROWJSON"):
                    got = json.loads(line[len("ROWJSON"):])
            base = next((r for r in rows if r["tag"] == cell["tag"] and r["seed"] == FLAGS["seed_base"]), None)
            k3 = None
            if got is not None and base is not None:
                k3 = {"same_seed_rho_delta": abs(got["rho_max"] - base["rho_max"]),
                      "same_seed_n_over_equal": got["ref_n_over"] == base["ref_n_over"],
                      "same_seed_engine_equal": got["argmax_name"] == base["argmax_name"],
                      "bit_identical_by_rho": abs(got["rho_max"] - base["rho_max"]) < 1e-12}
            cell["_k3"] = k3

    per_cell = {}
    for cell in CELLS:
        cr = [r for r in rows if r["tag"] == cell["tag"]]
        rhos = sorted(r["rho_max"] for r in cr)
        if not rhos:
            per_cell[cell["tag"]] = {"n": 0}
            continue
        engines = sorted(set(r["argmax_name"] for r in cr))
        per_cell[cell["tag"]] = {
            "K": cell["K"], "spec": cell["spec"], "n": len(cr),
            "rho_min": rhos[0], "rho_max": rhos[-1], "rho_median": rhos[len(rhos) // 2],
            "rho_mean": st.mean(rhos), "rho_sd": st.pstdev(rhos) if len(rhos) > 1 else 0.0,
            "within_cell_spread": rhos[-1] / rhos[0] if rhos[0] > 0 else float("inf"),
            "exceed_rate": sum(1 for r in cr if r["exceeds_1e-4"]) / len(cr),
            "distinct_engines": engines, "engine_stable": len(engines) == 1,
            "s212_rho_median": cell["s212_rho_median"],
            "rho_median_ratio_to_s212": rhos[len(rhos) // 2] / cell["s212_rho_median"] if cell["s212_rho_median"] else None,
            "s212_key_match": (cell["s212_key"] in engines) if cell["s212_key"] else None,
            "k1_all_bit_identical": all(r["k1_a0_repeat_bit_identical"] for r in cr),
            "k2_all_deterministic": all(r["k2_anchor_deterministic"] for r in cr),
            "k3_same_seed_repeat": cell.get("_k3"),
        }
    n_fail = len(fails)
    kill_failed = n_fail > 4
    kill_engine = any((per_cell[t].get("engine_stable") is False) for t in per_cell if per_cell[t].get("n"))
    if kill_failed:
        verdict = "KILL_INSTRUMENT_FAILED"
        W = None
    else:
        W = max((per_cell[t]["within_cell_spread"] for t in per_cell if per_cell[t].get("n")), default=None)
        verdict = "DISPATCH_STABLE_NARROW_DRAW" if (W is not None and W < BAND) else "DISPATCH_UNSTABLE_DRAW"
    summary = {
        "prereg_sha": prereg_sha, "flags": FLAGS, "draws_per_cell": DRAWS, "band": BAND,
        "fresh_process": True, "cells": per_cell, "max_within_cell_spread_W": W,
        "verdict": verdict,
        "kills": {"KILL_INSTRUMENT_FAILED": kill_failed, "KILL_ENGINE_UNSTABLE": kill_engine},
        "n_draws_ok": len(rows), "n_draws_failed": n_fail, "failures": fails,
        "non_claims": "3 cells, one arch (GB10 sm_120), one flag config, torch %s; draw stability only" %
                      (rows[0]["torch"] if rows else "?"),
    }
    json.dump(summary, open(SUM, "w"), indent=1)
    print(json.dumps({k: summary[k] for k in ("verdict", "max_within_cell_spread_W", "n_draws_ok",
                                              "n_draws_failed", "kills")}, indent=1))
    for t, v in per_cell.items():
        print(t, {k: v.get(k) for k in ("n", "rho_min", "rho_median", "rho_max", "within_cell_spread",
                                        "exceed_rate", "engine_stable", "rho_median_ratio_to_s212")})


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child_main(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        parent_main()
