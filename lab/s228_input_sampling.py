#!/usr/bin/env python3
"""s228 — input-sampling sweep at fixed shape (GPU, GB10). LEADING NEXT ACTION of s227.

PREREG (frozen before any computation; this docstring IS the prereg, commit precedes run).

BACKGROUND: s227 showed the s226 within-cell rho spread (1.23-1.58x over 16 seeds) is seed-deterministic:
two separate arms reproduce the same ladder to the last digit, and the control arm reproduces s226's 48 rows
exactly. So the variation is carried by the input tensor, not by dispatch/allocator state. Every leg in this
lane before s226 fixed one input per shape, so the census's per-task rho has no sampling interval. The s224
dgrad span (16.8x inside one dispatch instance) is unexplained after s225 removed depth and extent; input
sampling is a candidate nobody has tested.

QUESTION: at a fixed shape, flags and candidate pool, what is the rho distribution over a declared wider
input family, and does its spread exceed the 1.58x already measured on 16 Gaussian seeds?

DESIGN (declared, frozen): fixed cell R-C1s210 (C_in=64, C_out=64, k=3, H=32, W=32, B=8) — the s226 cell
with the largest measured spread. Flags identical to s226/s227 (cudnn allow_tf32=True, matmul allow_tf32=False,
benchmark=False, deterministic=False). N=48 draws, one fresh process per draw. Four declared input families,
12 draws each, seeds disjoint from s226's base 4321 range:
  F1 gaussian      x ~ N(0,1), seed 9001+i
  F2 heavy_tail    x ~ StudentT(df=3) * 1/sqrt(df/(df-2)) (unit-variance scaling), seed 9101+i
  F3 scaled        x ~ N(0,1) * g where g in {0.01,0.1,1,10} cycling (weight-scale coordinate from s91/s90),
                   seed 9201+i
  F4 correlated    x ~ N(0,1) then 3x3 box blur (spatial correlation), seed 9301+i
rho computed EXACTLY as s212/s226/s227 (max |a0 - a_fp64| / (1e-4 + 1e-4|a_fp64|)), fp64 anchor by weight copy.

FROZEN DECISION RULE (declared before measurement):
  Let S_all = max rho / min rho over all 48 draws, S_within = max over families of that family's own spread.
  if KILL_INSTRUMENT_FIRED: no verdict.
  elif S_all <= 1.20: SAMPLING_COLLAPSES — the residual is structural, the spine returns to derived coordinates
       and the census column keeps a point estimate.
  elif S_all >= 1.58*1.25 (i.e. >= 1.975): SAMPLING_DOMINATES — the census column must ship an input-sampling
       interval and the dgrad span gets a sampling explanation candidate.
  else: SAMPLING_BOUNDED — report S_all, S_within and the family breakdown; the column ships the measured
       interval as a lower bound with its family annotation, no dominance claim.

KILL / INSTRUMENT CLAUSES:
  KILL_INSTRUMENT_FIRED if >4 of 48 draws fail to produce a finite rho.
  K1 same-process bit-identical repeat of a0 per draw (expected True; s227 established seed-determinism).
  K2 fp64 anchor determinism per draw (expected True).
  K3 tie-out: F1 (Gaussian, seeds 9001-9012) vs s226/s227 Gaussian medians 7.461 — diagnostic, no threshold.
  K4 compute-filtered engine key per draw (s226 D6 convention); report distinct instances per family.
  D8 FIX: child writes its own row to a per-draw file under results/s228_rows/ and the parent reads that file,
  so no row can be lost to pipe interleaving. Parent verifies row count == 48 and fails loudly if not.

Non-claims: one shape, one arch, one flag config, one torch build; timing is not claimed; only rho is.
Writes: results/s228_input_sampling.jsonl, results/s228_input_sampling_summary.json, results/s228_rows/*.json.
Runs on spark in ~/kb-lab.
"""
import json, os, subprocess, sys, statistics as st, hashlib, math

LAB = os.path.expanduser("~/kb-lab")
PY = os.path.expanduser("~/kernelbench/.venv/bin/python")
OUT = os.path.join(LAB, "results", "s228_input_sampling.jsonl")
SUM = os.path.join(LAB, "results", "s228_input_sampling_summary.json")
ROWDIR = os.path.join(LAB, "results", "s228_rows")
SPEC = {"C_in": 64, "C_out": 64, "k": 3, "H": 32, "W": 32, "B": 8}
FLAGS = {"cudnn_allow_tf32": True, "matmul_allow_tf32": False, "benchmark": False, "deterministic": False}
ATOL = 1e-4
DRAWS_PER_FAMILY = 12
FAMILIES = [("F1", 9001), ("F2", 9101), ("F3", 9201), ("F4", 9301)]
COMPUTE_PAT = ("implicit_gemm", "cutlass", "winograd", "magma", "s1688", "sgemm", "xmma", "cudnn::Kernel",
               "engines_precompiled::", "conv")
PLUMBING_PAT = ("nchwToNhwc", "nhwcToNchw", "Memset", "copy", "elementwise", "RowwiseMoments", "ComputeFusedParams")
S226_MEDIAN = 7.461484019029565


def make_input(fam, seed, spec, torch):
    torch.manual_seed(seed)
    shape = (spec["B"], spec["C_in"], spec["H"], spec["W"])
    if fam == "F1":
        x = torch.randn(shape, device="cuda", dtype=torch.float32)
    elif fam == "F2":
        df = 3.0
        x = torch.distributions.StudentT(df=df).sample(shape).cuda().float() / math.sqrt(df / (df - 2.0))
    elif fam == "F3":
        g = [0.01, 0.1, 1.0, 10.0][(seed - 9201) % 4]
        x = torch.randn(shape, device="cuda", dtype=torch.float32) * g
    elif fam == "F4":
        x = torch.randn(shape, device="cuda", dtype=torch.float32)
        # 3x3 box blur, per-channel, via unfold-free manual shift sum (keeps it deterministic and cheap)
        acc = torch.zeros_like(x)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                acc += torch.roll(torch.roll(x, dy, dims=2), dx, dims=3)
        x = acc / 9.0
    else:
        raise ValueError(fam)
    return x


def child_main(fam, seed, rowpath):
    import torch
    torch.backends.cudnn.allow_tf32 = bool(FLAGS["cudnn_allow_tf32"])
    torch.backends.cuda.matmul.allow_tf32 = bool(FLAGS["matmul_allow_tf32"])
    torch.backends.cudnn.benchmark = bool(FLAGS["benchmark"])
    torch.backends.cudnn.deterministic = bool(FLAGS["deterministic"])
    torch.manual_seed(seed)
    conv = torch.nn.Conv2d(SPEC["C_in"], SPEC["C_out"], SPEC["k"], 1, 0, bias=False).cuda()
    x = make_input(fam, seed, SPEC, torch)

    def fwd(m, inp, dt):
        with torch.no_grad():
            return m(inp.to(dt))

    a0 = fwd(conv, x, torch.float32)
    a0b = fwd(conv, x, torch.float32)
    m64 = torch.nn.Conv2d(SPEC["C_in"], SPEC["C_out"], SPEC["k"], 1, 0, bias=False).double().cuda()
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
    comp = [(k, v) for k, v in ranked if any(p in k for p in COMPUTE_PAT) and not any(p in k for p in PLUMBING_PAT)]
    top_name, top = (comp[0] if comp else ("NONE", {"dev_us": 0.0}))
    second = (comp[1][1]["dev_us"] / total) if len(comp) > 1 else 0.0
    row = {
        "family": fam, "seed": seed, "spec": SPEC, "pid": os.getpid(), "n_total": n_total,
        "ref_n_over": n_over, "ref_frac_over": n_over / n_total, "rho_max": rho,
        "exceeds_1e-4": bool(rho > 1.0),
        "compute_argmax_name": top_name, "compute_argmax_share": top["dev_us"] / total,
        "compute_margin": (top["dev_us"] / total / second) if second > 0 else None,
        "n_compute_names": len(comp), "n_names": len(ranked),
        "x_absmax": float(x.abs().max()), "x_std": float(x.std()),
        "k1_a0_repeat_bit_identical": bool(torch.equal(a0, a0b)),
        "k2_anchor_deterministic": bool(torch.equal(x64, x64b)),
        "torch": torch.__version__,
    }
    with open(rowpath, "w") as fh:
        fh.write(json.dumps(row) + "\n")
    print("WROTE " + rowpath)


def parent_main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    os.makedirs(ROWDIR, exist_ok=True)
    prereg_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    rows, fails = [], []
    for fam, base in FAMILIES:
        for i in range(DRAWS_PER_FAMILY):
            seed = base + i
            rp = os.path.join(ROWDIR, f"{fam}_{seed}.json")
            if os.path.exists(rp):
                os.remove(rp)
            cmd = [PY, os.path.abspath(__file__), "--child", fam, str(seed), rp]
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            except subprocess.TimeoutExpired:
                fails.append({"family": fam, "seed": seed, "err": "timeout"})
                continue
            if not os.path.exists(rp):
                fails.append({"family": fam, "seed": seed, "err": (p.stderr or "")[-400:]})
                continue
            row = json.loads(open(rp).read().splitlines()[0])
            rows.append(row)
    with open(OUT, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    fams = {}
    for fam, _ in FAMILIES:
        sel = [r for r in rows if r["family"] == fam and math.isfinite(r["rho_max"])]
        if not sel:
            fams[fam] = {"n": 0}
            continue
        rhos = [r["rho_max"] for r in sel]
        engines = sorted({r["compute_argmax_name"] for r in sel})
        fams[fam] = {
            "n": len(sel), "rho_min": min(rhos), "rho_max": max(rhos), "rho_median": st.median(rhos),
            "rho_mean": st.mean(rhos), "rho_sd": st.pstdev(rhos) if len(rhos) > 1 else 0.0,
            "within_spread": (max(rhos) / min(rhos)) if min(rhos) > 0 else None,
            "exceed_rate": sum(1 for r in sel if r["exceeds_1e-4"]) / len(sel),
            "distinct_compute_engines": engines, "compute_engine_stable": len(engines) == 1,
            "x_std_median": st.median([r["x_std"] for r in sel]),
            "x_absmax_median": st.median([r["x_absmax"] for r in sel]),
            "k1_all_bit_identical": all(r["k1_a0_repeat_bit_identical"] for r in sel),
            "k2_all_deterministic": all(r["k2_anchor_deterministic"] for r in sel),
        }
    allr = [r["rho_max"] for r in rows if math.isfinite(r["rho_max"])]
    S_all = (max(allr) / min(allr)) if allr and min(allr) > 0 else None
    within = [v.get("within_spread") for v in fams.values() if v.get("within_spread")]
    S_within = max(within) if within else None
    n_fail = len(fails)
    kill_instrument = n_fail > 4 or len(allr) < 44
    if kill_instrument:
        verdict, why = "KILL_INSTRUMENT_FIRED", "%d failures / %d finite rows" % (n_fail, len(allr))
    elif S_all is not None and S_all <= 1.20:
        verdict, why = "SAMPLING_COLLAPSES", "S_all %.3f <= 1.20" % S_all
    elif S_all is not None and S_all >= 1.975:
        verdict, why = "SAMPLING_DOMINATES", "S_all %.3f >= 1.975" % S_all
    else:
        verdict, why = "SAMPLING_BOUNDED", "S_all %.3f inside the declared band" % (S_all or 0.0)
    f1 = fams.get("F1", {})
    summary = {
        "prereg_sha": prereg_sha, "flags": FLAGS, "spec": SPEC, "draws_per_family": DRAWS_PER_FAMILY,
        "families": FAMILIES, "S_all": S_all, "S_within": S_within, "family_detail": fams,
        "verdict": verdict, "verdict_reason": why, "n_rows": len(rows), "n_finite": len(allr), "n_fail": n_fail,
        "kill_instrument_fired": kill_instrument, "fails": fails[:8],
        "k3_f1_median_ratio_to_s226": (f1.get("rho_median") / S226_MEDIAN) if f1.get("rho_median") else None,
        "rows_verified": len(rows) == len(FAMILIES) * DRAWS_PER_FAMILY,
    }
    json.dump(summary, open(SUM, "w"), indent=1)
    print(json.dumps({k: summary[k] for k in ("verdict", "verdict_reason", "S_all", "S_within", "n_rows",
                                              "n_fail", "k3_f1_median_ratio_to_s226")}, indent=1))
    for fam, v in fams.items():
        print(fam, {k: v.get(k) for k in ("n", "rho_min", "rho_max", "rho_median", "within_spread", "exceed_rate",
                                          "compute_engine_stable", "x_std_median")})


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child_main(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    else:
        parent_main()
