#!/usr/bin/env python3
"""s221 — 24h-E1 elementwise triad latency-to-bandwidth edge, realization-conditioned.

Prereg: lab/s221_prereg.md (frozen pre-run). Realization axis R1 default / R2 tf32-off / R3 fp64-anchor.
Shape lattice: doubling N; measure achieved BW with L2 flush + interleaved repeats.
Monotonicity first; bisect the saturation N per arm; kill if identical across arms.
"""
import json, os, sys, time, math

def _kb_res_dir(here):
    """Resolve the artifact directory: lab/results in the repo, ../results when run from the
    supplement package's kernels/ directory. Frozen packaging convention (#55)."""
    for cand in (os.path.join(here, "results"), os.path.join(os.path.dirname(here), "results")):
        if os.path.isdir(cand):
            return cand
    return os.path.join(here, "results")


HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(_kb_res_dir(HERE), "s221_e1_realization_boundary.jsonl")
AN = os.path.join(_kb_res_dir(HERE), "s221_analysis.json")

import torch

REPS = 7
WARM = 3
L2_BYTES = 48 * 1024 * 1024  # flush buffer > L2 (GB10 L2 24MB measured earlier)
N_LADDER = [1 << k for k in range(12, 28)]


def flush():
    buf = torch.empty(L2_BYTES // 4, dtype=torch.float32, device="cuda")
    buf.zero_()
    torch.cuda.synchronize()


def triad(n, arm):
    a = torch.randn(n, device="cuda", dtype=torch.float32)
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    b = torch.randn(n, device="cuda", dtype=torch.float32)
    y = torch.randn(n, device="cuda", dtype=torch.float32)
    if arm == "R3":
        a64, x64, b64, y64 = (t.double() for t in (a, x, b, y))
        fn = lambda: (a64 * x64 + b64 * y64).float()
    else:
        fn = lambda: a * x + b * y
    return fn


def time_arm(n, arm, tf32_off):
    fn = triad(n, arm)
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = not tf32_off
    try:
        for _ in range(WARM):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(REPS):
            flush()
            ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
            ev0.record()
            fn()
            ev1.record()
            torch.cuda.synchronize()
            ts.append(ev0.elapsed_time(ev1))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    ts.sort()
    med = ts[len(ts) // 2]
    spread = (ts[-1] - ts[0]) / med if med > 0 else 0.0
    # bytes actually moved: fp32 arms read 4 arrays and write 1 (5*n*4); fp64 reads 4 doubles and writes fp32
    bytes_moved = 4 * n * 8 + n * 4 if arm == "R3" else 5 * n * 4
    bw = bytes_moved / (med * 1e-3) / 1e9
    return {"n": n, "arm": arm, "median_ms": med, "min_ms": ts[0], "max_ms": ts[-1],
            "spread_rel": spread, "bw_gbs": bw, "bytes_moved": bytes_moved, "reps": REPS}


def main():
    if not torch.cuda.is_available():
        print("no cuda", file=sys.stderr); sys.exit(1)
    print(torch.cuda.get_device_name(0), torch.__version__, flush=True)
    rows = []
    t0 = time.time()
    for n in N_LADDER:
        for arm, tf32_off in (("R1", False), ("R2", True), ("R3", False)):
            try:
                r = time_arm(n, arm, tf32_off)
            except RuntimeError as e:
                r = {"n": n, "arm": arm, "status": f"ERR {e}"}
            rows.append(r)
            print(json.dumps(r), flush=True)
        if time.time() - t0 > 2400:
            print("time cap hit", flush=True); break
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # analysis: monotonicity per arm, saturation N, kill evaluation
    by = {}
    for r in rows:
        if "bw_gbs" in r:
            by.setdefault(r["arm"], []).append((r["n"], r["bw_gbs"], r["spread_rel"]))
    analysis = {"arms": {}, "kill_fired": None}
    for arm, pts in by.items():
        pts.sort()
        diffs = [pts[i + 1][1] - pts[i][1] for i in range(len(pts) - 1)]
        nonmono = sum(1 for d in diffs if d < 0)
        peak = max(pts, key=lambda p: p[1])
        # saturation N: smallest n within 5% of peak
        sat = None
        for n, bw, _ in pts:
            if bw >= 0.95 * peak[1]:
                sat = n; break
        analysis["arms"][arm] = {"peak_bw": peak[1], "peak_n": peak[0], "saturation_n": sat,
                                 "nonmonotone_steps": nonmono, "points": len(pts),
                                 "max_spread": max(p[2] for p in pts)}
    sats = [analysis["arms"][a]["saturation_n"] for a in analysis["arms"]]
    if all(s is not None for s in sats) and max(sats) / max(1, min(sats)) <= 1.0:
        analysis["kill_fired"] = True
    elif all(s is not None for s in sats):
        analysis["kill_fired"] = max(sats) / min(sats) <= 1.05
    analysis["saturation_ratio"] = (max(sats) / min(sats)) if all(s for s in sats) else None
    with open(AN, "w") as f:
        json.dump(analysis, f, indent=1)
    print(json.dumps(analysis, indent=1), flush=True)


if __name__ == "__main__":
    main()
