#!/usr/bin/env python3
"""s223 — second shape family for the elementwise realization knee (family 2: strided transpose-copy).

PREREG: lab/s223_prereg.md, committed BEFORE this script runs. The rule, ladder, arms, kill clause and branch
are frozen there; this docstring only restates the coded rule so the artifact is self-describing.

Coded rule (same as s222): knee = smallest rung with BW >= 0.50*peak AND BW >= 0.90*BW(prev); interval [prev, rung].
Spill = first post-knee rung below 0.75*peak.
"""
import json, os, sys, time

def _kb_res_dir(here):
    """Artifact dir: lab/results in the repo, ../results inside the supplement package (convention #55)."""
    for cand in (os.path.join(here, "results"), os.path.join(os.path.dirname(here), "results")):
        if os.path.isdir(cand):
            return cand
    return os.path.join(here, "results")

HERE = os.path.dirname(os.path.abspath(__file__))
RES = _kb_res_dir(HERE)
OUT = os.path.join(RES, "s223_family2_boundary.jsonl")
AN = os.path.join(RES, "s223_knee_analysis.json")

import torch

REPS = 7
WARM = 3
L2_BYTES = 48 * 1024 * 1024
KS = list(range(12, 28))
KNEE_FRAC, STEP_FRAC, SPILL_FRAC = 0.50, 0.90, 0.75
T0_CAP_S = 2100


def shape_for_k(k):
    """n = 2^k exactly. S = 2^(k//2), plus a remainder row when k is odd (recorded, not hidden)."""
    s = 1 << (k // 2)
    rem = (1 << k) - s * s
    return s, rem


def flush():
    buf = torch.empty(L2_BYTES // 4, dtype=torch.float32, device="cuda")
    buf.zero_()
    torch.cuda.synchronize()


def build(k, arm):
    s, rem = shape_for_k(k)
    x = torch.randn(s, s, device="cuda", dtype=torch.float32)
    tail = None
    if rem:
        tail = torch.randn(rem, device="cuda", dtype=torch.float32)
    if arm == "R3":
        x64 = x.double()
        t64 = tail.double() if tail is not None else None
        fn = lambda: (x64.t().contiguous().float(), (t64.contiguous().float() if t64 is not None else None))
    else:
        fn = lambda: (x.t().contiguous(), (tail.contiguous() if tail is not None else None))
    return fn, x, tail, s, rem


def correctness(fn, x, tail, arm):
    y, ytail = fn()
    if arm == "R3":
        ref = x.t().contiguous().double().float()
        ok = bool(torch.equal(y, ref))
        err = float((y.double() - ref.double()).abs().max().item()) if y.numel() else 0.0
        return ok, err
    ref = x.t().contiguous()
    ok = bool(torch.equal(y, ref))
    err = 0.0 if ok else float((y - ref).abs().max().item())
    return ok, err


def time_arm(k, arm, tf32_off):
    fn, x, tail, s, rem = build(k, arm)
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = not tf32_off
    try:
        ok, err = correctness(fn, x, tail, arm)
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
    n = 1 << k
    bytes_moved = 2 * n * 8 if arm == "R3" else 2 * n * 4
    bw = bytes_moved / (med * 1e-3) / 1e9
    row = {"n": n, "k": k, "arm": arm, "median_ms": med, "min_ms": ts[0], "max_ms": ts[-1],
           "spread_rel": spread, "bw_gbs": bw, "bytes_moved": bytes_moved, "reps": REPS,
           "shape_S": s, "rem": rem, "correct": ok, "max_abs_err": err, "engine": "aten_copy"}
    del x, tail
    return row


def analyze(rows):
    by = {}
    for r in rows:
        if "bw_gbs" in r and r.get("correct"):
            by.setdefault(r["arm"], []).append(r)
    out = {"rule": {"knee_frac_of_peak": KNEE_FRAC, "step_frac": STEP_FRAC, "spill_frac": SPILL_FRAC},
           "family": "F2_strided_transpose_copy", "arms": {}}
    for arm, pts in by.items():
        pts.sort(key=lambda p: p["n"])
        peak = max(p["bw_gbs"] for p in pts)
        knee = None
        for i in range(1, len(pts)):
            bw, prev_bw = pts[i]["bw_gbs"], pts[i - 1]["bw_gbs"]
            if bw >= KNEE_FRAC * peak and bw >= STEP_FRAC * prev_bw:
                knee = (pts[i - 1]["n"], pts[i]["n"], prev_bw, bw)
                break
        spill = None
        if knee:
            for p in pts:
                if p["n"] > knee[1] and p["bw_gbs"] < SPILL_FRAC * peak:
                    spill = p["n"]
                    break
        out["arms"][arm] = {
            "peak_bw_gbs": round(peak, 1),
            "knee_interval": [knee[0], knee[1]] if knee else None,
            "knee_bw_before_after": [round(knee[2], 1), round(knee[3], 1)] if knee else None,
            "spill_n": spill,
            "max_spread_rel": round(max(p["spread_rel"] for p in pts), 3),
            "n_points": len(pts),
        }
    return out


F1_REF = {"R1": [65536, 131072], "R2": [65536, 131072], "R3": [32768, 65536]}


def compare(out):
    k2 = {a: v["knee_interval"] for a, v in out["arms"].items()}
    distinct = len({tuple(x) if x else None for x in k2.values()})
    out["distinct_knee_intervals"] = distinct
    out["kill_a_fired"] = distinct == 1
    overlap = {}
    for a, iv in k2.items():
        ref = F1_REF.get(a)
        if iv and ref:
            overlap[a] = not (iv[1] < ref[0] or ref[1] < iv[0])
        else:
            overlap[a] = None
    out["family1_reference_intervals"] = F1_REF
    out["overlap_with_family1"] = overlap
    n_ov = sum(1 for v in overlap.values() if v)
    out["kill_b_fired"] = n_ov == 0
    if out["kill_a_fired"]:
        out["branch"] = "SCOPE_FAMILY2_REALIZATION_INSENSITIVE_COPY"
    elif out["kill_b_fired"]:
        out["branch"] = "BRANCH_KNEE_NOT_A_FAMILY_SURFACE"
    elif n_ov >= 2:
        out["branch"] = "BRANCH_KNEE_IS_FAMILY_LEVEL"
    else:
        out["branch"] = "BRANCH_KNEE_IS_KERNEL_SPECIFIC"
    peaks = [v["peak_bw_gbs"] for v in out["arms"].values()]
    out["peak_ratio_max_min"] = round(max(peaks) / min(peaks), 3) if peaks else None
    return out


def main():
    if not torch.cuda.is_available():
        print("no cuda", file=sys.stderr)
        sys.exit(1)
    print(torch.cuda.get_device_name(0), torch.__version__, flush=True)
    rows, t0 = [], time.time()
    for k in KS:
        for arm, tf32_off in (("R1", False), ("R2", True), ("R3", False)):
            try:
                r = time_arm(k, arm, tf32_off)
            except RuntimeError as e:
                r = {"n": 1 << k, "k": k, "arm": arm, "status": f"ERR {e}", "correct": False}
            rows.append(r)
            print(json.dumps(r), flush=True)
        if time.time() - t0 > T0_CAP_S:
            print("time cap hit", flush=True)
            break
    os.makedirs(RES, exist_ok=True)
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    out = compare(analyze(rows))
    out["source"] = "results/s223_family2_boundary.jsonl"
    out["prereg"] = "lab/s223_prereg.md"
    with open(AN, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
