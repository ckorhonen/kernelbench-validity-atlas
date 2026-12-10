#!/usr/bin/env python3
"""s222 — re-derive the 24h-E1 realization-conditioned boundary from the s221 rows with a declared,
non-peak-referenced knee rule (s221's shipped saturation heuristic is a peak-finder and is superseded).

PREREG (frozen before this script runs; committed with it):
  Object: the latency-to-bandwidth knee per realization arm R1/R2/R3 on the s221 doubling ladder
  (N 2^12..2^27, fp32, contiguous, L2-flushed, 7 reps, GB10 sm_120).
  Input: results/s221_e1_realization_boundary.jsonl (committed; no new measurement).
  Rule (declared): knee(N) = smallest N whose achieved BW is >= 0.50 * peak_bw(arm) AND whose
  achieved BW is >= 0.90 * BW(N/2) (i.e. the first rung that both reaches half-peak and carries a
  near-full ladder increment from the previous rung). Report the knee as an interval [N_prev, N].
  Secondary: spill N = first rung where BW falls below 0.75 * peak_bw after the knee.
  Kill clause (carried from s221, restated): if the knee interval is identical across R1/R2/R3,
  the realization axis is not a coordinate for elementwise work; scope stated.
  Branch: otherwise BRANCH_REALIZATION_IS_A_COORDINATE_FOR_ELEMENTWISE with the knee interval as the
  measured boundary. Non-claims: one draw per cell, one arch, no clock lock; intervals are ladder
  resolution, not bisected.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SRC = os.path.join(RES, "s221_e1_realization_boundary.jsonl")
OUT = os.path.join(RES, "s222_knee_analysis.json")
KNEE_FRAC = 0.50
STEP_FRAC = 0.90
SPILL_FRAC = 0.75


def main():
    rows = [json.loads(l) for l in open(SRC)]
    by = {}
    for r in rows:
        if "bw_gbs" in r:
            by.setdefault(r["arm"], []).append(r)
    out = {"rule": {"knee_frac_of_peak": KNEE_FRAC, "step_frac": STEP_FRAC, "spill_frac": SPILL_FRAC},
           "source": "results/s221_e1_realization_boundary.jsonl", "arms": {}}
    for arm, pts in by.items():
        pts.sort(key=lambda p: p["n"])
        peak = max(p["bw_gbs"] for p in pts)
        knee = None
        for i in range(1, len(pts)):
            n, bw = pts[i]["n"], pts[i]["bw_gbs"]
            prev_bw = pts[i - 1]["bw_gbs"]
            if bw >= KNEE_FRAC * peak and bw >= STEP_FRAC * prev_bw:
                knee = (pts[i - 1]["n"], n, prev_bw, bw)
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
    k = {a: v["knee_interval"] for a, v in out["arms"].items()}
    distinct = len({tuple(x) if x else None for x in k.values()})
    out["distinct_knee_intervals"] = distinct
    out["kill_fired"] = distinct == 1
    out["branch"] = ("SCOPE_SHAPE_ONLY" if out["kill_fired"]
                     else "BRANCH_REALIZATION_IS_A_COORDINATE_FOR_ELEMENTWISE")
    # peak ratios are descriptive only (s221 already reported them)
    peaks = [v["peak_bw_gbs"] for v in out["arms"].values()]
    out["peak_ratio_max_min"] = round(max(peaks) / min(peaks), 3)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
