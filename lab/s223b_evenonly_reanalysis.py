#!/usr/bin/env python3
"""s223b — sensitivity re-derivation of the s223 family-2 knee restricted to even-k rungs (square shapes only),
from committed rows only (no new measurement). Recorded because the s223 odd-k construction concatenated a
square and a half-size remainder row, so odd rungs are two differently-shaped copies, not one rung of one shape.

Conventions frozen pre-run: same coded rule as s222/s223 (0.50*peak + 0.90*prev step), interval = [prev, rung],
peak recomputed over the restricted ladder. This is a DEFECT-SENSITIVITY check, not a replacement verdict.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SRC = os.path.join(RES, "s223_family2_boundary.jsonl")
OUT = os.path.join(RES, "s223b_evenonly_analysis.json")
KNEE_FRAC, STEP_FRAC = 0.50, 0.90


def knee(pts):
    peak = max(p[1] for p in pts)
    for i in range(1, len(pts)):
        if pts[i][1] >= KNEE_FRAC * peak and pts[i][1] >= STEP_FRAC * pts[i - 1][1]:
            return {"interval": [pts[i - 1][0], pts[i][0]], "peak_bw_gbs": round(peak, 1),
                    "bw_before_after": [round(pts[i - 1][1], 1), round(pts[i][1], 1)]}
    return {"interval": None, "peak_bw_gbs": round(peak, 1)}


def main():
    rows = [json.loads(l) for l in open(SRC)]
    out = {"source": "results/s223_family2_boundary.jsonl", "rule": {"knee_frac_of_peak": KNEE_FRAC,
           "step_frac": STEP_FRAC}, "defect": "odd-k rungs concatenate a square with a half-size remainder row",
           "arms": {}}
    for arm in ("R1", "R2", "R3"):
        allp = sorted((r["n"], r["bw_gbs"]) for r in rows if r["arm"] == arm and r.get("correct"))
        even = sorted((r["n"], r["bw_gbs"]) for r in rows if r["arm"] == arm and r.get("correct") and r["k"] % 2 == 0)
        a, e = knee(allp), knee(even)
        out["arms"][arm] = {"all_rungs": a, "even_k_only": e,
                            "knee_moved": a["interval"] != e["interval"]}
    # family-1 overlap under the even-only reading
    f1 = {"R1": [65536, 131072], "R2": [65536, 131072], "R3": [32768, 65536]}
    ov = {}
    for arm, v in out["arms"].items():
        iv = v["even_k_only"]["interval"]
        ref = f1[arm]
        ov[arm] = None if not iv else not (iv[1] < ref[0] or ref[1] < iv[0])
    out["overlap_with_family1_evenonly"] = ov
    out["overlap_count_evenonly"] = sum(1 for v in ov.values() if v)
    out["verdict_under_evenonly"] = (
        "BRANCH_KNEE_IS_FAMILY_LEVEL" if out["overlap_count_evenonly"] >= 2 else
        "BRANCH_KNEE_IS_KERNEL_SPECIFIC" if out["overlap_count_evenonly"] == 1 else
        "BRANCH_KNEE_NOT_A_FAMILY_SURFACE")
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
