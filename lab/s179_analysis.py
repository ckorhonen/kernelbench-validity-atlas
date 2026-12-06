#!/usr/bin/env python
"""s179_analysis.py — recompute every s179 number from the row file (no new measurement, CPU only).

Declared post-hoc analysis of s179 (prereg = s179 docstring, commit 6b4177a; mechanical fixes 0ec9fc6
after 8 T1 rows, v0 kept at results/s179_v0_draw_inheritance.jsonl). Reads results/s179_draw_inheritance.jsonl
and prints the per-task aggregates the prose and the diary cite, so each figure is recomputed rather than
transcribed. No thresholds are introduced here; the frozen clauses live in s179's summary.
"""
import json
import os
import statistics as st

LAB = os.path.expanduser("~/kb-lab")
ROWS = os.path.join(LAB, "results", "s179_draw_inheritance.jsonl")
OUT = os.path.join(LAB, "results", "s179_analysis.json")


def q(vals, p):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    k = min(len(vals) - 1, int(p * (len(vals) - 1) + 0.5))
    return vals[k]


def main():
    rows = [json.loads(l) for l in open(ROWS)]
    out = {"n_rows": len(rows), "tasks": {}}
    for tag in ("T1", "T3"):
        rs = [r for r in rows if r["task"] == tag]
        if not rs:
            continue
        ex = [r for r in rs if r["ref_exceeds_1e-4"]]
        ref_frac = [r["arms"]["A0"]["1e-4"]["n_ref_over"] / r["n_total"] for r in rs]
        a2 = [r["arms"]["A2"] for r in rs]
        a4 = [r["arms"]["A4"] for r in rs]
        a3 = [r["arms"]["A3"] for r in rs]
        a3_present = [r for r in a3 if not r.get("missing")]
        out["tasks"][tag] = {
            "problem_id": rs[0]["problem_id"], "name": rs[0]["name"], "n_draws": len(rs),
            "n_ref_exceed": len(ex),
            "ref_frac_over_1e-4": {"median": st.median(ref_frac), "min": min(ref_frac), "max": max(ref_frac)},
            "ref_rho_max": {"median": st.median([r["arms"]["A0"]["1e-4"]["rho_max"] for r in rs]),
                            "min": min(r["arms"]["A0"]["1e-4"]["rho_max"] for r in rs),
                            "max": max(r["arms"]["A0"]["1e-4"]["rho_max"] for r in rs)},
            "a2": {"alpha_median": st.median([a["alpha"] for a in a2]),
                   "alpha_max": max(a["alpha"] for a in a2),
                   "n_fail_1e-4": sum(1 for a in a2 if a["1e-4"]["verdict"] == "fail"),
                   "frac_over_median": st.median([a["1e-4"]["frac_over"] for a in a2]),
                   "overlap_min": min((a["1e-4"]["tail_overlap"] or 0) for a in a2),
                   "n_pass_1e-2": sum(1 for a in a2 if a["1e-2"]["verdict"] == "pass"),
                   "frac_1e-2_max": max(a["1e-2"]["frac_over"] for a in a2)},
            "a4": {"alpha_median": st.median([a["alpha"] for a in a4]),
                   "alpha_min": min(a["alpha"] for a in a4), "alpha_max": max(a["alpha"] for a in a4),
                   "n_alpha_le_0.5": sum(1 for a in a4 if a["alpha"] <= 0.5),
                   "n_fail_1e-4": sum(1 for a in a4 if a["1e-4"]["verdict"] == "fail"),
                   "frac_over_median": st.median([a["1e-4"]["frac_over"] for a in a4]),
                   "overlap_median": st.median([(a["1e-4"]["tail_overlap"] or 0) for a in a4]),
                   "n_pass_1e-2": sum(1 for a in a4 if a["1e-2"]["verdict"] == "pass")},
            "a3": {"n_present": len(a3_present),
                   "alpha_median": st.median([a["alpha"] for a in a3_present]) if a3_present else None,
                   "n_fail_1e-4": sum(1 for a in a3_present if a["1e-4"]["verdict"] == "fail"),
                   "n_pass_1e-2": sum(1 for a in a3_present if a["1e-2"]["verdict"] == "pass")},
            "engines_A0": sorted({e for r in rs for e in r["engine_A0"]}),
            "engines_A4": sorted({e for r in rs for e in r["engine_A4"]}),
            "controls": {"repeat_identical": sum(1 for r in rs if r["k1_a0_repeat_bit_identical"]),
                         "anchor_paths": sorted({r["anchor_path"] for r in rs}),
                         "anchor_self_check_max": max((r["anchor_self_check"] or 0) for r in rs)},
        }
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
