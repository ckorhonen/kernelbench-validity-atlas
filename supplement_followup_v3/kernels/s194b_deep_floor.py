#!/usr/bin/env python3
"""s194b — declared POST-HOC analysis of the s194 refit (no new measurement; committed rows only).

WHY: s194's frozen clauses returned INTERCEPT_IDENTIFIED_KEEP_A via P3 on 10/15 cell-arms, but P3's
criterion is degenerate where the model fits exactly (RMS 0.0 => the 1.1x A-band collapses to a point and
A=0 is excluded by floating-point noise; defect D1). The substantive question the repair round needs is
narrower and physical: is a positive intercept admissible at all, and is one observed?

STRUCTURAL ARGUMENT (stated before the numbers are read): zeroing the weight scale removes the
multiply-accumulate terms, so the reference and the fp64 anchor then execute the same bias-only path and
sigma(0)=0 by construction. A positive fitted A is therefore curvature over a truncated ladder unless a
measured rung at or below A exists.

POST-HOC CHECKS (declared; no thresholds chosen after seeing the numbers):
  H1 FLOOR_REFUTED: for each pid whose s168 deep ladder reaches below 2^-8, compare the deepest measured
     sigma with the s194 log-space A. If deepest sigma < A, the data fall below the claimed floor => the
     floor is refuted on that pid.
  H2 DEEP_REFIT: fit the s194 M3 model to the full deep ladder (s168, 2^-12..1 for pid 25 and 95) in log
     space; report A, B, per-rung residuals and the bottom-rung prediction/measurement. This is the direct
     test of whether a floor is identified when the ladder extends three decades lower.
  H3 PROPORTIONALITY DEPTH: sigma/c across the deep ladder per pid, and the ratio spread, so the
     proportional domain is stated as a measured interval rather than a claim.

Outputs: results/s194b_deep_floor.json
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s194_log_refit as S  # noqa: E402  (guarded main)

ROOT = os.path.expanduser("~/rstation/kernelbench")
RES = os.path.join(ROOT, "lab", "results")
OUT = os.path.join(RES, "s194b_deep_floor.json")


def ladder(rows, keyfn):
    by = defaultdict(list)
    for r in rows:
        if r.get("status") != "ok" or not r.get("sigma_meas"):
            continue
        by[keyfn(r)].append(r)
    out = {}
    for k, rr in by.items():
        scales = sorted({float(x["scale"]) for x in rr})
        pts = []
        for sc in scales:
            vals = [x["sigma_meas"] for x in rr if float(x["scale"]) == sc and x["sigma_meas"] > 0]
            if vals:
                pts.append((sc, S.med(vals)))
        out[k] = pts
    return out


def main():
    out = {"script": "lab/s194b_deep_floor.py", "post_hoc": True, "no_new_measurement": True,
           "structural_argument": "zero weights => bias-only path => sigma(0)=0 by construction; a positive "
                                  "intercept is admissible only if a measured rung at or below it exists."}

    s194 = json.load(open(os.path.join(RES, "s194_log_refit.json")))
    rows168 = [json.loads(l) for l in open(os.path.join(RES, "s168_scaled_sweep.jsonl"))]
    deep = ladder(rows168, lambda r: (r["pid"], r["op"]))

    # H1/H3
    h1 = []
    for (pid, op), pts in sorted(deep.items()):
        if not pts:
            continue
        deepest = min(p[1] for p in pts)
        deepest_c = min(p[0] for p in pts if p[1] == deepest)
        cand = [c for c in s194["cells"] if c["pid"] == pid]
        A_vals = [c["M3"]["A"] for c in cand]
        A_med = float(np.median(A_vals)) if A_vals else None
        ratios = [p[1] / p[0] for p in pts]
        h1.append({"pid": pid, "op": op, "deepest_c": deepest_c, "deepest_sigma": deepest,
                   "A_median_s194": A_med, "A_over_deepest": (A_med / deepest) if (A_med and deepest) else None,
                   "floor_refuted": bool(A_med is not None and deepest < A_med),
                   "sigma_over_c_min": min(ratios), "sigma_over_c_max": max(ratios),
                   "sigma_over_c_spread": max(ratios) / min(ratios),
                   "n_rungs": len(pts), "scales": [p[0] for p in pts], "sigma": [p[1] for p in pts]})
    out["H1_H3"] = h1

    # H2 deep refit
    h2 = []
    for (pid, op), pts in sorted(deep.items()):
        if len(pts) < 5:
            continue
        c = np.array([p[0] for p in pts])
        s = np.array([p[1] for p in pts])
        p3, f3 = S.fit_two_term(c, s, "var")
        e3 = S.resid_log(f3, c, s)
        pred_b = float(f3(np.array([c.min()]))[0])
        h2.append({"pid": pid, "op": op, "n_rungs": int(len(c)), "scales": [float(x) for x in c],
                   "A": p3["A"], "B": p3["B"], "rms_all": p3["rms"], "resid": [float(x) for x in e3],
                   "A_profile": p3["A_profile"], "pred_bottom": pred_b, "meas_bottom": float(s.min()),
                   "pred_over_meas_bottom": pred_b / float(s.min())})
    out["H2_deep_refit"] = h2

    json.dump(out, open(OUT, "w"), indent=1)
    for x in h1:
        print(f"H1 pid{x['pid']} {x['op']}: deepest {x['deepest_sigma']:.3e} at c={x['deepest_c']:.2e}; "
              f"s194 A med {x['A_median_s194']:.3e}; A/deepest {x['A_over_deepest']:.2f}; "
              f"floor_refuted {x['floor_refuted']}; sig/c spread {x['sigma_over_c_spread']:.2f} over {x['n_rungs']} rungs")
    for x in h2:
        print(f"H2 pid{x['pid']} deep M3: A {x['A']:.3e} B {x['B']:.3e} rms {x['rms_all']:.3f} "
              f"pred/meas {x['pred_over_meas_bottom']:.2f} includes0 {x['A_profile']['includes_zero']}")


if __name__ == "__main__":
    main()
