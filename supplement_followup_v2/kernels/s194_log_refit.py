#!/usr/bin/env python3
"""s194 — log-space refit of the reference error ladder: is the intercept identified?

PREREG (frozen before computation; this file is committed before the run).

WHY: the follow-up paper's profile is sigma^2 = A^2 + (B c)^2 with A a claimed floor. s192 V3 showed the
objective weights the saturated top of the ladder (sigma^2 on c^2), that 10 of 15 cell/arm fits over-predict
the smallest rung by >2x (9.13x / 3.54x / 22.89x), and that the fitted A is therefore not an observed floor.
This leg asks the question directly in the units the claim lives in: fit the same ladders in LOG space
(relative residuals), report per-rung residuals, and test whether A is identified by the data or is an
extrapolation from the saturated rungs.

POPULATION (committed records only, no new measurement):
  primary  results/s186_weight_condition.jsonl — 15 (cell,arm) ladders x 5 rungs (c=1,2^-2,2^-4,2^-6,2^-8),
           medians over the recorded draws per (cell,arm,scale); 5 cells = conv L2/25, conv L2/32,
           gemm L2/40, gemm L2/95, conv_transpose L2/77; arms w1/w025/wr.
  secondary results/s168_scaled_sweep.jsonl — 3 pids (25,95,32), single fixed-weight arm, rungs down to
           2^-10/2^-12; used only for the deep-rung proportionality slope.

MODELS, all fitted by least squares on log(sigma) residuals (relative error, the paper's own units):
  M0 PROPORTIONAL   sigma = k c with slope fixed at 1 (k = geometric mean of sigma/c).
  M1 POWER          sigma = k c^p with p free (descriptive; not a claim).
  M3 PAPER          sigma = sqrt(A^2 + (B c)^2), A>=0, B>=0 (the paper's two-term profile).
  M2 AFFINE         sigma = A + B c, A>=0, B>=0 (declared secondary, plain affine alternative).
Nonlinear fits: A swept on a log grid including exactly 0; for each A the best B is found by golden-section
search on log B over a wide bracket; the reported fit is the grid optimum refined locally. No thresholds are
chosen after seeing the numbers.

FROZEN CLAUSES (mechanical):
  P1 PROPORTIONAL_SUB_LADDER: M0 residual RMS over the three bottom rungs (2^-8,2^-6,2^-4) <= 0.005 (ten times
     the median recorded sigma_cv) on >=12 of 15 cell-arms.
  P2 INTERCEPT_UNIDENTIFIED: on >=12 of 15 cell-arms, EITHER the A-profile interval (all A whose full-ladder
     RMS is within 1.1x of the best) includes A=0, OR the fitted M3 over-predicts the bottom rung by >2x.
  P3 INTERCEPT_IDENTIFIED: on >=3 of 15 cell-arms, the A-profile interval excludes 0 (lower bound > 0) AND the
     bottom-rung prediction is within 1.5x of measurement.
  VERDICT: P1 and P2 => PROFILE_PROPORTIONAL_DOMAIN (retire A as a floor; restate as a proportional relation
     with a measured domain). P3 => INTERCEPT_IDENTIFIED_KEEP_A (keep A, scoped to the cells that identify it).
     Otherwise MIXED_PER_CELL (report the per-cell table and carry neither global statement).
  S1 DEEP_RUNG (declared secondary): log-log slope of sigma vs c over 2^-12..2^-4 in s168; |slope-1| <= 0.10
     on >=2 of 3 pids => proportionality extends two decades below the s186 ladder.

NON-CLAIMS: down-scaling only (up-scaling saturates the nonlinearities); medians over the recorded draws;
one weight condition per arm; GB10 sm_120, rev 423217d, harness-default reference flags; the chunked fp64
anchor is an approximation. No new GPU measurement in this leg.

Outputs: results/s194_log_refit.json, results/s194_log_refit_ladders.csv
"""
import csv
import json
import math
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.expanduser("~/rstation/kernelbench")
RES = os.path.join(ROOT, "lab", "results")
OUT = os.path.join(RES, "s194_log_refit.json")
CSVOUT = os.path.join(RES, "s194_log_refit_ladders.csv")


def med(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return None
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def rms(v):
    v = np.asarray(v, dtype=float)
    return float(np.sqrt(np.mean(v * v))) if v.size else float("nan")


def resid_log(model_fn, c, s):
    pred = model_fn(c)
    if np.any(pred <= 0):
        return None
    return np.log(pred) - np.log(s)


def fit_m0(c, s):
    k = float(np.exp(np.mean(np.log(s) - np.log(c))))
    return {"k": k}, lambda x: k * np.asarray(x)


def fit_m1(c, s):
    x = np.log(c)
    y = np.log(s)
    p, ic = np.polyfit(x, y, 1)
    k = float(np.exp(ic))
    return {"k": k, "p": float(p)}, lambda x: k * np.asarray(x) ** p


def fit_two_term(c, s, kind):
    """kind 'var': sqrt(A^2+(B c)^2); 'affine': A+B c. Returns (params, fn, profile)."""
    c = np.asarray(c, dtype=float)
    s = np.asarray(s, dtype=float)
    smin = float(s.min())
    smax = float(s.max())
    cmax = float(c.max())

    def best_b_for_a(A):
        # minimize sum log(pred/s)^2 over B>0 by golden section on log B
        lo = math.log(max(smin / cmax * 1e-3, 1e-30))
        hi = math.log(smax / float(c.min()) * 1e3)
        gr = (math.sqrt(5.0) - 1.0) / 2.0

        def obj(lb):
            B = math.exp(lb)
            if kind == "var":
                pred = np.sqrt(A * A + (B * c) ** 2)
            else:
                pred = A + B * c
            if np.any(pred <= 0):
                return 1e9
            e = np.log(pred) - np.log(s)
            return float(np.mean(e * e))

        a1, b1 = lo, hi
        c1 = b1 - gr * (b1 - a1)
        c2 = a1 + gr * (b1 - a1)
        f1, f2 = obj(c1), obj(c2)
        for _ in range(160):
            if f1 < f2:
                b1, c2, f2 = c2, c1, f1
                c1 = b1 - gr * (b1 - a1)
                f1 = obj(c1)
            else:
                a1, c1, f1 = c1, c2, f2
                c2 = a1 + gr * (b1 - a1)
                f2 = obj(c2)
        lb = 0.5 * (a1 + b1)
        return math.exp(lb), math.sqrt(max(f1, f2))

    # A grid: exactly 0 plus log-spaced values spanning 6 decades around the data
    A_grid = [0.0] + list(np.logspace(math.log10(smin * 1e-3), math.log10(smax * 10), 180))
    prof = []
    best = None
    for A in A_grid:
        B, r = best_b_for_a(A)
        prof.append({"A": float(A), "B": float(B), "rms": float(r)})
        if best is None or r < best["rms"]:
            best = {"A": float(A), "B": float(B), "rms": float(r)}
    # local refinement on A
    Ab, Bb, rb = best["A"], best["B"], best["rms"]
    for _ in range(3):
        span = max(Ab * 0.5, 1e-12)
        for A in np.linspace(max(0.0, Ab - span), Ab + span, 41):
            B, r = best_b_for_a(float(A))
            prof.append({"A": float(A), "B": float(B), "rms": float(r)})
            if r < rb:
                Ab, Bb, rb = float(A), float(B), float(r)
    best = {"A": Ab, "B": Bb, "rms": rb}
    # profile interval: A values within 1.1x of best rms (use the refined profile only)
    band = [p["A"] for p in prof if p["rms"] <= 1.1 * rb]
    interval = {"lo": float(min(band)), "hi": float(max(band)), "includes_zero": bool(min(band) <= 0.0)}

    def fn(x, A=Ab, B=Bb):
        x = np.asarray(x, dtype=float)
        if kind == "var":
            return np.sqrt(A * A + (B * x) ** 2)
        return A + B * x

    return {"A": Ab, "B": Bb, "rms": rb, "A_profile": interval}, fn


def main():
    out = {"script": "lab/s194_log_refit.py", "prereg": "docstring, frozen before computation",
           "models": ["M0_proportional", "M1_power", "M3_var_two_term", "M2_affine"],
           "gate": None, "cells": [], "verdict": None}

    # ---------- primary: s186 ladders ----------
    rows = [json.loads(l) for l in open(os.path.join(RES, "s186_weight_condition.jsonl"))]
    by = defaultdict(list)
    for r in rows:
        if r.get("status") != "ok" or r.get("kind") != "row":
            continue
        by[(r["pid"], r["op"], r["arm"])].append(r)

    csv_rows = []
    for (pid, op, arm), rr in sorted(by.items()):
        scales = sorted({float(x["scale"]) for x in rr})
        c, s, cv = [], [], []
        for sc in scales:
            vals = [x["sigma_meas"] for x in rr if float(x["scale"]) == sc]
            vals = [v for v in vals if v and v > 0]
            if not vals:
                continue
            m = med(vals)
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            c.append(sc)
            s.append(m)
            cv.append(sd / m if m else None)
        c = np.array(c)
        s = np.array(s)
        if len(c) < 4:
            continue
        rec = {"pid": pid, "op": op, "arm": arm, "n_rungs": int(len(c)),
               "scales": [float(x) for x in c], "sigma": [float(x) for x in s],
               "sigma_cv": cv}

        p0, f0 = fit_m0(c, s)
        e0 = resid_log(f0, c, s)
        rec["M0"] = {"k": p0["k"], "rms_all": rms(e0), "resid": [float(x) for x in e0]}
        # bottom-three-rung M0 fit (the proportionality test)
        idx = [i for i in range(len(c)) if c[i] <= 0.0625]
        cb, sb = c[idx], s[idx]
        p0b, f0b = fit_m0(cb, sb)
        e0b = resid_log(f0b, cb, sb)
        rec["M0_bottom3"] = {"k": p0b["k"], "rms": rms(e0b), "resid": [float(x) for x in e0b],
                             "scales": [float(x) for x in cb]}

        p1, f1 = fit_m1(c, s)
        e1 = resid_log(f1, c, s)
        rec["M1"] = {"k": p1["k"], "p": p1["p"], "rms_all": rms(e1), "resid": [float(x) for x in e1]}

        p3, f3 = fit_two_term(c, s, "var")
        e3 = resid_log(f3, c, s)
        pred_bottom = float(f3(np.array([c.min()]))[0])
        rec["M3"] = {"A": p3["A"], "B": p3["B"], "rms_all": p3["rms"], "resid": [float(x) for x in e3],
                     "A_profile": p3["A_profile"],
                     "pred_bottom": pred_bottom, "meas_bottom": float(s.min()),
                     "pred_over_meas_bottom": pred_bottom / float(s.min()),
                     "c_star": (p3["A"] / p3["B"]) if p3["B"] else None}

        p2, f2 = fit_two_term(c, s, "affine")
        e2 = resid_log(f2, c, s)
        rec["M2"] = {"A": p2["A"], "B": p2["B"], "rms_all": p2["rms"], "resid": [float(x) for x in e2],
                     "A_profile": p2["A_profile"]}

        # clause evaluation per cell
        rec["P1"] = bool(rec["M0_bottom3"]["rms"] <= 0.005)
        rec["P2"] = bool(rec["M3"]["A_profile"]["includes_zero"] or rec["M3"]["pred_over_meas_bottom"] > 2.0)
        rec["P3"] = bool((not rec["M3"]["A_profile"]["includes_zero"])
                         and rec["M3"]["pred_over_meas_bottom"] <= 1.5)
        out["cells"].append(rec)
        for i, sc in enumerate(c):
            csv_rows.append([pid, op, arm, sc, float(s[i]), cv[i], float(e0[i]), float(e3[i])])

    n = len(out["cells"])
    n_p1 = sum(1 for x in out["cells"] if x["P1"])
    n_p2 = sum(1 for x in out["cells"] if x["P2"])
    n_p3 = sum(1 for x in out["cells"] if x["P3"])
    out["counts"] = {"cells": n, "P1": n_p1, "P2": n_p2, "P3": n_p3}
    if n_p1 >= 12 and n_p2 >= 12:
        out["verdict"] = "PROFILE_PROPORTIONAL_DOMAIN"
    elif n_p3 >= 3:
        out["verdict"] = "INTERCEPT_IDENTIFIED_KEEP_A"
    else:
        out["verdict"] = "MIXED_PER_CELL"

    # ---------- secondary: s168 deep rungs ----------
    deep = []
    rows2 = [json.loads(l) for l in open(os.path.join(RES, "s168_scaled_sweep.jsonl"))]
    by2 = defaultdict(list)
    for r in rows2:
        if r.get("status") != "ok" or not r.get("sigma_meas"):
            continue
        by2[(r["pid"], r["op"])].append(r)
    for (pid, op), rr in sorted(by2.items()):
        scales = sorted({float(x["scale"]) for x in rr})
        pts = []
        for sc in scales:
            vals = [x["sigma_meas"] for x in rr if float(x["scale"]) == sc]
            vals = [v for v in vals if v and v > 0]
            if vals:
                pts.append((sc, med(vals)))
        deep_pts = [(sc, m) for sc, m in pts if sc <= 0.0625]
        if len(deep_pts) < 3:
            continue
        x = np.log([p[0] for p in deep_pts])
        y = np.log([p[1] for p in deep_pts])
        p, ic = np.polyfit(x, y, 1)
        r2 = 1.0 - float(np.sum((y - (p * x + ic)) ** 2) / np.sum((y - np.mean(y)) ** 2))
        ratios = [m / sc for sc, m in deep_pts]
        deep.append({"pid": pid, "op": op, "scales": [p_[0] for p_ in deep_pts],
                     "sigma": [p_[1] for p_ in deep_pts], "loglog_slope": float(p),
                     "loglog_r2": r2, "sigma_over_c_min": min(ratios), "sigma_over_c_max": max(ratios),
                     "sigma_over_c_spread": max(ratios) / min(ratios)})
    out["deep_rungs"] = deep
    out["S1"] = bool(sum(1 for d in deep if abs(d["loglog_slope"] - 1.0) <= 0.10) >= 2)

    json.dump(out, open(OUT, "w"), indent=1)
    with open(CSVOUT, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pid", "op", "arm", "scale", "sigma", "sigma_cv", "resid_M0", "resid_M3"])
        w.writerows(csv_rows)

    print(json.dumps({"counts": out["counts"], "verdict": out["verdict"], "S1": out["S1"]}, indent=1))
    for x in out["cells"]:
        print(f"pid{x['pid']:>3} {x['op'][:9]:<9} {x['arm']:<5} M0bot3rms {x['M0_bottom3']['rms']:.5f} "
              f"M1p {x['M1']['p']:.3f} M3 A {x['M3']['A']:.3e} B {x['M3']['B']:.3e} rms {x['M3']['rms_all']:.3f} "
              f"pred/meas {x['M3']['pred_over_meas_bottom']:.2f} P1 {x['P1']} P2 {x['P2']} P3 {x['P3']}")
    for d in deep:
        print(f"deep pid{d['pid']} slope {d['loglog_slope']:.4f} r2 {d['loglog_r2']:.5f} "
              f"ratio spread {d['sigma_over_c_spread']:.3f}")


if __name__ == "__main__":
    main()
