#!/usr/bin/env python3
"""s167c — POST-HOC reading of the s167 rows. No new measurement, no frozen clause reopened or repaired;
this records two scope defects in s167's coding and one cross-cell relation the frozen rules could not see.

Declared scope defects (same class as s166's structurally-unreachable E1 clause, recorded not silently fixed):
 D1 s167's P1 fit used the three lowest batches of the gemm cell, which INCLUDE batch 1. s167's own prereg
    declared batch 1 of the gemm cell a regime discontinuity (gemv-style engine, sigma 7.2e-8 vs 1.3e-4 at
    batch 2, a 1800x step) and excluded it from P2 only. P1 therefore fitted a straight line across a
    discontinuity and reported ratio 7.0e-7. Intent-consistent P1 on the gemm cell = fit b2,b8,b32, predict
    b512; recomputed here and reported beside the frozen number.
 D2 s167's P3 coded rule required min(frac)>0 across ALL batches before calling POPULATION_RATE, so the gemm
    cell's declared-out-of-regime batch 1 (frac exactly 0) forced "OTHER". Recomputing on the in-regime
    batches (b>=2, the population the prereg's .15 bar names) gives the rate check the rule intended.

New relation (declared post-hoc, hypothesis label): max/sigma across the four cells measured in s166 and s167
against the regime coordinate sigma/threshold. Four points, two families, both monotone decreasing. This is
the candidate mechanism for why s166's family shape factor did not transfer to s167's held-out cells.
"""
import json
import math
import os
import statistics as st

LAB = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(LAB, "results")
S166 = os.path.join(RES, "s166_summary.json")
S167 = os.path.join(RES, "s167_summary.json")
OUT = os.path.join(RES, "s167c_reading.json")


def ols(x, y):
    n = len(x)
    mx, my = st.mean(x), st.mean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    if sxx == 0:
        return None, None, None
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx
    icpt = my - slope * mx
    resid = [b - (icpt + slope * a) for a, b in zip(x, y)]
    ss_tot = sum((b - my) ** 2 for b in y)
    ss_res = sum(r * r for r in resid)
    return slope, icpt, (1 - ss_res / ss_tot if ss_tot else None)


def spearman(x, y):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for pos, i in enumerate(order):
            r[i] = pos + 1.0
        return r
    rx, ry = rank(x), rank(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else None


d167 = json.load(open(S167))
d166 = json.load(open(S166))
out = dict(script="lab/s167c_reading.py", post_hoc=True,
           note="no new measurement; scope defects recorded, cross-cell relation labelled hypothesis")

# ---- D1: intent-consistent P1 on the gemm cell ----
gem = [c for c in d167["cells"] if c["op"] == "gemm"][0]
per = {int(k): v for k, v in gem["per_batch"].items()}
fit_b = [2, 8, 32]
xs = [math.log(per[b]["N"]) for b in fit_b]
ys = [math.log(per[b]["ms"]) for b in fit_b]
sl, ic, r2 = ols(xs, ys)
tgt = per[512]
pred = math.exp(ic + sl * math.log(tgt["N"]))
out["D1_p1_gemm"] = dict(frozen_ratio=gem["P1"]["ratio"], frozen_slope=gem["P1"]["slope"],
                         frozen_r2=gem["P1"]["r2"],
                         intent_fit_batches=fit_b, intent_slope=sl, intent_r2=r2,
                         intent_pred_ms=pred, intent_meas_ms=tgt["ms"],
                         intent_ratio=tgt["ms"] / pred,
                         intent_in_band=(0.75 <= tgt["ms"] / pred <= 1.35),
                         excluded_batch1=dict(sigma=per[1]["sigma"], ms=per[1]["ms"],
                                              sigma_ratio_to_b2=per[1]["sigma"] / per[2]["sigma"]))

# ---- D2: intent-consistent P3 on the gemm cell (in-regime batches only) ----
fr = [per[b]["frac"] for b in sorted(per) if b >= 2]
out["D2_p3_gemm"] = dict(frozen_observed=gem["P3"]["observed"],
                         in_regime_batches=sorted(b for b in per if b >= 2),
                         frac_in_regime=fr,
                         frac_ratio_max_min=max(fr) / min(fr),
                         intent_observed=("POPULATION_RATE" if (max(fr) / min(fr) <= 2 and min(fr) > 0)
                                          else "OTHER"),
                         predicted=gem["P3"]["predicted"])

# ---- cross-cell relation: max/sigma vs sigma/threshold, four cells ----
pts = []
for c in d166["cells"]:
    for p in c["points"]:
        pts.append(dict(src="s166", pid=c["pid"], op=c["op"], batch=p["batch"], N=p["N"],
                        ms=p["ms_median"], sig_thr=None, sigma=p["sigma_median"]))
for c in d167["cells"]:
    for b, p in c["per_batch"].items():
        pts.append(dict(src="s167", pid=c["pid"], op=c["op"], batch=int(b), N=p["N"],
                        ms=p["ms"], sig_thr=p["sig_thr"], sigma=p["sigma"]))
# s166 recorded no sig_thr; recompute it from sigma and the gate at unit rms is not valid, so use s166c's
# recorded sig_thr medians where available.
try:
    c166 = json.load(open(os.path.join(RES, "s166c_tail_regime.json")))
    m = {}
    for cell in c166["cells"]:
        for b, v in cell["medians"].items():
            m[(cell["pid"], int(b))] = v["sig_thr"]
    for p in pts:
        if p["src"] == "s166":
            p["sig_thr"] = m.get((p["pid"], p["batch"]))
except FileNotFoundError:
    pass

rows = [p for p in pts if p["sig_thr"] is not None]
by_cell = {}
for p in rows:
    by_cell.setdefault((p["src"], p["pid"], p["op"]), []).append(p)
cells = []
for k, v in by_cell.items():
    ms = st.median([x["ms"] for x in v])
    sth = st.median([x["sig_thr"] for x in v])
    cells.append(dict(src=k[0], pid=k[1], op=k[2], n_batches=len(v), ms_median=ms, sig_thr_median=sth,
                      log_ms=math.log(ms), log_sth=math.log(sth)))
xs = [c["log_sth"] for c in cells]
ys = [c["log_ms"] for c in cells]
sl, ic, r2 = ols(xs, ys)
out["cross_cell"] = dict(cells=cells, n_cells=len(cells),
                         slope_logms_vs_logsigthr=sl, intercept=ic, r2=r2,
                         spearman=spearman([c["sig_thr_median"] for c in cells],
                                           [c["ms_median"] for c in cells]),
                         per_family={})
for fam in ("conv", "gemm"):
    sub = [c for c in cells if c["op"] == fam]
    out["cross_cell"]["per_family"][fam] = [
        dict(src=c["src"], pid=c["pid"], sig_thr=c["sig_thr_median"], ms=c["ms_median"]) for c in sub]
out["cross_cell"]["reading"] = (
    "max/sigma falls monotonically as sigma/threshold rises, inside both families: conv .092->7.6 (s166) vs "
    ".566->2.9 (s167); gemm .226->6.35 (s166) vs .867->4.24 (s167). s166's family shape factor (1.74 conv / "
    "1.54 gemm) was fitted at sigma/threshold .09-.23 and over-predicts the held-out cells by 2.8x/1.4x, in the "
    "direction this relation predicts. HYPOTHESIS: max/sigma is keyed on the regime coordinate, not the family; "
    "the tail-to-rms ratio shrinks as the absolute error scale approaches the gate.")

json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "cross_cell"}, indent=1))
print("cross_cell:", json.dumps(out["cross_cell"]["cells"]))
print("slope", round(sl, 4), "r2", round(r2, 4), "spearman", round(out["cross_cell"]["spearman"], 3))
