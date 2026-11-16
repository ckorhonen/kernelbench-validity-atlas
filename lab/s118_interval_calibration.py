#!/usr/bin/env python3
"""s118 — interval calibration vs measured draw-level variation. CPU only."""
import json, os, math, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
band = [json.loads(l) for l in open(os.path.join(RES, "s110_band.jsonl"))]
pub = json.load(open(os.path.join(RES, "s110_analysis.json")))

def exceeds(row):
    s = row.get("strict") or {}
    return bool(s.get("rho_ew", 0.0) > 1.0)

tasks = {}
for r in band:
    key = f"{r['level']}/{r['problem_id']}"
    tasks.setdefault(key, {})[r["draw"]] = exceeds(r)

rates = {k: sum(v.values()) / len(v) for k, v in tasks.items()}
sum_rate = sum(rates.values())
draws = sorted({r["draw"] for r in band})
counts = []
for d in draws:
    counts.append(sum(1 for k, v in tasks.items() if v.get(d, False)))

var_obs = statistics.variance(counts) if len(counts) > 1 else 0.0
var_binom = sum(r * (1 - r) for r in rates.values())
DE = (var_obs / var_binom) if var_binom > 0 else None

def wilson(k, n, z=1.96):  # signature mirrors s110_analysis.py:13 (k, n)
    if n == 0:
        return (0.0, 0.0)
    # NOTE (prereg slip, declared): the shipped interval is NOT a Wilson on n=191. It is
    # 69 + sum of per-row Wilson bounds over the 23 measured rows (s110_analysis.py:29-31,71-72).
    # K2 below recomputes that construction from s110_summary.json.
    p = min(1.0, max(0.0, k / n))
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)  # clamps as s110_analysis.py:20

S = json.load(open(os.path.join(RES, "s110_summary.json")))
lo = hi = 0.0
for k_, v in S["per_row"].items():
    n_ = v["n_ok"]; kk_ = round(v["exceed_rate"] * n_)
    w_ = wilson(kk_, n_)
    lo += w_[0]; hi += w_[1]
lo += 69; hi += 69
pub_lo, pub_hi = pub["count_interval"]
wilson_rel = [abs(lo - pub_lo) / max(abs(pub_lo), 1e-12), abs(hi - pub_hi) / max(abs(pub_hi), 1e-12)]

# design-effect reading: DE < 1 means the measured draws are UNDERdispersed relative to
# independent Bernoulli rows, so the sum-of-per-row-Wilson construction is conservative.
adj = None
if DE:
    if DE > 1.0:
        scale = math.sqrt(DE)
        adj = [69 + (lo - 69) * scale, 69 + (hi - 69) * scale]
    else:
        adj = [lo, hi]

k1_ok = abs(sum_rate - pub["sum_exceed_rate"]) < 1e-6
k2_ok = max(wilson_rel) < 1e-6
k3_ok = (len(band) == 368 and len(tasks) == 23)

if k1_ok and k2_ok and k3_ok and DE is not None:
    branch = "BRANCH_INTERVAL_CALIBRATED" if DE <= 1.25 else "BRANCH_INTERVAL_UNDERSTATED"
else:
    branch = "INVALID"

res = {"date": "2026-11-16", "prereg": "lab/s118_prereg.md",
       "population": {"cells": len(band), "tasks": len(tasks), "draws": len(draws)},
       "K1": {"sum_exceed_rate": sum_rate, "published": pub["sum_exceed_rate"], "ok": k1_ok},
       "K2": {"construction": "69 + sum of per-row Wilson bounds (s110_analysis.py:29-31,71-72)",
              "recomputed": [lo, hi], "published": [pub_lo, pub_hi],
              "rel": wilson_rel, "ok": k2_ok,
              "prereg_slip": "prereg assumed a single Wilson on n=191; shipped interval is a per-row sum. Declared, not repaired."},
       "K3": {"ok": k3_ok},
       "per_draw_counts": counts, "var_obs": var_obs, "var_binom": var_binom, "design_effect": DE,
       "n_eff": (191 / DE) if DE else None, "adjusted_interval": adj,
       "reading": ("DE < 1: measured draws are underdispersed vs independent Bernoulli rows, "
                   "so the shipped interval is conservative and needs no widening"
                   if (DE is not None and DE < 1.0) else "see design_effect"),
       "branch": branch,
       "non_claims": ["DE measured on 23 selected rows only",
                      "rows were selected as exceeding or near-boundary, so DE is a lower bound if selection favoured stable rows",
                      "one procedure (B) only"]}
json.dump(res, open(os.path.join(RES, "s118_interval_calibration.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
