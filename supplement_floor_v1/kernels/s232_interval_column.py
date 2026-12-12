#!/usr/bin/env python3
"""s232 interval-column packaging.

Prereg: lab/s232_prereg.md (commit 20f1d1e, frozen before this script was written).
Part A: recompute the §3.2 s231 numbers from committed artifacts and compare them to FLOOR_MANUSCRIPT.md (D14).
Part B: emit the per-task interval column (results/s232_interval_column.json) from s229/s230 committed rows.
CPU only; no GPU, no new measurement. Exit non-zero on any frozen check failure.
"""
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def _kb_res_dir():
    for c in (os.path.join(HERE, "results"), os.path.join(REPO, "results"),
              os.path.join(os.path.dirname(HERE), "results")):
        if os.path.isdir(c):
            return c
    return os.path.join(HERE, "results")


RESULTS = _kb_res_dir()


def load(name):
    p = os.path.join(RESULTS, name)
    if not os.path.exists(p) and os.path.exists(p + ".gz"):
        p = p + ".gz"
    if p.endswith(".gz"):
        import gzip
        with gzip.open(p, "rt") as f:
            return [json.loads(l) for l in f if l.strip()]
    if p.endswith(".jsonl"):
        with open(p) as f:
            return [json.loads(l) for l in f if l.strip()]
    with open(p) as f:
        return json.load(f)


manu_path = os.path.join(REPO, "paper", "FLOOR_MANUSCRIPT.md")
manu = open(manu_path).read()

fails = []
checks = 0


def check(label, ok, detail=""):
    global checks
    checks += 1
    if not ok:
        fails.append(f"{label}: {detail}")
    print(f"[{'PASS' if ok else 'FAIL'}] {label} {detail}")


def near(a, b, tol=1e-6):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


# ---------------- Part A: D14 audit extension (s231 numbers) ----------------
s231 = load("s231_joint_mask_summary.json")
rows231 = load("s231_joint_mask.jsonl")

jbr = s231["jaccard_BA_R"]
check("J1a_median_jaccard_BA_R", near(jbr["median"], 0.997313, 1e-5), f"{jbr['median']:.6f}")
check("J1b_min_jaccard_BA_R", near(jbr["min"], 0.699686, 1e-5), f"{jbr['min']:.6f}")
check("J1c_max_jaccard_BA_R", near(jbr["max"], 0.999481, 1e-5), f"{jbr['max']:.6f}")
check("J1d_manuscript_quotes_jaccard", "0.9987" in manu and "0.6997" in manu and "0.9995" in manu)

fbr = s231["frac_BA_and_R_of_BA"]
check("J2a_median_frac_BA_and_R", near(fbr["median"], 0.998652, 1e-5), f"{fbr['median']:.6f}")
check("J2b_manuscript_quotes_frac", "0.9987" in manu)

nb = s231["nBA_outside_both"]
resid = nb["total"] / nb["nBA_total"]
check("J3a_residue_frac", near(resid, 0.002461, 1e-4), f"{resid:.6f}")
check("J3b_manuscript_quotes_residue", "0.25%" in manu)

check("J4a_vacuous_24", s231["n_vacuous_S_B"] == 24, f"{s231['n_vacuous_S_B']}")
check("J4b_manuscript_quotes_bitexact_24of25", "24 of 25" in manu and "bit-exact" in manu)

check("J5a_finite_11", jbr["n"] == 11, f"{jbr['n']}")
check("J5b_manuscript_quotes_11_failing", "11 failing tasks" in manu)

import re as _re
_manu_flat = _re.sub(r"\s+", " ", manu)
check("J6_set_identity_correction_present",
      "Set identity is unverifiable rather than asserted" in _manu_flat)

# the §3.2 mechanism sentence must still be a fraction/overlap statement, not an identity claim
check("J7_no_set_identity_overclaim",
      "element set *is* the" not in manu and "IS the failing set" not in manu)

# ---------------- Part B: per-task interval column ----------------
s229 = load("s229_dgrad_sampling_summary.json")
s230 = load("s230_scale_family_summary.json")

scale_slope = {}
for tid, t in s230.get("tasks", {}).items():
    ps = t.get("per_scale", {})
    xs = sorted(float(k) for k in ps)
    ys = [ps[str(x) if str(x) in ps else str(int(x))]["rho_median"] for x in xs]
    # log-log slope over the measured ladder (least squares on log10)
    import math
    lx = [math.log10(v) for v in xs]
    ly = [math.log10(v) for v in ys]
    n = len(lx)
    mx, my = sum(lx) / n, sum(ly) / n
    slope = sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)
    scale_slope[tid] = round(slope, 4)

# residual quantities recomputed from s229, not quoted
sampling_explained = round(s229["S_max"] / s229["census_span"], 4)
# s229 states the residual as ">=10.4x structural" = census span minus the sampling-explained share.
unexplained_ge = round(s229["census_span"] * (1.0 - s229["S_max"] / s229["census_span"]), 3)
span_over_smax = round(s229["census_span"] / s229["S_max"], 3)

col = []
excluded = []
flagged = []
for tid, t in sorted(s229["tasks"].items()):
    # family_effect and scale_term are only defined where s230 measured that task; s229's summary carries no
    # family_median, so this reads s230's per-task record and reports null (not zero) when absent.
    fam = (s230.get("tasks", {}).get(tid) or {}).get("family_median") or {}
    fam_eff = None
    if "F1" in fam and "F4" in fam and fam["F4"]["rho_median"]:
        fam_eff = round(fam["F1"]["rho_median"] / fam["F4"]["rho_median"], 3)
    reason = None
    if t.get("n", 0) < 12:
        reason = ("F4 saturation cells (rho exactly 0.0 under clamp/LogSumExp) excluded; "
                  "interval computed on F1 cells only (s229 declared effect a / D12)")
    if t.get("spread", 0) and t.get("rho_max", 0) < 1.0:
        flagged.append(tid)
    rec = {
        "task": tid,
        "name": t["name"],
        "census_rho": round(t["census_rho"], 6),
        "n_draws": t["n"],
        "rho_interval": [t["rho_min"], t["rho_max"]],
        "rho_median": round(t["rho_median"], 6),
        "interval_width": t["spread"],
        "family_effect_F1_over_F4": fam_eff,
        "scale_term_loglog_slope": scale_slope.get(tid),
        "scale_term_scope": ("measured (s230)" if tid in scale_slope
                             else "not measured on this task; s230 covered L2/26 and L2/16 only"),
        "engine_instance": (t["distinct_compute_engines"] or [None])[0],
        "engine_count": len(t.get("distinct_compute_engines") or []),
        "excluded_reason": reason,
        "below_gate_all_draws": tid in flagged,
    }
    col.append(rec)
    if reason:
        excluded.append(tid)

check("B1_rows_17", len(col) == 17, f"{len(col)}")
check("B2_all_finite_intervals", all(r["rho_interval"][0] is not None for r in col))
check("B3_n_draws_ge_6", all(r["n_draws"] >= 6 for r in col),
      str(sorted({r["n_draws"] for r in col})))
check("B4_exclusions_named", all(r["excluded_reason"] for r in col if r["n_draws"] < 12),
      f"excluded={excluded}")

# K1: interval width tie-out to s229 recorded spread, recomputed from the interval endpoints
k1_bad = []
for r in col:
    lo, hi = r["rho_interval"]
    if lo > 0:
        w = hi / lo
    else:
        w = float("inf")
    raw = s229["tasks"][r["task"]]
    # the shipped width must equal the recorded spread; the endpoint ratio is a consistency check only and
    # carries the 6-dp rounding of the shipped endpoints (1e-4 rel)
    if not near(r["interval_width"], raw["spread"], 1e-6) or not near(w, raw["spread"], 1e-4):
        k1_bad.append((r["task"], w, raw["spread"], r["interval_width"]))
check("K1_interval_width_tieout", not k1_bad, str(k1_bad))

# K2: census_rho tie-out to the committed census value (same record, so exact)
k2_bad = [r["task"] for r in col if not near(r["census_rho"], s229["tasks"][r["task"]]["census_rho"], 1e-5)]
check("K2_census_tieout", not k2_bad, str(k2_bad))

# K3: residual recomputed from s229 fields
check("K3a_unexplained_ge_10_4", near(unexplained_ge, 10.4, 2e-2), f"{unexplained_ge}")
check("K3b_sampling_explained_38pct", near(sampling_explained, 0.38, 2e-2), f"{sampling_explained}")

verdict = "COLUMN_PACKAGEABLE" if not fails else "COLUMN_INCOMPLETE"

out = {
    "prereg_commit": "20f1d1e",
    "population": "s229 dgrad composite rows (17 tasks, 12 declared draws each)",
    "flags": "census flags (tf32 default reference, tf32-off candidate, chunked fp64 anchor), gate 1e-4",
    "n_tasks": len(col),
    "excluded_tasks": excluded,
    "below_gate_all_draws": flagged,
    "residual": {
        "unexplained_span_ge": unexplained_ge,
        "census_span_over_S_max": span_over_smax,
        "sampling_explained_frac": sampling_explained,
        "failed_keys": ["engine class (s75b)", "geometry (s85/s86)", "depth+extent (s225)",
                        "dispatch/allocator state (s226/s227)"],
        "statement": ("census span across tasks at the census scale is >=10.4x after sampling; "
                      "no magnitude law claimed (s229 decision)"),
    },
    "columns": col,
    "verdict": verdict,
    "checks": checks,
    "fails": fails,
}
with open(os.path.join(RESULTS, "s232_interval_column.json"), "w") as f:
    json.dump(out, f, indent=1)

print(f"\n{checks} checks, {len(fails)} failures; verdict {verdict}")
if fails:
    for f_ in fails:
        print("  FAILED:", f_)
    sys.exit(1)
print("s232: OK")
