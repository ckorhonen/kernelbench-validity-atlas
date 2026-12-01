#!/usr/bin/env python3
"""s136 analysis — per-(task, procedure) reference budget share and draw-exceedance rate on 8 benchmark
gemm rows. Conventions frozen in the prereg (lab/s136_prereg.md) before the run.

Inputs: results/s136_benchmark_share.jsonl. Output: results/s136_analysis.json.
"""
import gzip
import json

def _kb_open(path):
    for cand in (path, path + ".gz"):
        if os.path.exists(cand):
            return gzip.open(cand, "rt") if cand.endswith(".gz") else open(cand)
    raise FileNotFoundError(path)


import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
_R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
if not os.path.isdir(_R):
    _R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
IN = os.path.join(_R, "s136_benchmark_share.jsonl")
OUT = os.path.join(_R, "s136_analysis.json")
ARMS = ("P_B", "P_A", "P_M")
TASKS = ["L1/6", "L1/15", "L2/28", "L2/33", "L2/53", "L2/63", "L2/75", "L2/88"]

rows = [json.loads(l) for l in _kb_open(IN)]
ok = [r for r in rows if r.get("status") == "ok"]

per_task = {}
for t in TASKS:
    tr = [r for r in ok if r["task"] == t]
    entry = {"n_draws": len(tr), "anchor_paths": {}, "arms": {}, "share": {}, "rate": {},
             "controls": {}}
    for r in tr:
        ai = r.get("anchor_info") or {}
        entry["anchor_paths"][ai.get("path")] = entry["anchor_paths"].get(ai.get("path"), 0) + 1
    for arm in ARMS:
        rr = [r["arms"][arm]["rho"]["0.0001"] for r in tr if arm in r.get("arms", {})]
        fr = [r["arms"][arm]["frac"]["0.0001"] for r in tr if arm in r.get("arms", {})]
        r2 = [r["arms"][arm]["rho"]["0.01"] for r in tr if arm in r.get("arms", {})]
        f2 = [r["arms"][arm]["frac"]["0.01"] for r in tr if arm in r.get("arms", {})]
        entry["arms"][arm] = {
            "rho_1e-4_med": st.median(rr) if rr else None,
            "rho_1e-4_min": min(rr) if rr else None,
            "rho_1e-4_max": max(rr) if rr else None,
            "frac_1e-4_med": st.median(fr) if fr else None,
            "frac_1e-4_max": max(fr) if fr else None,
            "rho_1e-2_max": max(r2) if r2 else None,
            "frac_1e-2_max": max(f2) if f2 else None,
            "n_exceed_1e-4": sum(1 for v in rr if v > 1.0),
            "n_draws": len(rr),
        }
        entry["rate"][arm] = (entry["arms"][arm]["n_exceed_1e-4"] / len(rr)) if rr else None
    for name in ("share_B", "share_A", "share_M"):
        vals = []
        nf = []
        nofail = 0
        for r in tr:
            a = (r.get("attr") or {}).get(name)
            if not a:
                continue
            if a["share"] is None:
                nofail += 1
                continue
            vals.append(a["share"])
            nf.append(a["n_fail"])
        entry["share"][name] = {"n_measured": len(vals), "n_no_fail_set": nofail,
                                "mean": st.mean(vals) if vals else None,
                                "median": st.median(vals) if vals else None,
                                "min": min(vals) if vals else None,
                                "max": max(vals) if vals else None,
                                "per_draw": vals,
                                "n_fail_med": st.median(nf) if nf else None}
    s0 = [r for r in tr if r["seed"] == 0]
    if s0:
        entry["controls"] = {"K0_cudnn_inert": s0[0].get("K0_cudnn_inert"),
                             "K0_M_equals_B": s0[0].get("K0_M_equals_B"),
                             "K1_repeat": s0[0].get("K1_repeat")}
    entry["anchor_selfcheck_rel"] = [r.get("anchor_selfcheck_rel") for r in tr]
    per_task[t] = entry

# branch on share_B per prereg
sb = []
for t in TASKS:
    m = per_task[t]["share"]["share_B"]["mean"]
    if m is not None:
        sb.append((t, m))
n_high = sum(1 for _, v in sb if v > 0.75)
n_band = sum(1 for _, v in sb if 0.25 <= v <= 0.75)
n_low = sum(1 for _, v in sb if v < 0.25)
if n_high >= 5:
    branch = "ONE_SIDED_ATTRIBUTION"
elif n_band >= 5:
    branch = "BAND_TRANSFERS"
else:
    branch = "MIXED"

# control: share_A mirror
sa_high = sum(1 for t in TASKS
              if (per_task[t]["share"]["share_A"]["mean"] or 0) > 0.25)

# instrument checks
k1 = [(t, per_task[t]["controls"].get("K1_repeat")) for t in TASKS]
k1_ok = all(c and c.get("bit_identical") for _, c in k1)
anchor_checked = [(r["task"], r["anchor_selfcheck_rel"]) for r in ok
                  if isinstance(r.get("anchor_selfcheck_rel"), float)]
anchor_max = max((v for _, v in anchor_checked), default=None)

verdict = {
    "date": "2026-11-30",
    "branch": branch,
    "share_B_rows": sb,
    "n_high": n_high, "n_band": n_band, "n_low": n_low,
    "share_A_mirror_rows_over_0.25": sa_high,
    "instrument": {"K1_bit_identical_all": k1_ok,
                   "K1_detail": [{"task": t, "bit_identical": (c or {}).get("bit_identical")} for t, c in k1],
                   "anchor_selfcheck_max_rel": anchor_max,
                   "anchor_selfcheck_n": len(anchor_checked),
                   "anchor_unchecked_whole_model": sum(1 for r in ok
                                                       if r.get("anchor_selfcheck_rel") is None)},
    "measured_rate_rows": {t: per_task[t]["rate"] for t in TASKS},
    "per_task": per_task,
    "provenance": ["results/s136_benchmark_share.jsonl", "lab/s136_prereg.md"],
}
with open(OUT, "w") as f:
    json.dump(verdict, f, indent=1)

print(json.dumps({k: verdict[k] for k in ("branch", "share_B_rows", "n_high", "n_band", "n_low",
                                          "share_A_mirror_rows_over_0.25", "instrument")}, indent=1))
for t in TASKS:
    e = per_task[t]
    print(t, "rate", {a: round(e["rate"][a], 3) if e["rate"][a] is not None else None for a in ARMS},
          "shareB", e["share"]["share_B"]["mean"], "shareA", e["share"]["share_A"]["mean"],
          "noFailB", e["share"]["share_B"]["n_no_fail_set"],
          "rhoB", e["arms"]["P_B"]["rho_1e-4_med"], "rhoA", e["arms"]["P_A"]["rho_1e-4_med"],
          "fracB", e["arms"]["P_B"]["frac_1e-4_med"], "anchor", e["anchor_paths"])
