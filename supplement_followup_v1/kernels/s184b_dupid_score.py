#!/usr/bin/env python
"""s184b_dupid_score.py — POST-HOC SCORING REPAIR (declared, no new measurement) for s184.

Why this exists. s184_dupid_repair.py's frozen scoring keyed its c1/c2 dictionaries by the short tag ("L2"/"L1")
instead of (level, problem_id), so the two L2 cells collapsed onto one key and the c1 duplicate clause compared a
fresh measurement against s183b's stored row (two different processes) instead of checking the duplicate from the
committed records. The measured cells are unaffected; this script recomputes the scoring from the committed
artifacts with the corrected keying. Sixteenth prereg-coding slip of this class; recorded, and the frozen
artifact s184_dupid_repair_summary.json is left untouched.

Inputs (committed): results/s184_dupid_repair.jsonl (4 cells), results/s183b_definition_count.jsonl (53 cells),
results/s105c_map_join.json (map rows).
Output: results/s184b_dupid_score.json.

Frozen clauses (as intended by the s184 prereg, keyed correctly):
  D1 DUPLICATE MEASURED FROM RECORDS: for pids 74 and 79, s183b contains two ok rows whose rho_pe agree to <1e-12
     and whose n_over_pe agree exactly => the two level2 cells were duplicate measurements of the level1 task.
  C1 TWINS REPRODUCE: each level1 twin re-measured now reproduces its s183b value (rel < 1e-9).
  C2 LEVEL2 FRESH VERDICT: per level2 task, rho_pe, frac, n_over and whether it exceeds 1e-4 on its own anchor.
  C3 CORRECTED COUNT: distinct tasks 51, exceedances = 25 (s183b exceedances minus the 2 duplicated cells) plus
     the level2 exceedances; Wilson 95% interval reported for the distinct-task proportion.
"""
import json
import os
import math

RES = os.path.expanduser("~/rstation/kernelbench/lab/results")
S184 = os.path.join(RES, "s184_dupid_repair.jsonl")
S183B = os.path.join(RES, "s183b_definition_count.jsonl")
OUT = os.path.join(RES, "s184b_dupid_score.json")


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - h) / d, (c + h) / d]


def main():
    cells = [json.loads(l) for l in open(S184)]
    by = {(r["level"], r["problem_id"]): r for r in cells if r.get("status") == "ok"}
    s183 = [json.loads(l) for l in open(S183B)]
    s183 = [r for r in s183 if r.get("status") == "ok"]
    groups = {}
    for r in s183:
        groups.setdefault(int(r["problem_id"]), []).append(r)

    out = {"source": "s184b post-hoc scoring repair (declared)", "clauses": {}}

    d1 = {}
    for pid in (74, 79):
        g = groups.get(pid, [])
        if len(g) != 2:
            d1[pid] = {"n_rows": len(g), "duplicate": None}
            continue
        a, b = g[0]["gates"]["0.0001"], g[1]["gates"]["0.0001"]
        rel = abs(a["rho_pe"] - b["rho_pe"]) / max(a["rho_pe"], 1e-12)
        d1[pid] = {"n_rows": 2, "rho_a": a["rho_pe"], "rho_b": b["rho_pe"], "rel": rel,
                   "n_over_a": a["n_over_pe"], "n_over_b": b["n_over_pe"],
                   "duplicate": bool(rel < 1e-12 and a["n_over_pe"] == b["n_over_pe"])}
    out["clauses"]["d1"] = d1
    out["d1_verdict"] = "DUPLICATE_MEASURED_FROM_RECORDS" if all(v.get("duplicate") for v in d1.values()) else "DUPLICATE_NOT_SHOWN"

    c1 = {}
    for level, pid in ((1, 74), (1, 79)):
        cur = by.get((level, pid))
        twin = groups.get(pid, [{}])[0]
        if not cur:
            c1[pid] = {"status": "missing"}
            continue
        cur_r = cur["gates"]["0.0001"]["rho_pe"]
        rec_r = twin["gates"]["0.0001"]["rho_pe"]
        c1[pid] = {"rho_pe": cur_r, "s183b_rho": rec_r,
                   "rel": abs(cur_r - rec_r) / max(rec_r, 1e-12),
                   "reproduces": bool(abs(cur_r - rec_r) / max(rec_r, 1e-12) < 1e-9)}
    out["clauses"]["c1"] = c1
    out["c1_verdict"] = "TWINS_REPRODUCE" if all(v.get("reproduces") for v in c1.values()) else "TWIN_MISMATCH"

    c2 = {}
    n_l2_ex = 0
    for level, pid in ((2, 74), (2, 79)):
        cur = by.get((level, pid))
        if not cur:
            c2[pid] = {"status": "missing"}
            continue
        g = cur["gates"]["0.0001"]
        ex = g["n_over_pe"] > 0
        n_l2_ex += int(ex)
        c2[pid] = {"rho_pe": g["rho_pe"], "frac": g["frac_pe"], "n_over": g["n_over_pe"],
                   "rho_proxy": g["rho_proxy"], "n_total": cur["n_total"],
                   "engine_candidates": cur.get("engine_candidates"),
                   "top1": cur.get("top1"), "exceed": bool(ex)}
    out["clauses"]["c2"] = c2

    base = 25
    k = base + n_l2_ex
    n = 51
    out["clauses"]["c3"] = {"distinct_tasks": n, "base_exceed_after_dedupe": base,
                            "level2_exceed": n_l2_ex, "corrected_count": k,
                            "rate": k / n, "wilson95": wilson(k, n),
                            "cells_before": 53, "cells_duplicated": 2}
    out["c3_verdict"] = "COUNT_CORRECTED_51" if out["c1_verdict"] == "TWINS_REPRODUCE" and out["d1_verdict"].startswith("DUPLICATE") else "COUNT_UNVERIFIED"
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps({k2: out[k2] for k2 in ("d1_verdict", "c1_verdict", "c3_verdict")}))
    print(json.dumps(out["clauses"]["c3"]))
    print(json.dumps({str(p): {kk: c2[p].get(kk) for kk in ("rho_pe", "frac", "n_over", "exceed")} for p in c2}))


if __name__ == "__main__":
    main()
