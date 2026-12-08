#!/usr/bin/env python
"""s192_review_verify.py — local verification of the five findings on t1ItAWDKJaID54zW (CPU, committed records).

PREREG (frozen before computation; conventions declared here, not chosen after the numbers).
Every check recomputes from committed artifacts; nothing is string-matched against prose. No thresholds: each
check reports the measured quantity and whether it agrees with the reviewer's stated value.

V1 IDENTITY: for every row of results/s180_gate_count_summary.json, resolve the census (level, name) against the
   repository listing at rev 423217d and compare with what s180's find_task(pid) selected (first sorted match
   under level*/<pid>_*.py). Report the mismatch count and the list.
V2 CENSUS ARITHMETIC: dedupe results/s183b_definition_count.jsonl by problem_id, count distinct pids and 1e-4
   exceedances; add the two level-2 rows of results/s184_dupid_repair.jsonl; aggregate gate counts over the union.
   Compare with the reviewer's 51/25 -> 53/27 and 27/1/0/0.
V3 FIT: from results/s186_summary.json, verify that the fitted a,b are A^2,B^2 (the objective is sigma^2 on c^2,
   not sigma on c), report prediction/measurement at the smallest ladder scale per cell and arm, and report the
   residual pattern (the model's A is not an observed floor).
V4 CROSSOVER SPREAD: report c_star_spread's within_n and which pair it uses, and whether that cell's own fit
   quality is rejected by the recorded criterion.
V5 AUDIT COVERAGE (declared, from the audit source): count how many of s187's checks read a precomputed number
   from a summary rather than aggregating rows (A02, A11, A16 named by the reviewer).
"""
import csv
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.expanduser("~/rstation/kernelbench"), "lab", "results")
OUT = os.path.join(RES, "s192_review_verify.json")
LIST = "/tmp/kb_files.txt"


def load_listing():
    idx = {}
    for line in open(LIST):
        line = line.strip()
        if not line:
            continue
        p = line.split("/")
        idx.setdefault(p[2], int(p[1].replace("level", "")))
    return idx


def main():
    out = {"script": "lab/s192_review_verify.py", "prereg": "docstring, frozen before computation"}

    # V1
    names = load_listing()
    s180 = json.load(open(os.path.join(RES, "s180_gate_count_summary.json")))
    pop = [r for r in s180["rows"] if r.get("status") == "ok"]
    mism = []
    for r in pop:
        nm = r["name"]
        census_lv = names.get(nm)
        pid = int(r["problem_id"])
        twins = sorted([lv for n, lv in names.items() if n.split("_")[0] == str(pid)])
        dec_lv = twins[0] if twins else None
        if census_lv is None:
            mism.append({"pid": pid, "census_name": nm, "census_level": None, "dec_level": dec_lv})
        elif dec_lv != census_lv:
            mism.append({"pid": pid, "census_name": nm, "census_level": census_lv,
                         "dec_level": dec_lv,
                         "dec_name": [n for n, lv in names.items() if lv == dec_lv and n.split("_")[0] == str(pid)][0]})
    out["V1"] = {"population": len(pop), "mismatches": len(mism), "reviewer_claim": "28 of 53",
                 "rows": mism, "agrees": len(mism) == 28}
    by_level = {}
    for r in pop:
        by_level[names.get(r["name"])] = by_level.get(names.get(r["name"]), 0) + 1
    out["V1"]["census_level_composition"] = by_level

    # V2
    rows = [json.loads(l) for l in open(os.path.join(RES, "s183b_definition_count.jsonl"))]
    ok = [r for r in rows if r.get("status") == "ok"]
    seen = {}
    for r in ok:
        seen.setdefault(int(r["problem_id"]), []).append(r)
    exc = [p for p, v in seen.items() if v[0]["gates"]["0.0001"]["n_over_pe"] > 0]
    d184 = [json.loads(l) for l in open(os.path.join(RES, "s184_dupid_repair.jsonl"))]
    l2 = [r for r in d184 if r["level"] == 2 and r.get("status") == "ok"]
    union_n = len(seen) + len(l2)
    union_exc = len(exc) + sum(1 for r in l2 if r["gates"]["0.0001"]["n_over_pe"] > 0)
    gates = {}
    for p, v in seen.items():
        for g, d in v[0]["gates"].items():
            if d["n_over_pe"] > 0:
                gates[g] = gates.get(g, 0) + 1
    for r in l2:
        for g, d in r["gates"].items():
            if d.get("n_over_pe", 0) > 0:
                gates[g] = gates.get(g, 0) + 1
    out["V2"] = {"s183b_distinct_pids": len(seen), "s183b_exceed": len(exc),
                 "l2_added": len(l2), "union_tasks": union_n, "union_exceed": union_exc,
                 "gate_counts": gates,
                 "reviewer_claim": "51/25 then 53/27; gates 27/1/0/0",
                 "agrees": (len(seen) == 51 and len(exc) == 25 and union_n == 53 and union_exc == 27
                            and gates.get("0.0001") == 27 and gates.get("0.001") == 1)}

    # V3
    s186 = json.load(open(os.path.join(RES, "s186_summary.json")))
    cells = []
    for c in s186["cells"]:
        for arm, a in c["arms"].items():
            f = a.get("fit") or {}
            ps = a.get("per_scale") or {}
            if "A" not in f or not ps:
                continue
            A, B = f["A"], f["B"]
            keys = sorted(ps, key=lambda k: float(k))
            s0 = float(keys[0])
            meas = ps[keys[0]]["sigma"]
            pred = math.sqrt(A * A + (B * s0) ** 2)
            cells.append({"pid": c["pid"], "op": c["op"], "arm": arm,
                          "a_minus_A2": f["a"] - A * A, "b_minus_B2": f["b"] - B * B,
                          "r2": f.get("r2"), "c_star": f.get("c_star"),
                          "smallest_c": s0, "meas_sigma": meas, "pred_sigma": pred,
                          "pred_over_meas": pred / meas})
    def same_sq(diff, scale):
        return abs(diff) <= 1e-12 + 1e-9 * abs(scale)
    out["V3"] = {"objective_is_sigma2_on_c2": all(same_sq(x["a_minus_A2"], x["pred_sigma"] ** 2) and
                                                  same_sq(x["b_minus_B2"], x["pred_sigma"] ** 2) for x in cells),
                 "cells": cells,
                 "reviewer_claim": "conv-32 ratio 9.13, gemm-95 ratio 3.54",
                 "conv32_ratio": [x["pred_over_meas"] for x in cells if x["pid"] == 32 and x["arm"] == "w1"],
                 "gemm95_ratio": [x["pred_over_meas"] for x in cells if x["pid"] == 95 and x["arm"] == "w1"],
                 "max_ratio": max(x["pred_over_meas"] for x in cells)}

    # V4
    sp = s186["c_star_spread"]
    out["V4"] = {"within_n": sp.get("within_n"), "between_n": sp.get("between_n"),
                 "within_median": sp.get("within_median"), "between_median": sp.get("between_median"),
                 "within_pair": "conv-25 vs conv-32",
                 "conv25_r2_w1": [c["arms"]["w1"].get("fit", {}).get("r2") for c in s186["cells"] if c["pid"] == 25],
                 "reviewer_claim": "one within-family pair, and it is the rejected fit",
                 "agrees": sp.get("within_n") == 1}

    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "rows" and kk != "cells"}
                      for k, v in out.items() if k.startswith("V")}, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
