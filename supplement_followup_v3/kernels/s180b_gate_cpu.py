#!/usr/bin/env python
"""s180b_gate_cpu.py — C2/C3 of the s180 prereg: the class-keyed test and the label-integrity check, on
committed rows only (no GPU, no new measurement).

PREREG (frozen before execution).
Population: s105c_map_join.csv, 200 rows, engine_class as recorded by s105b, matched_kernel strings as
recorded by s105b. Gates: 1e-4 (strict) and 1e-2 (bench) as recorded; the count at 1e-3 comes from s180.
Quantities:
  Q1 per-class exceedance rate at 1e-4 with Wilson 95% CI (n = class size, k = rows with frac_strict > 0).
  Q2 within-class family spread: rate per (class, op_class) cell, max-min across cells with n >= 5.
  Q3 label integrity: re-classify each exceeding row's matched_kernel with the s168b-corrected classifier
     (tf32/tensorop/1688/16816/xmma first; then simt/sgemm; then dgrad/wgrad; else OTHER) and report the
     confusion against the s105b label. The six rows labelled OTHER are the ones the conjecture must explain.
Frozen scoring:
  K1 SIMT falsifier: FP32_SIMT-class median frac_strict > 0.02 => the two-class split is falsified.
  K2 label-not-key: class separation <= within-class family spread => the class label is not the key.
  K3 decade: the collapse gate differing by more than one decade between classes => task-keyed.
  C3 verdict: if every exceeding row's recorded kernel carries a tensor-core marker, the 6 OTHER labels are
     classifier defects and the class statement holds on the relabelled population; if any exceeding row is
     genuinely SIMT, the conjecture is refuted on that row and the class statement is demoted to a rate.
"""
import csv, json, os, statistics as st
from collections import defaultdict

LAB = os.path.expanduser("~/rstation/kernelbench/lab")
MAP = os.path.join(LAB, "results", "s105c_map_join.csv")
ENG = os.path.join(LAB, "results", "s105b_map_engine_class.jsonl")
OUT = os.path.join(LAB, "results", "s180b_gate_cpu.json")


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def classify(name):
    n = name.lower()
    if "tf32" in n or "tensorop" in n or "1688" in n or "16816" in n or "xmma" in n:
        return "TF32_TENSOROP"
    if "simt" in n or "sgemm" in n:
        return "FP32_SIMT"
    if "dgrad" in n or "wgrad" in n:
        return "DGRAD_OTHER"
    return "OTHER"


def main():
    rows = list(csv.DictReader(open(MAP)))
    eng = {}
    for line in open(ENG):
        d = json.loads(line)
        eng[str(d["problem_id"])] = d
    out = {"n_rows": len(rows), "classes": {}, "cells": {}, "label_integrity": {}, "kills": {}}
    per_class = defaultdict(lambda: {"n": 0, "k": 0, "fracs": []})
    cells = defaultdict(lambda: {"n": 0, "k": 0})
    for r in rows:
        ec = r["engine_class"]
        exceed = r["exceed_strict"] == "True"
        per_class[ec]["n"] += 1
        per_class[ec]["k"] += int(exceed)
        per_class[ec]["fracs"].append(float(r["frac_strict"]))
        cells[(ec, r["op_class"])]["n"] += 1
        cells[(ec, r["op_class"])]["k"] += int(exceed)
    for ec, v in per_class.items():
        out["classes"][ec] = {"n": v["n"], "k": v["k"], "rate": round(v["k"] / v["n"], 4),
                              "wilson95": wilson(v["k"], v["n"]),
                              "median_frac": round(st.median(v["fracs"]), 6),
                              "max_frac": round(max(v["fracs"]), 6)}
    spreads = {}
    for ec in per_class:
        rates = [c["k"] / c["n"] for (e, oc), c in cells.items() if e == ec and c["n"] >= 5]
        if len(rates) >= 2:
            spreads[ec] = round(max(rates) - min(rates), 4)
    out["within_class_family_spread"] = spreads
    for (ec, oc), c in sorted(cells.items()):
        if c["n"] >= 5:
            out["cells"]["%s|%s" % (ec, oc)] = {"n": c["n"], "k": c["k"], "rate": round(c["k"] / c["n"], 4)}
    # label integrity on exceeding rows
    conf = defaultdict(int)
    detail = []
    for r in rows:
        if r["exceed_strict"] != "True":
            continue
        d = eng.get(r["problem_id"], {})
        kern = d.get("matched_kernel") or ""
        rec = classify(kern) if kern else "NO_KERNEL_RECORDED"
        conf[(r["engine_class"], rec)] += 1
        detail.append({"problem_id": int(r["problem_id"]), "name": r["name"], "s105b": r["engine_class"],
                       "recoded": rec, "kernel": kern[:160], "frac": float(r["frac_strict"])})
    out["label_integrity"] = {"confusion": {"%s->%s" % k: v for k, v in conf.items()},
                              "exceeding_rows": detail,
                              "n_exceeding": len(detail),
                              "n_recoded_tensorop": sum(1 for x in detail if x["recoded"] == "TF32_TENSOROP"),
                              "n_recoded_not_tensorop": sum(1 for x in detail if x["recoded"] != "TF32_TENSOROP")}
    simt = out["classes"].get("FP32_SIMT", {})
    out["kills"]["K1_SIMT_FALSIFIER"] = bool(simt.get("median_frac", 0) > 0.02)
    sep = out["classes"]["TF32_TENSOROP"]["rate"] - max(
        [out["classes"][c]["rate"] for c in out["classes"] if c != "TF32_TENSOROP"] or [0])
    out["class_separation"] = round(sep, 4)
    out["kills"]["K2_LABEL_NOT_KEY"] = bool(sep <= max(spreads.values() or [0]))
    out["kills"]["C3_VERDICT"] = ("CLASSIFIER_DEFECT" if out["label_integrity"]["n_recoded_not_tensorop"] == 0
                                  else "CLASS_STATEMENT_DEMOTED")
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("classes", "within_class_family_spread", "class_separation",
                                         "kills")}, indent=1))
    print("confusion", out["label_integrity"]["confusion"])
    for x in detail:
        if x["recoded"] != "TF32_TENSOROP":
            print("NON-TENSOROP:", x["problem_id"], x["s105b"], x["recoded"], x["frac"], x["kernel"][:90])


if __name__ == "__main__":
    main()
