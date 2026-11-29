#!/usr/bin/env python3
"""s129 — M2 reference cards. CPU-only, reads committed artifacts only.

Emits one card per ok row of the 191-task map:
  declaration (harness scan + process defaults + shipped procedure),
  draw protocol, deviation at both gates for both procedures where measured,
  type_b flag sensitivity, type_a draw band where it exists,
  reference engine instance (top-1 dominance, plus measured engine where a
  restricted profile exists), verdict kind per MAP_ROW_SCHEMA.

Prereg: lab/s129_prereg.md (frozen pre-run).
"""
import json, os, hashlib, statistics, collections, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT_CARDS = os.path.join(RES, "s129_reference_cards.jsonl")
OUT_SUM = os.path.join(RES, "s129_summary.json")
SCAN = os.path.join(RES, "s129_harness_flag_scan.json")

SCAN_DATA = json.load(open(SCAN))
DECLARED = SCAN_DATA["hits"] > 0
DEFAULTS = SCAN_DATA["process_defaults"]
SHIPPED = SCAN_DATA["shipped_procedure"]


def load(name):
    rows = []
    with open(os.path.join(RES, name)) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def gate_block(d):
    if not isinstance(d, dict):
        return None
    return {"rho_ew": d.get("rho_ew"), "frac": d.get("frac"),
            "maxabs": d.get("maxabs"), "total": d.get("total")}


# ---- map rows -------------------------------------------------------------
map_rows = []
for name in ("s107_rekey_map.jsonl", "s107b_rekey_rest.jsonl"):
    for r in load(name):
        if r.get("status") == "ok":
            r["_src"] = name
            map_rows.append(r)
assert len(map_rows) == 191, len(map_rows)

# ---- draw bands -----------------------------------------------------------
band = collections.defaultdict(list)
_seen = set()
for src in ("s110_band.jsonl", "s109b_draw_boundary.jsonl"):
    for r in load(src):
        if r.get("status") != "ok":
            continue
        k = (r["level"], r["problem_id"], r.get("draw"), r.get("seed"))
        if k in _seen:          # 2/77 appears in both artifacts on identical draws
            continue
        _seen.add(k)
        band[(r["level"], r["problem_id"])].append(r)


def band_stats(cells):
    fracs = [float(c["strict"]["frac"] or 0.0) for c in cells]
    rhos = [float(c["strict"]["rho_ew"] or 0.0) for c in cells]
    n = len(fracs)
    mean_f = sum(fracs) / n
    cv_f = (statistics.pstdev(fracs) / mean_f) if mean_f > 0 else None
    mean_r = sum(rhos) / n
    cv_r = (statistics.pstdev(rhos) / mean_r) if mean_r > 0 else None
    exceed = sum(1 for x in rhos if x > 1.0)
    return {"n_draws": n, "mean_frac": mean_f, "cv_frac": cv_f,
            "min_frac": min(fracs), "max_frac": max(fracs),
            "mean_rho": mean_r, "cv_rho": cv_r,
            "exceed_rate": exceed / n, "n_exceed": exceed,
            "draw_axis": "task_instance_seed",
            "sources": sorted({("s110_band" if c["strict"]["total"] != 2048 else "s109b")
                               for c in cells})}


# ---- measured engine profiles --------------------------------------------
eng = {}
for r in load("s114_engine_relabel.jsonl"):
    if r.get("status") == "ok" and r.get("compute_name"):
        eng[(r["level"], r["problem_id"])] = {
            "name": r["compute_name"], "class": r.get("compute_class"),
            "share": r.get("compute_share"), "source": "s114_engine_relabel.jsonl"}
for r in load("s112_conv_profile.jsonl"):
    k = (r["level"], r["problem_id"])
    if r.get("status") == "ok" and r.get("draw") == 0 and r.get("conv_engine_present") and k not in eng:
        eng[k] = {"name": r.get("conv_top"), "class": r.get("label_whole"),
                  "share": r.get("conv_share"), "source": "s112_conv_profile.jsonl"}

# ---- cards ---------------------------------------------------------------
cards = []
for r in map_rows:
    k = (r["level"], r["problem_id"])
    A_strict, B_strict = gate_block(r.get("A_strict")), gate_block(r.get("B_strict"))
    A_bench, B_bench = gate_block(r.get("A_bench")), gate_block(r.get("B_bench"))
    a_reason = None
    if A_strict is None:
        a_reason = "procedure A not measured on this row (s107b measured B only)"
    type_b = {"a_b_bit_identical": r.get("A_B_bit_identical"),
              "rho_ratio_B_over_A": None}
    if A_strict and A_strict.get("rho_ew") and B_strict and B_strict.get("rho_ew") is not None:
        if A_strict["rho_ew"] > 0:
            type_b["rho_ratio_B_over_A"] = B_strict["rho_ew"] / A_strict["rho_ew"]
        else:
            type_b["rho_ratio_B_over_A"] = None if B_strict["rho_ew"] == 0 else float("inf")
    ta = band_stats(band[k]) if k in band else None
    if ta:
        if 0 < ta["exceed_rate"] < 1:
            kind, value = "rate", ta["exceed_rate"]
        elif ta["n_draws"] < 16 and 0.85 <= ta["mean_rho"] <= 1.30:
            kind, value = "unmeasured_rate", ta["exceed_rate"]
        else:
            kind, value = "label", bool(ta["exceed_rate"] == 1.0)
        rule = "label iff rho_ew>1 and exceed_rate==1 else rate; unmeasured_rate if n_draws<16 inside rho[0.85,1.30]"
    else:
        kind, value = "diagnostic", None
        rule = "rule 2: no draw band -> magnitude statement only"
    me = eng.get(k)
    card = {
        "task": {"level": r["level"], "problem_id": r["problem_id"], "name": r["name"]},
        "op_class": r.get("op_class"),
        "declaration": {
            "harness_declares_tf32": DECLARED,
            "scan": {"command": SCAN_DATA["command"], "rev": SCAN_DATA["rev"],
                     "hits": SCAN_DATA["hits"], "artifact": "results/s129_harness_flag_scan.json"},
            "process_defaults": DEFAULTS,
            "shipped_procedure": SHIPPED,
        },
        "draw_protocol": {
            "id": "s110", "seed": 0,
            "order": "get_init_inputs -> get_inputs -> Model(*init) -> inputs.cuda()",
            "provenance": ["lab/s107_rekey_map.py:137-140", "lab/s110_band.py:147-151",
                           "lab/s122d draw-protocol finding"],
        },
        "deviation": {
            "gate_1e-4": {"A": A_strict, "B": B_strict, "A_null_reason": a_reason},
            "gate_1e-2": {"A": A_bench, "B": B_bench, "A_null_reason": a_reason},
            "anchor": "chunked_fp64",
            "anchor_selfcheck_rel": r.get("k2_anchor_rel"),
            "ref_max_abs": r.get("ref_max_abs"),
            "n_elements": (B_strict or {}).get("total") if B_strict else None,
            "source": "results/" + r["_src"],
        },
        "type_b": type_b,
        "type_a": ta,
        "reference": {
            "label_B": r.get("label_B"), "top1_B": r.get("top1_B"),
            "label_basis": "profiler_top1_dominance",
            "measured_engine": me,
            "measured_engine_null_reason": None if me else
                "no engine-restricted profile on this row (s114 covers 15 blind rows, s112 covers 3 conv rows)",
        },
        "verdict": {"kind": kind, "value": value, "rule": rule},
        "scope": {"arch": "sm_120", "repo_rev": "423217d", "n_draws": (ta or {}).get("n_draws", 1),
                  "notes": "map row at draw 0; card is a re-presentation of committed rows"},
    }
    cards.append(card)

# ---- required-key check --------------------------------------------------
REQ = ["task", "op_class", "declaration", "draw_protocol", "deviation", "type_b",
       "type_a", "reference", "verdict", "scope"]
missing = [{"task": f"{c['task']['level']}/{c['task']['problem_id']}", "key": k}
           for c in cards for k in REQ if k not in c]
null_unlabeled = []
for c in cards:
    if c["deviation"]["gate_1e-4"]["B"] is None:
        null_unlabeled.append(f"{c['task']['level']}/{c['task']['problem_id']}:B_1e-4")
    if c["reference"]["measured_engine"] is None and not c["reference"]["measured_engine_null_reason"]:
        null_unlabeled.append(f"{c['task']['level']}/{c['task']['problem_id']}:engine")

# ---- aggregates ----------------------------------------------------------
ex_strict = [c for c in cards if (c["deviation"]["gate_1e-4"]["B"] or {}).get("rho_ew", 0) > 1.0]
ex_bench = [c for c in cards if (c["deviation"]["gate_1e-2"]["B"] or {}).get("rho_ew", 0) > 1.0]
kinds = collections.Counter(c["verdict"]["kind"] for c in cards)
by_class = collections.Counter(c["op_class"] for c in cards)

# Q3 draw-vs-flag
q3_rows = []
for c in cards:
    if not c["type_a"]:
        continue
    ta = c["type_a"]
    q3_rows.append({
        "task": f"{c['task']['level']}/{c['task']['problem_id']}",
        "op_class": c["op_class"], "n_draws": ta["n_draws"],
        "mean_frac": ta["mean_frac"], "cv_frac": ta["cv_frac"], "cv_rho": ta["cv_rho"],
        "exceed_rate": ta["exceed_rate"],
        "draw_dominated": (ta["cv_frac"] is not None and ta["cv_frac"] >= 0.20),
        "stable_zero": ta["mean_frac"] == 0.0,
        "a_b_bit_identical": c["type_b"]["a_b_bit_identical"],
    })
banded = len(q3_rows)
draw_dom = [r for r in q3_rows if r["draw_dominated"]]
conv_rows = [r for r in q3_rows if r["op_class"] in ("conv", "conv_transpose")]
conv_dom = [r for r in conv_rows if r["draw_dominated"]]
frac_dom = len(draw_dom) / banded if banded else 0.0

# flag sensitivity on the 85 s107 rows
flag_rows = [c for c in cards if c["deviation"]["gate_1e-4"]["A"] is not None]
bit_id = sum(1 for c in flag_rows if c["type_b"]["a_b_bit_identical"] is True)
ratios = [c["type_b"]["rho_ratio_B_over_A"] for c in flag_rows
          if isinstance(c["type_b"]["rho_ratio_B_over_A"], (int, float))]
flag_by_class = collections.defaultdict(lambda: {"n": 0, "bit_identical": 0, "ratios": []})
for c in flag_rows:
    g = flag_by_class[c["op_class"]]
    g["n"] += 1
    if c["type_b"]["a_b_bit_identical"] is True:
        g["bit_identical"] += 1
    rr = c["type_b"]["rho_ratio_B_over_A"]
    if isinstance(rr, (int, float)):
        g["ratios"].append(rr)

summary = {
    "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "prereg": "lab/s129_prereg.md",
    "n_cards": len(cards),
    "coverage": {"required_keys_missing": missing, "null_unlabeled": null_unlabeled,
                 "ok": not missing and not null_unlabeled},
    "declaration": {"harness_declares_tf32": DECLARED, "hits": SCAN_DATA["hits"],
                    "process_defaults": DEFAULTS, "shipped_procedure": SHIPPED,
                    "branch": "DECLARATION_ABSENT" if not DECLARED else "DECLARATION_PRESENT"},
    "Q4_count": {"strict_1e-4": len(ex_strict), "bench_1e-2": len(ex_bench),
                 "s111_expected": {"strict": 83, "bench": 2},
                 "reproduced": len(ex_strict) == 83 and len(ex_bench) == 2},
    "Q5_kinds": dict(kinds),
    "class_counts": dict(by_class),
    "Q3": {"banded_rows": banded, "draw_dominated": len(draw_dom),
           "fraction": frac_dom, "conv_rows": len(conv_rows),
           "conv_draw_dominated": len(conv_dom),
           "conv_fraction": (len(conv_dom) / len(conv_rows)) if conv_rows else None,
           "branch": "DRAW_DOMINATED" if frac_dom >= 0.5 else "FLAG_DOMINATED",
           "gate_flipping_rows": [r["task"] for r in q3_rows if 0 < r["exceed_rate"] < 1],
           "gate_flipping_n": sum(1 for r in q3_rows if 0 < r["exceed_rate"] < 1),
           "gate_flipping_fraction": (sum(1 for r in q3_rows if 0 < r["exceed_rate"] < 1) / banded) if banded else None,
           "gate_flipping_by_class": dict(collections.Counter(
               r["op_class"] for r in q3_rows if 0 < r["exceed_rate"] < 1)),
           "note": "frozen Q3 bar scores CV of strict-gate frac (magnitude swing); gate_flipping is a declared diagnostic for whether the verdict itself moves across draws",
           "rows": q3_rows},
    "flag_sensitivity": {"rows_with_A": len(flag_rows), "bit_identical": bit_id,
                         "by_class": {k: {"n": v["n"], "bit_identical": v["bit_identical"],
                                          "ratio_min": min(v["ratios"]) if v["ratios"] else None,
                                          "ratio_max": max(v["ratios"]) if v["ratios"] else None}
                                      for k, v in flag_by_class.items()}},
}

with open(OUT_CARDS, "w") as f:
    for c in cards:
        f.write(json.dumps(c) + "\n")
with open(OUT_SUM, "w") as f:
    json.dump(summary, f, indent=1)

h = hashlib.sha256(open(OUT_CARDS, "rb").read()).hexdigest()
summary["cards_sha256"] = h
with open(OUT_SUM, "w") as f:
    json.dump(summary, f, indent=1)

print(json.dumps({k: summary[k] for k in ("n_cards", "coverage", "declaration", "Q4_count",
                                          "Q5_kinds", "Q3")}, indent=1)[:6000])
print("cards_sha256", h)
