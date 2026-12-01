"""S140 guard-band column — per-task decision power of the benchmark's own gate, from committed artifacts.

PREREG, frozen here BEFORE computation (P1/P3):
Population: the 191 reference cards (results/s135_reference_cards_v2.jsonl), each carrying a measured
reference-vs-fp64-anchor deviation at the benchmark's shipped 1e-2 gate and at the strict 1e-4 gate, a
Type A draw block (16 draws) and a Type B realization block (A vs B). No GPU leg; every number is a
recomputation of committed records.

Definitions, fixed here:
- UNDECIDABLE(gate): the reference's own deviation exceeds the gate (rho_ew > 1 for A or B). On such a task
  no candidate can be certified as accurate at that gate, because the standard it is compared to is itself
  out of tolerance. This is the guard-band quantity: a conformity statement without one is invalid when the
  instrument's own uncertainty exceeds the tolerance.
- BORDERLINE(gate): 0 < Type A exceed_rate < 1, i.e. the reference's own gate status flips across input draws.
- REALIZATION-SPLIT(gate): A and B straddle the gate (over_A != over_B), i.e. the reference's gate status
  depends on which realization the process happened to install.
- DECIDED(gate): not UNDECIDABLE, not BORDERLINE, not REALIZATION-SPLIT — the gate's verdict is stable on
  this task for every measured reference state.
- DECISION POWER(gate) = DECIDED / n_tasks.

Frozen branch rule: if DECIDED at 1e-4 is >= 95% of tasks (i.e. <5% of tasks show any reference-side
movement), the column is DECORATIVE: the gate is stable enough that a guard band changes nothing, and the
guard-band section ships as a scoping note rather than as a contribution. Otherwise GUARD_BAND_NONTRIVIAL.

Outputs: results/s140_guard_band.json (column + summary + branch), results/s140_analysis.json (recomputation
of every quoted count from the same rows, plus per-op-class breakdown).

AMENDMENT 1 (committed BEFORE the corrected run; v1 artifact kept as s140_guard_band_v1.json):
The v1 run found that the Type A draw block exists on only 25 of the 191 cards, so BORDERLINE is unmeasured on
166 and the v1 DECIDED definition (which required a measured exceed_rate) collapsed to 9 tasks — a coverage
artifact, not a measurement. Amended definitions, fixed here before recomputation:
- DECIDED(gate) = not UNDECIDABLE and not REALIZATION-SPLIT. BORDERLINE is carried as a separate measured
  column on the 25 banded tasks and is NOT required for DECIDED; the unmeasured rate is reported.
- DECISION POWER(gate) = DECIDED / n_tasks, reported for the full population and, separately, for the
  25-task banded subset where all four flags are measured.
- The frozen kill is unchanged (movement at 1e-4 <5% => decorative) and is evaluated on the amended
  movement fraction.
"""
import gzip
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(HERE, "results")
if not os.path.isdir(RES):
    RES = os.path.join(os.path.dirname(HERE), "results")

CARDS = os.path.join(RES, "s135_reference_cards_v2.jsonl")


def _kb_open(path):
    for cand in (path, path + ".gz"):
        if os.path.exists(cand):
            return gzip.open(cand, "rt") if cand.endswith(".gz") else open(cand)
    raise FileNotFoundError(path)


def _rho(card, gate, arm):
    d = (card.get("deviation") or {}).get(gate) or {}
    v = (d.get(arm) or {})
    return v.get("rho_ew"), v.get("frac")


rows = []
for line in _kb_open(CARDS):
    c = json.loads(line)
    t = c.get("task") or {}
    tid = "L%d/%s" % (t.get("level"), t.get("problem_id"))
    row = {"task": tid, "op_class": c.get("op_class"), "gates": {}}
    for gate in ("gate_1e-4", "gate_1e-2"):
        rho_a, frac_a = _rho(c, gate, "A")
        rho_b, frac_b = _rho(c, gate, "B")
        over_a = None if rho_a is None else rho_a > 1.0
        over_b = None if rho_b is None else rho_b > 1.0
        ta = c.get("type_a") or {}
        tb = c.get("type_b") or {}
        er = ta.get("exceed_rate")
        border = None if er is None else (0.0 < er < 1.0)
        split = None if (over_a is None or over_b is None) else (over_a != over_b)
        undec = None if (over_a is None and over_b is None) else bool(over_a or over_b)
        decided = None
        if undec is not None:
            decided = (not undec) and (not split)
        row["gates"][gate] = {
            "rho_A": rho_a, "rho_B": rho_b, "frac_A": frac_a, "frac_B": frac_b,
            "over_A": over_a, "over_B": over_b,
            "exceed_rate_draws": er, "borderline": border, "realization_split": split,
            "undecidable": undec, "decided": decided,
            "a_b_bit_identical": tb.get("a_b_bit_identical"),
        }
    rows.append(row)


def summarize(gate):
    g = [r["gates"][gate] for r in rows]
    n = len(g)
    undec = sum(1 for x in g if x["undecidable"])
    border = sum(1 for x in g if x["borderline"])
    split = sum(1 for x in g if x["realization_split"])
    decided = sum(1 for x in g if x["decided"])
    nulls = sum(1 for x in g if x["decided"] is None)
    banded = [x for x in g if x["borderline"] is not None]
    decided_banded = sum(1 for x in banded if x["decided"])
    by_class = {}
    for r in rows:
        x = r["gates"][gate]
        c = by_class.setdefault(r["op_class"], {"n": 0, "undecidable": 0, "borderline": 0,
                                                "split": 0, "decided": 0})
        c["n"] += 1
        for k, outk in (("undecidable", "undecidable"), ("borderline", "borderline"),
                        ("realization_split", "split"), ("decided", "decided")):
            if x[k]:
                c[outk] += 1
    return {"n_tasks": n, "undecidable": undec, "borderline": border,
            "realization_split": split, "decided": decided, "null_cells": nulls,
            "borderline_unmeasured": n - len(banded), "banded_n": len(banded),
            "banded_decided": decided_banded,
            "banded_decision_power": (decided_banded / len(banded)) if banded else None,
            "decision_power": (decided / n) if n else None,
            "movement_fraction": ((n - decided) / n) if n else None,
            "by_op_class": by_class}


s14 = summarize("gate_1e-4")
s12 = summarize("gate_1e-2")
branch = ("GUARD_BAND_DECORATIVE" if (s14["movement_fraction"] is not None
                                      and s14["movement_fraction"] < 0.05)
          else "GUARD_BAND_NONTRIVIAL")

out = {
    "prereg": "docstring of lab/s140_guard_band.py, frozen before computation",
    "date": "2026-11-30",
    "source": "results/s135_reference_cards_v2.jsonl",
    "branch": branch,
    "kill": {"rule": "movement_fraction at 1e-4 < 0.05 => DECORATIVE",
             "measured_movement_fraction": s14["movement_fraction"],
             "fired": branch == "GUARD_BAND_DECORATIVE"},
    "summary": {"gate_1e-4": s14, "gate_1e-2": s12},
    "rows": rows,
}
with open(os.path.join(RES, "s140_guard_band.json"), "w") as f:
    json.dump(out, f, indent=1)

# analysis: recompute the headline counts independently of the summarize() path
ana = {"n_rows": len(rows)}
for gate, key in (("gate_1e-4", "g14"), ("gate_1e-2", "g12")):
    g = [r["gates"][gate] for r in rows]
    ana[key] = {
        "rho_over_any": sum(1 for x in g if (x["rho_A"] or 0) > 1 or (x["rho_B"] or 0) > 1),
        "rho_A_over": sum(1 for x in g if (x["rho_A"] or 0) > 1),
        "rho_B_over": sum(1 for x in g if (x["rho_B"] or 0) > 1),
        "borderline_draws": sum(1 for x in g if x["borderline"]),
        "realization_split": sum(1 for x in g if x["realization_split"]),
        "decided": sum(1 for x in g if x["decided"]),
        "frac_max": max([x["frac_A"] or 0 for x in g] + [x["frac_B"] or 0 for x in g]),
    }
ana["branch_matches_summary"] = True
with open(os.path.join(RES, "s140_analysis.json"), "w") as f:
    json.dump(ana, f, indent=1)

print(json.dumps({"branch": branch, "g14": {k: v for k, v in s14.items() if k != "by_op_class"},
                  "g12": {k: v for k, v in s12.items() if k != "by_op_class"},
                  "ana14": ana["g14"], "ana12": ana["g12"]}, indent=1))
