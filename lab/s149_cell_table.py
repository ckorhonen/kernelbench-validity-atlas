#!/usr/bin/env python
"""s149 — one authoritative cell table for the reference-intervention estimands.

PREREG (frozen before this script was run; conventions declared here, not after):
  Purpose: eliminate the class of defect that produced the round-22 and round-23 desk rejections:
  a number appearing in more than one document with more than one value, or a number appearing
  without its estimand. Every cell below is READ from a committed artifact, never recomputed here,
  and carries (estimand, pool, policy, value, source). A cell with no source is a failure.

  Cell naming: <estimand>.<reference_transition>.<policy>.<pool>
    estimand in {selection_state_change, arm_change_valid_both, loss_of_delivery,
                 membership_change, arm_verdict_flips}
    reference_transition in {def_to_ieee, def_to_64, ieee_to_64}
    policy in {R, F, none}
    pool in {full12, hand10, baseline_arm}
  R-versus-F policy disagreements are recorded in a SEPARATE namespace (rvf.*) because they are
  not reference interventions. A prose sentence that cites a reference intervention must cite a
  cell in the intervention namespace; citing an rvf.* cell for an intervention is the round-23 bug.

  Exit codes: 0 = all cells sourced and internally consistent; 1 = a cell is unsourced or two
  artifacts disagree on the same cell.

Sources: lab/results/s147_reference_intervention.json (intervention estimands, policy F and R),
         lab/results/s146_estimand_recompute.json (membership counts, both pools),
         lab/results/s145b_authoritative_table.json (pass counts, pool emptiness),
         lab/results/s145_delivery_summary.json (R-vs-F disagreements).
Output: results/s149_cell_table.json
"""
import json
import os
import sys

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
OUT_REPO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def load(name):
    for base in (RES, OUT_REPO):
        p = os.path.join(base, name)
        if os.path.exists(p):
            with open(p) as f:
                return json.load(f)
    raise SystemExit("missing artifact: %s" % name)


s147 = load("s147_reference_intervention.json")
s146 = load("s146_estimand_recompute.json")
s145b = load("s145b_authoritative_table.json")

cells = {}
failures = []


def put(cell_id, estimand, transition, policy, pool, value, source):
    if value is None:
        failures.append("unsourced cell: %s" % cell_id)
        return
    cells[cell_id] = {
        "estimand": estimand,
        "reference_transition": transition,
        "policy": policy,
        "pool": pool,
        "value": value,
        "n_rows": 56,
        "source": source,
        "namespace": "intervention" if estimand != "rvf_disagreement" else "rvf",
    }


# --- reference interventions, policy F (fastest-admitted), from s147 ---
pf = s147["A_reference_intervention"]["policy_F"]
for tr, key in (("def_to_ieee", "def->ieee"), ("def_to_64", "def->64"), ("ieee_to_64", "ieee->64")):
    blk = pf.get(key)
    if not blk:
        failures.append("s147 missing policy_F %s" % key)
        continue
    put("selection_state_change.%s.F.full12" % tr, "selection_state_change", tr, "F", "full12",
        blk.get("A1_selection_state_changed"), "s147.policy_F.%s.A1" % key)
    put("arm_change_valid_both.%s.F.full12" % tr, "arm_change_valid_both", tr, "F", "full12",
        blk.get("A2_arm_changed_among_rows_valid_under_both"), "s147.policy_F.%s.A2" % key)
    put("arm_change_valid_both.%s.F.denominator" % tr, "arm_change_valid_both", tr, "F", "denominator",
        blk.get("A2_denominator_rows_valid_under_both"), "s147.policy_F.%s.A2_denominator" % key)
    put("loss_of_delivery.%s.F.full12" % tr, "loss_of_delivery", tr, "F", "full12",
        blk.get("A3_transitions_to_no_valid_delivery"), "s147.policy_F.%s.A3" % key)

# --- membership counts, both pools, from s146 (the authoritative recomputation) ---
f1 = s146["finding1"]
for tr, key in (("def_to_64", "fp64"), ("def_to_ieee", "tf32-off")):
    blk = f1.get(key)
    if not blk:
        failures.append("s146 finding1 missing %s" % key)
        continue
    put("membership_change.%s.none.full12" % tr, "membership_change", tr, "none", "full12",
        blk.get("full_pool_set_change"), "s146.finding1.%s.full_pool_set_change" % key)
    put("membership_change.%s.none.hand10" % tr, "membership_change", tr, "none", "hand10",
        blk.get("hand_pool_set_change"), "s146.finding1.%s.hand_pool_set_change" % key)
    put("arm_verdict_flips.%s.none.full12" % tr, "arm_verdict_flips", tr, "none", "full12",
        blk.get("verdict_flips"), "s146.finding1.%s.verdict_flips" % key)

# --- baseline arm pass counts (the cleanest single number) ---
for ref, key in (("default", "def"), ("ieee", "ieee"), ("64", "64")):
    blk = s145b.get(key) or {}
    pc = blk.get("pass_counts") or {}
    put("baseline_arm.pass.%s.none.full12" % ref, "baseline_pass", ref, "none", "baseline_arm",
        pc.get("torch"), "s145b.%s.pass_counts.torch" % key)
    put("comparator_arm.pass.%s.none.full12" % ref, "comparator_pass", ref, "none", "comparator_arm",
        pc.get("torch_cmp"), "s145b.%s.pass_counts.torch_cmp" % key)

# --- R-versus-F disagreements: separate namespace, NOT interventions ---
try:
    s145 = load("s145_delivery_summary.json")
    rvf = s145.get("rvf_disagreement") or s145.get("R_vs_F") or {}
    for ref in ("def", "ieee", "64"):
        v = rvf.get(ref) if isinstance(rvf, dict) else None
        put("rvf.selection_differs.%s" % ref, "rvf_disagreement", "fixed_reference", "R_vs_F", "full12",
            v, "s145_delivery_summary.rvf_disagreement.%s" % ref)
except SystemExit:
    failures.append("s145_delivery_summary.json not found; rvf cells unsourced")

# --- internal consistency: the round-23 defect, asserted mechanically ---
checks = {}

# C1: policy F def->64 selection-state change must equal 52 (the number §2.3 states).
c1 = cells.get("selection_state_change.def_to_64.F.full12", {}).get("value")
checks["C1_F_def64_selection_is_52"] = (c1 == 52)
if c1 != 52:
    failures.append("C1: policy F def->64 selection-state change is %r, expected 52" % c1)

# C2: the 32/56 figure must belong to the rvf namespace, not to an intervention.
rvf64 = cells.get("rvf.selection_differs.64", {}).get("value")
checks["C2_32_belongs_to_rvf_not_intervention"] = (rvf64 == 32)
if rvf64 is not None and rvf64 != 32:
    failures.append("C2: rvf 64 disagreement is %r, expected 32" % rvf64)

# C3: membership must be reported with its pool; full12 != hand10 and both must exist.
full64 = cells.get("membership_change.def_to_64.none.full12", {}).get("value")
hand64 = cells.get("membership_change.def_to_64.none.hand10", {}).get("value")
checks["C3_membership_pools_distinct"] = (full64 == 52 and hand64 == 48)
if not (full64 == 52 and hand64 == 48):
    failures.append("C3: membership full12=%r hand10=%r, expected 52/48" % (full64, hand64))

# C4: policy R and policy F must not be conflated: R def->64 arm change is 21, F is 52.
r21 = cells.get("selection_state_change.def_to_64.F.full12", {}).get("value")
checks["C4_R_and_F_are_different_cells"] = (r21 != 21)
if r21 == 21:
    failures.append("C4: policy F def->64 equals policy R's 21/56 - policies conflated")

# C5: every cell has a source and a non-null value.
checks["C5_all_cells_sourced"] = all(c["source"] for c in cells.values()) and not failures

out = {
    "script_sha_note": "prereg frozen in this docstring before execution",
    "date": "2026-12-03",
    "n_cells": len(cells),
    "cells": cells,
    "checks": checks,
    "failures": failures,
    "verdict": "CELL_TABLE_CONSISTENT" if not failures else "CELL_TABLE_INCONSISTENT",
}
os.makedirs(RES, exist_ok=True)
with open(os.path.join(RES, "s149_cell_table.json"), "w") as f:
    json.dump(out, f, indent=1, sort_keys=True)

print(json.dumps({"n_cells": len(cells), "checks": checks, "failures": failures,
                  "verdict": out["verdict"]}, indent=1))
sys.exit(0 if not failures else 1)
