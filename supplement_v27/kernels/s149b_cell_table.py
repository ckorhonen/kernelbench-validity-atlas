#!/usr/bin/env python
"""s149b — one authoritative cell table covering EVERY "<n>/56" figure the prose states.

PREREG (frozen in this docstring before execution; supersedes s149's narrower scope, which the
prose-binding auditor s150 showed was incomplete: 38 of 159 figures were unbound because the table
covered only four estimand classes).

Scope: every figure of the form n/56 that appears in MANUSCRIPT.md or DETAIL_SECTIONS.md must map to
a named cell here, or be listed in the declared non-cell exceptions. Cell ids are
<estimand>.<transition_or_reference>.<policy>.<pool>. Namespaces:
  intervention.*  — a reference realization change under a fixed policy. These ARE reference
                    interventions and may be cited as such.
  rvf.*           — rows where policy R and policy F select different arms at a FIXED reference.
                    These are NOT reference interventions; citing one as an intervention is the
                    round-23 defect.
  diagnostic.*    — policy-internal outcome counts at a fixed reference (selected-failing,
                    pool-empty, failing-fallback-despite-pass).
  pool.*          — admissible-set membership counts, with pool named.
  baseline.*      — the baseline / comparator arm pass counts per reference.
  derived.*       — arithmetic combinations of the above, with the arithmetic stated and asserted.

Every cell is READ from a committed artifact; derived cells are computed from other cells and
asserted against the artifact value where one exists. No cell is transcribed from prose.

Sources: lab/results/s147_reference_intervention.json (both policies, all transitions, A1-A4),
         lab/results/s145_delivery_summary.json (per-reference policy diagnostics),
         lab/results/s145b_authoritative_table.json (pass counts, pool emptiness),
         lab/results/s146_estimand_recompute.json (membership both pools, flips).

Exit 0 = all cells sourced and every consistency check passes.
Output: results/s149b_cell_table.json
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _kb_res_dir(here):
    for cand in (os.path.join(here, "results"), os.path.join(os.path.dirname(here), "results")):
        if os.path.isdir(cand):
            return cand
    return os.path.join(here, "results")


RES = _kb_res_dir(HERE)


def load(name):
    for base in (RES, os.path.join(ROOT, "results")):
        p = os.path.join(base, name)
        if os.path.exists(p):
            return json.load(open(p))
        if os.path.exists(p + ".gz"):
            import gzip
            return json.load(gzip.open(p + ".gz", "rt"))
    raise SystemExit("missing artifact: %s" % name)


s147 = load("s147_reference_intervention.json")
s145 = load("s145_delivery_summary.json")
s145b = load("s145b_authoritative_table.json")
s146 = load("s146_estimand_recompute.json")

cells = {}
failures = []
checks = {}


def put(cid, estimand, transition, policy, pool, value, source, namespace):
    if value is None:
        failures.append("unsourced: %s (%s)" % (cid, source))
        return
    cells[cid] = {"estimand": estimand, "transition": transition, "policy": policy, "pool": pool,
                  "value": value, "source": source, "namespace": namespace}


# --- intervention cells: both policies, all three transitions, A1-A4 ---
A = s147["A_reference_intervention"]
for pol_key, pol in (("policy_R", "R"), ("policy_F", "F")):
    blk_pol = A.get(pol_key) or {}
    for tr_key, tr in (("def->ieee", "def_to_ieee"), ("def->64", "def_to_64"), ("ieee->64", "ieee_to_64")):
        b = blk_pol.get(tr_key) or {}
        base = "%s.%s" % (tr, pol)
        put("intervention.selection_state_change.%s.full12" % base, "selection_state_change", tr, pol, "full12",
            b.get("A1_selection_state_changed"), "s147.%s.%s.A1" % (pol_key, tr_key), "intervention")
        put("intervention.arm_change_valid_both.%s.full12" % base, "arm_change_valid_both", tr, pol, "full12",
            b.get("A2_arm_changed_among_rows_valid_under_both"), "s147.%s.%s.A2" % (pol_key, tr_key), "intervention")
        put("intervention.arm_change_denominator.%s.valid_both" % base, "arm_change_denominator", tr, pol, "valid_both",
            b.get("A2_denominator_rows_valid_under_both"), "s147.%s.%s.A2_denominator" % (pol_key, tr_key), "intervention")
        put("intervention.loss_of_delivery.%s.full12" % base, "loss_of_delivery", tr, pol, "full12",
            b.get("A3_transitions_to_no_valid_delivery"), "s147.%s.%s.A3_to_none" % (pol_key, tr_key), "intervention")
        put("intervention.gain_of_delivery.%s.full12" % base, "gain_of_delivery", tr, pol, "full12",
            b.get("A3_transitions_from_none_to_valid"), "s147.%s.%s.A3_from_none" % (pol_key, tr_key), "intervention")

# --- rvf cells: from s147's own B_policy_comparison (authoritative, with its note) ---
for ref, key in (("def", "def"), ("ieee", "ieee"), ("64", "64")):
    b = s147["B_policy_comparison"].get(key) or {}
    put("rvf.selection_differs.%s.full12" % ref, "rvf_disagreement", "fixed_reference", "R_vs_F", "full12",
        b.get("rows_where_R_and_F_select_different_arm"), "s147.B_policy_comparison.%s" % key, "rvf")

# --- diagnostic cells: policy-internal outcomes at fixed references ---
for ref, key in (("def", "def_flags"), ("ieee", "ieee_tf32off"), ("64", "anchor64")):
    b = s145.get(key) or {}
    put("diagnostic.selected_failing.%s.full12" % ref, "selected_failing", "fixed_reference", "R", "full12",
        b.get("restricted_selected_failing"), "s145.%s.restricted_selected_failing" % key, "diagnostic")
    put("diagnostic.pool_empty.%s.full12" % ref, "pool_empty", "fixed_reference", "R", "full12",
        b.get("pool_empty"), "s145.%s.pool_empty" % key, "diagnostic")
    put("diagnostic.failing_fallback_despite_pass.%s.full12" % ref, "failing_fallback_despite_pass",
        "fixed_reference", "R", "full12", b.get("failing_fallback_despite_pass"),
        "s145.%s.failing_fallback_despite_pass" % key, "diagnostic")

# --- pool cells: membership and hand-pool emptiness ---
for ref, key in (("def", "def"), ("ieee", "ieee"), ("64", "64")):
    b = s145b.get(key) or {}
    put("pool.hand_pool_empty.%s.hand10" % ref, "hand_pool_empty", "fixed_reference", "none", "hand10",
        b.get("hand_pool_empty"), "s145b.%s.hand_pool_empty" % key, "pool")
    put("pool.all_pool_empty.%s.full12" % ref, "all_pool_empty", "fixed_reference", "none", "full12",
        b.get("all_pool_empty"), "s145b.%s.all_pool_empty" % key, "pool")
    pc = b.get("pass_counts") or {}
    put("baseline.pass.%s.baseline_arm" % ref, "baseline_pass", "fixed_reference", "none", "baseline_arm",
        pc.get("torch"), "s145b.%s.pass_counts.torch" % key, "baseline")
    put("comparator.pass.%s.comparator_arm" % ref, "comparator_pass", "fixed_reference", "none", "comparator_arm",
        pc.get("torch_cmp"), "s145b.%s.pass_counts.torch_cmp" % key, "baseline")

f1 = s146["finding1"]
for tr_key, tr in (("fp64", "def_to_64"), ("tf32-off", "def_to_ieee")):
    b = f1.get(tr_key) or {}
    put("pool.membership_change.%s.full12" % tr, "membership_change", tr, "none", "full12",
        b.get("full_pool_set_change"), "s146.finding1.%s.full_pool_set_change" % tr_key, "pool")
    put("pool.membership_change.%s.hand10" % tr, "membership_change", tr, "none", "hand10",
        b.get("hand_pool_set_change"), "s146.finding1.%s.hand_pool_set_change" % tr_key, "pool")
    put("pool.arm_verdict_flips.%s.full12" % tr, "arm_verdict_flips", tr, "none", "full12",
        b.get("verdict_flips"), "s146.finding1.%s.verdict_flips" % tr_key, "pool")

# --- derived cell: the prose's "remaining 10/56 requires the anchor" ---
a1 = cells.get("intervention.arm_change_valid_both.def_to_64.R.full12", {}).get("value")
a2 = cells.get("intervention.arm_change_valid_both.def_to_ieee.R.full12", {}).get("value")
if a1 is not None and a2 is not None:
    put("derived.anchor_only_arm_change.def_to_64.R.full12", "anchor_only_arm_change", "def_to_64", "R", "full12",
        a1 - a2, "derived: s147 policy_R def->64 A2 minus def->ieee A2 (=%d-%d)" % (a1, a2), "derived")
    checks["D1_anchor_only_is_10"] = (a1 - a2 == 10)
    if a1 - a2 != 10:
        failures.append("D1: anchor-only arm change is %d, prose states 10" % (a1 - a2))

# --- consistency checks for the round-22/23 defects ---
c1 = cells.get("intervention.selection_state_change.def_to_64.F.full12", {}).get("value")
checks["C1_F_def64_selection_is_52"] = (c1 == 52)
if c1 != 52:
    failures.append("C1: policy F def->64 selection-state change is %r, expected 52" % c1)
checks["C2_32_is_rvf_not_intervention"] = (cells.get("rvf.selection_differs.64.full12", {}).get("value") == 32)
if cells.get("rvf.selection_differs.64.full12", {}).get("value") != 32:
    failures.append("C2: rvf 64 disagreement != 32")
checks["C3_membership_pools_named"] = (cells.get("pool.membership_change.def_to_64.full12", {}).get("value") == 52
                                       and cells.get("pool.membership_change.def_to_64.hand10", {}).get("value") == 48)
if not checks["C3_membership_pools_named"]:
    failures.append("C3: membership full12/hand10 not 52/48")
checks["C4_R_and_F_distinct"] = (cells.get("intervention.selection_state_change.def_to_64.R.full12", {}).get("value") == 52
                                 and cells.get("intervention.arm_change_valid_both.def_to_64.R.full12", {}).get("value") == 21)
if not checks["C4_R_and_F_distinct"]:
    failures.append("C4: policy R def->64 A1/A2 not 52/21")
checks["C5_every_cell_sourced"] = all(c["source"] for c in cells.values())
# Q1 (reflection NkA-G_BIw3ByoWZ9): every cell must carry the full quadruple
# (estimand, transition=reference realization, policy, pool=population) non-empty. This is the
# estimand-keyed requirement: a figure that lacks any component cannot be matched to a sentence.
_missing_q = {cid: [f for f in ("estimand", "transition", "policy", "pool")
                    if not str(c.get(f) or "").strip()] for cid, c in cells.items()}
_missing_q = {k: v for k, v in _missing_q.items() if v}
checks["Q1_quadruple_complete"] = not _missing_q
if _missing_q:
    failures.append("Q1: cells missing a quadruple component: %s" % sorted(_missing_q)[:5])

values56 = set()
for c in cells.values():
    v = c.get("value")
    if isinstance(v, int):
        values56.add("%d/56" % v)

out = {
    "prereg": "this docstring, frozen before execution",
    "date": "2026-12-03",
    "n_cells": len(cells),
    "distinct_values_56": sorted(int(v.split("/")[0]) for v in values56),
    "cells": cells,
    "checks": checks,
    "failures": failures,
    "verdict": "CELL_TABLE_CONSISTENT" if not failures else "CELL_TABLE_INCONSISTENT",
}
with open(os.path.join(RES, "s149b_cell_table.json"), "w") as f:
    json.dump(out, f, indent=1, sort_keys=True)

print(json.dumps({"n_cells": len(cells), "values": out["distinct_values_56"], "checks": checks,
                  "failures": failures, "verdict": out["verdict"]}, indent=1))
sys.exit(0 if not failures else 1)
