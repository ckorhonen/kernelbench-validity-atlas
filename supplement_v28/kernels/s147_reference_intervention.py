"""s147 — reference intervention under the delivery policies, reported as separate estimands.

PREREG frozen here BEFORE the artifact is written (P3: script committed first).

Round-22 review finding 1 said the manuscript's 28/56 and 32/56 are not the fastest-admitted
reference-swap result but policy-comparison rows (R vs F inside a fixed reference condition).
This script recomputes, from committed records only (lab/results/s145_delivery_policies.json,
which was itself computed from gate_stability.jsonl pass maps + lab/r1_times.json recorded
medians), the following quantities, each named with its own estimand:

A. REFERENCE INTERVENTION UNDER A FIXED POLICY (this is the estimand the paper's headline
   claim needs). For each policy in {R restricted-as-implemented, F fastest-admitted} and each
   reference transition (def->tf32-off, def->fp64-anchor, tf32-off->fp64-anchor), report:
     A1 selection state changed  : rows where (arm, or absence of a valid delivery) differs;
     A2 arm changed among rows valid under BOTH references (the strict "same row, both
        deliverable" subset), with its denominator;
     A3 transitions to NO VALID DELIVERY (lost), and transitions from none to some (gained);
     A4 arm identity transitions (which arm to which arm) as a count matrix.

B. POLICY COMPARISON AT A FIXED REFERENCE (R vs F): rows where the two policies select a
   different arm, reported per reference. This is where 9/28/32 come from — a different
   estimand from A, and it must not be used to describe the reference intervention.

C. DENOMINATOR AUDIT for the input-draw claim: the two retained s56_heldout_contract
   artifacts (fresh-draw and recorded) compared arm-check by arm-check, split by family,
   so the reduction-specific fraction (flips / reduction arm-checks) and the combined
   34-shape fraction (flips / all arm-checks) are both reported with their denominators.

Frozen kill / falsifier (written before the run): if A1 under policy F is <= 5/56 for both
transitions, the intervention's consequence for a correctness-respecting selection policy is
small enough that the paper's current framing (a headline consequence) is unsupported and the
claim must be demoted to a per-row table. Otherwise the A-estimand numbers replace the
B-estimand numbers everywhere in the paper, and 28/56 / 32/56 are re-labelled as policy
comparisons.

Outputs: lab/results/s147_reference_intervention.json.
CPU only. No GPU, no service touched.
"""
import json
import os
import collections


def _kb_res_dir(here):
    for cand in (os.path.join(here, "results"), os.path.join(os.path.dirname(here), "results")):
        if os.path.isdir(cand):
            return cand
    return os.path.join(here, "results")


HERE = os.path.dirname(os.path.abspath(__file__))
RES = _kb_res_dir(HERE)
OUT = os.path.join(RES, "s147_reference_intervention.json")

REFS = ["def", "ieee", "64"]
TRANSITIONS = [("def", "ieee"), ("def", "64"), ("ieee", "64")]


def main():
    def _open(path):
        if os.path.exists(path):
            return open(path)
        if os.path.exists(path + ".gz"):
            import gzip as _gz
            return _gz.open(path + ".gz", "rt")
        raise FileNotFoundError(path)

    rows = json.load(_open(os.path.join(RES, "s145_delivery_policies.json")))
    by = {}
    for r in rows:
        by.setdefault((r["tag"], r["H"], r["N"], r["C"]), {})[r["ref"]] = r
    n_rows = len(by)
    assert n_rows == 56, n_rows

    def policy_view(row, policy):
        if policy == "F":
            arm = row["F_arm"]
            valid = arm is not None
        else:
            arm = row["R_arm"]
            valid = bool(row["R_valid"])
        return arm, valid

    out = {"prereg": "s147 docstring, frozen before the artifact",
           "source": "lab/results/s145_delivery_policies.json (from gate_stability.jsonl + r1_times.json)",
           "n_rows": n_rows, "A_reference_intervention": {}, "B_policy_comparison": {}, "C_denominator": {}}

    for policy in ("F", "R"):
        leg = {}
        for a, b in TRANSITIONS:
            state_change = arm_change_both = both_valid = loss = gain = 0
            trans = collections.Counter()
            for k, d in by.items():
                if a not in d or b not in d:
                    continue
                arm_a, ok_a = policy_view(d[a], policy)
                arm_b, ok_b = policy_view(d[b], policy)
                if ok_a != ok_b:
                    state_change += 1
                    if ok_a and not ok_b:
                        loss += 1
                    if ok_b and not ok_a:
                        gain += 1
                elif ok_a and ok_b and arm_a != arm_b:
                    state_change += 1
                if ok_a and ok_b:
                    both_valid += 1
                    if arm_a != arm_b:
                        arm_change_both += 1
                        trans["%s->%s" % (arm_a, arm_b)] += 1
            leg["%s->%s" % (a, b)] = dict(
                A1_selection_state_changed=state_change,
                A2_arm_changed_among_rows_valid_under_both=arm_change_both,
                A2_denominator_rows_valid_under_both=both_valid,
                A3_transitions_to_no_valid_delivery=loss,
                A3_transitions_from_none_to_valid=gain,
                A4_transition_matrix=dict(trans),
                policy=("fastest-admitted (F)" if policy == "F" else "restricted-as-implemented (R)"),
            )
        out["A_reference_intervention"]["policy_" + policy] = leg

    for ref in REFS:
        diff = sum(1 for k, d in by.items() if d[ref]["R_arm"] != d[ref]["F_arm"])
        out["B_policy_comparison"][ref] = dict(rows_where_R_and_F_select_different_arm=diff,
                                               n=n_rows,
                                               note="R vs F at a FIXED reference; not a reference intervention")

    # C: denominator audit from the two retained s56 artifacts
    def load(name):
        p = os.path.join(RES, name)
        if not os.path.exists(p) and os.path.exists(p + ".gz"):
            p = p + ".gz"
        import gzip
        f = gzip.open(p, "rt") if p.endswith(".gz") else open(p)
        return json.load(f)["rows"]

    fresh = load("s56_heldout_contract.json")
    rec = load("s56_heldout_contract_recorded.json")
    checks = collections.Counter()
    flips = collections.Counter()
    flip_rows = collections.Counter()
    for ra, rb in zip(fresh, rec):
        assert ra["family"] == rb["family"]
        anyflip = False
        for arm in ra["arms"]:
            if arm not in rb["arms"]:
                continue
            checks[ra["family"]] += 1
            if ra["arms"][arm]["pass_full"] != rb["arms"][arm]["pass_full"]:
                flips[ra["family"]] += 1
                anyflip = True
        if anyflip:
            flip_rows[ra["family"]] += 1
    total_checks = sum(checks.values())
    total_flips = sum(flips.values())
    red_checks = checks["reduction"]
    red_flips = flips["reduction"]
    out["C_denominator"] = dict(
        arm_checks_by_family=dict(checks),
        flips_by_family=dict(flips),
        rows_with_any_flip=dict(flip_rows),
        n_rows_by_family=dict(collections.Counter(r["family"] for r in fresh)),
        reduction_specific_fraction=dict(numerator=red_flips, denominator=red_checks,
                                         value=red_flips / red_checks),
        combined_34_shape_fraction=dict(numerator=total_flips, denominator=total_checks,
                                        value=total_flips / total_checks),
        convolution_flips=flips["conv"],
        note=("the two fractions describe different populations; the reduction-specific one is "
              "the one the claim is about"),
    )

    f_leg = out["A_reference_intervention"]["policy_F"]
    kill = all(f_leg[t]["A1_selection_state_changed"] <= 5 for t in f_leg)
    out["frozen_verdict"] = ("INTERVENTION_SMALL_DEMOTE_CLAIM" if kill
                             else "INTERVENTION_CONSEQUENCE_CONFIRMED")
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
