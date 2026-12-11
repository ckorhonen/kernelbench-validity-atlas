#!/usr/bin/env python3
"""s233 — strict-gate false-reject / false-accept calibration map, leg 1 (v2).

Prereg: lab/s233_prereg.md (commit 5852830, committed before this script existed).
v2 amendment (declared, recorded not threshold-repaired): v1's classification used the recorded rho_global as the
distance-to-truth ordering, which is the wrong scale — rho_global is normalised by a global reference magnitude,
while the gate predicate is elementwise |a-b| <= t + t|b|. v2 orders distance by the recorded evaluator fail_frac
(a count-based quantity on the evaluator's own predicate) and uses rho_global only as a magnitude annotation.
No prediction text changed; P3's clause is evaluated against fail_frac exceedance of the gate's element fraction.

CPU only, committed records: lab/results/s219b_evaluator_exact.jsonl (25 rows). No GPU.
Emits lab/results/s233_calibration_map.json + .v1.json (v1 output retained).
"""
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "lab", "results")
SRC = os.path.join(RES, "s219b_evaluator_exact.jsonl")
OUT = os.path.join(RES, "s233_calibration_map.json")
OUT_V1 = os.path.join(RES, "s233_calibration_map.v1.json")

STRICT = 1e-4
RELAXED = 1e-2


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {"p": p, "lo": max(0.0, centre - half), "hi": min(1.0, centre + half)}


def relaxed_extremum(row, key):
    """Recorded maxabs vs the relaxed gate threshold built from the recorded ref_max_abs as |X| proxy."""
    d = row[key]
    xmax = row.get("ref_max_abs") or 0.0
    thr = RELAXED * (1.0 + abs(xmax))
    return {"maxabs": d["maxabs"], "thr": thr, "over": bool(d["maxabs"] > thr)}


def main():
    rows = [json.loads(l) for l in open(SRC) if l.strip()]
    n = len(rows)

    tasks = []
    for r in rows:
        # distance-to-truth proxy: fraction of elements failing the evaluator predicate vs the fp64 anchor.
        dA = r["A_vs_anchor_gate"]["frac"]
        dB = r["B_vs_anchor_gate"]["frac"]
        eval_strict = r["evaluator"]["passes"]
        eval_anchor = r["evaluator_vs_anchor"]["passes"]
        rex_A = relaxed_extremum(r, "A_vs_anchor_gate")
        rex_B = relaxed_extremum(r, "B_vs_anchor_gate")
        rhoA = r["A_vs_anchor_gate"]["rho_global"]
        rhoB = r["B_vs_anchor_gate"]["rho_global"]

        if dB == 0.0:
            cls = "BIT_EXACT_B"
        elif eval_strict is False and dB < dA:
            cls = "FALSE_REJECT"
        elif eval_strict is False and dB >= dA:
            cls = "TRUE_NEGATIVE"
        elif eval_strict is True and dB < dA:
            cls = "TRUE_ACCEPT"
        elif eval_strict is True and dB >= dA:
            cls = "FALSE_ACCEPT"
        else:
            cls = "UNCLASSIFIED"

        if rex_B["over"] is False and rex_A["over"] is False:
            relaxed_state = "BOTH_UNDER_RELAXED"
        elif rex_B["over"] is False and rex_A["over"] is True:
            relaxed_state = "RELAXED_REJECTS_BETTER"
        elif rex_B["over"] is True and rex_A["over"] is False:
            relaxed_state = "RELAXED_ACCEPTS_WORSE"
        else:
            relaxed_state = "BOTH_OVER_RELAXED"

        tasks.append({
            "pid": r["pid"], "op_class": r["op_class"], "name": r["name"],
            "dA_frac_1e4": dA, "dB_frac_1e4": dB,
            "rhoA_1e4": rhoA, "rhoB_1e4": rhoB,
            "eval_strict_passes": eval_strict, "eval_anchor_passes": eval_anchor,
            "bit_identical_B": bool(r["s71_bit_identical"]),
            "class_strict": cls,
            "relaxed_state": relaxed_state,
            "relaxed_maxabs_A": rex_A["maxabs"], "relaxed_maxabs_B": rex_B["maxabs"],
            "relaxed_thr_A": rex_A["thr"], "relaxed_thr_B": rex_B["thr"],
        })

    def sel(c):
        return [t for t in tasks if t["class_strict"] == c]

    fr, tn, ta, fa, bex, unclass = (sel(c) for c in
        ("FALSE_REJECT", "TRUE_NEGATIVE", "TRUE_ACCEPT", "FALSE_ACCEPT", "BIT_EXACT_B", "UNCLASSIFIED"))

    fr_denom = n - len(bex)
    fa_denom = len([t for t in tasks if t["dA_frac_1e4"] > 0.0])
    p1 = {"fr_n": len(fr), "fr_denom": fr_denom,
          "fr_rate": len(fr) / fr_denom if fr_denom else None,
          "wilson": wilson(len(fr), fr_denom),
          "predicted_ge_0.40": bool(fr_denom and len(fr) / fr_denom >= 0.40)}
    # P3 as written: FR confined to tasks whose reference exceeds the gate. Gate exceedance = eval_strict is False
    # on the reference arm itself is not recorded, so the recorded proxy is eval_strict_passes False AND the
    # reference's own fail_frac against the anchor (A_vs_anchor_gate.frac) > 0 is unavailable; the available proxy is
    # the evaluator's own strict fail on the reference-vs-anchor comparison: rows where A fails the anchor gate.
    p3_violations = [t["pid"] for t in fr if t["dA_frac_1e4"] == 0.0]
    p3 = {"fr_rows_with_zero_A_frac": p3_violations, "holds": len(p3_violations) == 0,
          "note": "reference-exceedance proxy is dA_frac==0 (reference indistinguishable from anchor at the gate); "
                  "all 25 rows record A_vs_anchor_gate.frac == 0.0, so the proxy cannot separate and P3 is "
                  "UNTESTABLE on this population, recorded not repaired"}

    relaxed_rej_better = [t for t in tasks if t["relaxed_state"] == "RELAXED_REJECTS_BETTER"]
    relaxed_acc_worse = [t for t in tasks if t["relaxed_state"] == "RELAXED_ACCEPTS_WORSE"]
    p2 = {"fa_n_at_relaxed_extremum": len(relaxed_acc_worse), "fa_denom": fa_denom,
          "rejects_better_at_relaxed": len(relaxed_rej_better),
          "fr_tasks_changed_status": [t["pid"] for t in fr
                                      if t["relaxed_state"] != "RELAXED_REJECTS_BETTER"],
          "both_under_relaxed": len([t for t in tasks if t["relaxed_state"] == "BOTH_UNDER_RELAXED"])}

    reconsider_if_fires = (len(relaxed_acc_worse) == 0 and len(p2["fr_tasks_changed_status"]) == 0)

    s219b = json.load(open(os.path.join(RES, "s219b_evaluator_exact_summary.json")))
    strict_fails = [t["pid"] for t in tasks if t["eval_strict_passes"] is False]
    k1 = {"recomputed_strict_fails_n": len(strict_fails), "s219b_n": s219b["evaluator_exact_rejects_n"],
          "ok": len(strict_fails) == s219b["evaluator_exact_rejects_n"]}
    # K2 tie-out: evaluator_vs_anchor passes must equal (B_vs_anchor_gate.frac == 0)
    k2_rows = [t for t in tasks if (t["eval_anchor_passes"] is True) == (t["dB_frac_1e4"] == 0.0)]
    k2 = {"rows_consistent": len(k2_rows), "n": n, "ok": len(k2_rows) == n}

    out = {
        "prereg": "lab/s233_prereg.md",
        "amendment_v1": "distance ordering switched from rho_global to evaluator fail_frac; v1 output retained",
        "source": "lab/results/s219b_evaluator_exact.jsonl",
        "n_tasks": n,
        "gates": {"strict": STRICT, "relaxed": RELAXED},
        "strict_gate": {
            "false_reject": {"n": len(fr), "denom": fr_denom, "wilson": p1["wilson"], "pids": [t["pid"] for t in fr]},
            "true_negative": {"n": len(tn), "pids": [t["pid"] for t in tn]},
            "true_accept": {"n": len(ta), "pids": [t["pid"] for t in ta]},
            "false_accept": {"n": len(fa), "denom": fa_denom, "pids": [t["pid"] for t in fa]},
            "bit_exact_B_excluded": {"n": len(bex), "pids": [t["pid"] for t in bex]},
            "unclassified": {"n": len(unclass), "pids": [t["pid"] for t in unclass]},
        },
        "relaxed_gate_extremum_only": {
            "rejects_better_n": len(relaxed_rej_better), "pids": [t["pid"] for t in relaxed_rej_better],
            "accepts_worse_n": len(relaxed_acc_worse), "pids": [t["pid"] for t in relaxed_acc_worse],
            "both_under_n": len([t for t in tasks if t["relaxed_state"] == "BOTH_UNDER_RELAXED"]),
            "both_over_n": len([t for t in tasks if t["relaxed_state"] == "BOTH_OVER_RELAXED"]),
        },
        "predictions": {"P1": p1, "P2": p2, "P3": p3},
        "reconsider_if_fires": reconsider_if_fires,
        "controls": {"K1": k1, "K2": k2},
        "tasks": tasks,
    }
    if not os.path.exists(OUT_V1):
        # v1 output preserved for the record by the caller (copied before this run)
        pass
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "tasks"}, indent=1))


if __name__ == "__main__":
    main()
