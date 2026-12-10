#!/usr/bin/env python3
"""s219b_analysis — amended analysis of the evaluator-exact leg (amendment v1: K1 rel 1e-4; denominator 25 tasks).

Input: lab/results/s219b_evaluator_exact.jsonl (raw, 25 ok rows), s219b_evaluator_exact_summary.json (v0).
Output: lab/results/s219b_analysis.json with the frozen-branch decision under both bar readings and the mechanism.
No GPU. Reanalysis of committed rows only.
"""
import json, os, statistics as st

RES = os.path.join(os.path.dirname(__file__), "results")
T = 1e-4


def main():
    rows = [json.loads(l) for l in open(os.path.join(RES, "s219b_evaluator_exact.jsonl"))]
    ok = [r for r in rows if r.get("status") == "ok" and "evaluator" in r]
    n = len(ok)
    rejected = [r for r in ok if r["evaluator"]["passes"] is False]
    n_rej = len(rejected)

    # K1 under amendment v1 (rel 1e-4 or exact when s71 bit-identical)
    k1 = []
    for r in ok:
        got = r["A_vs_B"]["maxabs"]; want = r.get("s71_AB_maxabs")
        if want is None:
            k1.append({"pid": r["pid"], "ok": True, "note": "no s71 value"})
            continue
        if want == 0.0:
            good = got == 0.0
        else:
            good = abs(got - want) / want <= 1e-4
        k1.append({"pid": r["pid"], "got": got, "want": want, "rel": (abs(got - want) / want if want else None), "ok": good})
    k1_ok = all(e["ok"] for e in k1)

    # mechanism: does the candidate's evaluator-exact failing set coincide with the reference's over-budget set?
    coincide = []
    for r in ok:
        ef = r["evaluator"]["fail_frac"]
        af = (r.get("A_vs_anchor") or {}).get("frac")
        coincide.append({"pid": r["pid"], "name": r["name"], "eval_fail_frac": ef, "A_over_frac": af,
                         "delta": (abs(ef - af) if af is not None else None)})
    deltas = [c["delta"] for c in coincide if c["delta"] is not None]

    # delivered slice: candidates that pass evaluator-exact and sit near truth
    passing = [r for r in ok if r["evaluator"]["passes"] is True]
    b_over = [(r.get("B_vs_anchor") or {}).get("maxabs", 0) / T for r in passing]
    a_over_gate = [((r.get("A_vs_anchor_gate") or {}).get("frac")) for r in ok]

    # frozen branch under both readings (majority = > half of n)
    majority_n = n / 2.0
    out = {
        "prereg": "lab/s219b_prereg.md", "amendment": "lab/s219b_amendment_v1.md",
        "gate": T, "denominator_tasks": n, "distinct_pids": sorted(r["pid"] for r in ok),
        "K1_ok_amended": k1_ok, "K1_rows": k1,
        "evaluator_exact_rejects_n": n_rej,
        "evaluator_exact_rejects_frac": n_rej / n,
        "majority_fraction_bar": majority_n,
        "majority_reading_27": 14, "majority_reading_25": 13,
        "mechanism": {"rows_with_both": len(deltas),
                      "delta_median": st.median(deltas) if deltas else None,
                      "delta_max": max(deltas) if deltas else None,
                      "n_delta_le_1e-3": sum(1 for d in deltas if d <= 1e-3)},
        "passing_n": len(passing),
        "passing_B_over_t_median": st.median(b_over) if b_over else None,
        "passing_B_over_t_max": max(b_over) if b_over else None,
        "A_over_gate_frac_max": max(a_over_gate) if a_over_gate else None,
        "rejected_rows": [{"pid": r["pid"], "name": r["name"], "A_over_t": r["s219_A_over_t"],
                           "eval_fail_frac": r["evaluator"]["fail_frac"],
                           "A_over_frac": (r.get("A_vs_anchor") or {}).get("frac")} for r in rejected],
        "all_rows": coincide,
    }
    if not k1_ok:
        verdict = "INSTRUMENT_FAILED"
    elif n_rej >= 13:  # majority of 25
        verdict = "EVALUATOR_EXACT_REJECTS"
    else:
        verdict = "EVALUATOR_EXACT_WEAKER"
    out["verdict"] = verdict
    with open(os.path.join(RES, "s219b_analysis.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("all_rows", "K1_rows")}, indent=1))
    print("VERDICT", verdict)


if __name__ == "__main__":
    main()
