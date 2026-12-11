#!/usr/bin/env python3
"""s231 analysis — aggregate the joint-mask rows and apply the frozen verdict rule from lab/s231_prereg.md.

Prereg: lab/s231_prereg.md (commit 6030e7c, frozen before execution).
Input: lab/results/s231_rows/*.json. Output: lab/results/s231_joint_mask.jsonl + s231_joint_mask_summary.json.
CPU only.
"""
import glob, json, os, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = os.path.join(HERE, "results", "s231_rows")
OUT = os.path.join(HERE, "results", "s231_joint_mask.jsonl")
SUM = os.path.join(HERE, "results", "s231_joint_mask_summary.json")

rows = []
for p in sorted(glob.glob(os.path.join(ROWS, "*.json"))):
    r = json.load(open(p))
    rows.append(r)

ok = [r for r in rows if r.get("status") == "ok" and r.get("masks")]
noanchor = [r for r in rows if r.get("status") == "no_anchor"]
errs = [r for r in rows if r.get("status") not in ("ok", "no_anchor")]
vacuous = [r for r in ok if not r["masks"]["nB"]]

# per-task derived quantities
recs = []
for r in ok:
    m = r["masks"]
    recs.append({
        "pid": r["pid"], "level": r["level"], "name": r["name"], "op_class": r.get("op_class"),
        "total": m["total"], "nB": m["nB"], "nR": m["nR"], "nBA": m["nBA"],
        "nB_and_R": m["nB_and_R"], "nB_only": m["nB_only"], "nR_only": m["nR_only"],
        "nBA_and_R": m["nBA_and_R"], "nBA_outside_both": m["nBA_outside_both"],
        "jaccard_B_R": m["jaccard_B_R"], "jaccard_BA_R": m["jaccard_BA_R"],
        "frac_B_only_of_B": m["frac_B_only_of_B"], "frac_BA_and_R_of_BA": m["frac_BA_and_R_of_BA"],
        "s219b_evaluator_fail_frac": r.get("s219b_evaluator_fail_frac"),
        "s219b_A_vs_anchor_frac": r.get("s219b_A_vs_anchor_frac"),
    })

# K1: |S_BA|/total (evaluator fail set) vs s219b evaluator.fail_frac, 1e-6 absolute — the same quantity by construction.
# NOTE (declared, not threshold-repaired): the prereg's K1 named s219b `evaluator.fail_frac` but the code first compared
# |S_B|/total to it. Those are different quantities on 11 tasks (evaluator fail_frac tracks A_vs_B, not B_vs_anchor), so
# the original K1 was mis-aimed; both pairings are reported and the verdict rule is unaffected (it reads J_BR, not K1).
k1 = []
for r in recs:
    want = r["s219b_evaluator_fail_frac"]
    got = r["nBA"] / r["total"] if r["total"] else None
    d = abs(got - want) if (got is not None and want is not None) else None
    k1.append({"pid": r["pid"], "got": got, "want": want, "absdiff": d, "pass": (d is not None and d <= 1e-6)})
k1b = []
for r in recs:
    want = r["s219b_evaluator_fail_frac"]
    got = r["nB"] / r["total"] if r["total"] else None
    d = abs(got - want) if (got is not None and want is not None) else None
    k1b.append({"pid": r["pid"], "got": got, "want": want, "absdiff": d, "pass": (d is not None and d <= 1e-6)})
# K1c: |S_R|/total vs s219b A_vs_anchor frac
k1c = []
for r in recs:
    want = r["s219b_A_vs_anchor_frac"]
    got = r["nR"] / r["total"] if r["total"] else None
    d = abs(got - want) if (got is not None and want is not None) else None
    k1c.append({"pid": r["pid"], "got": got, "want": want, "absdiff": d, "pass": (d is not None and d <= 1e-6)})

finite = [r for r in recs if r["jaccard_B_R"] is not None and r["nB"]]
jbr = [r["jaccard_B_R"] for r in finite]
jbarr = [r["jaccard_BA_R"] for r in recs if r["jaccard_BA_R"] is not None]

n_adm = len(recs)
holds = [r for r in finite if r["jaccard_B_R"] >= 0.99 and (r["frac_B_only_of_B"] or 0) <= 0.01]
partial = [r for r in finite if r["jaccard_B_R"] >= 0.90]
holds_frac = len(holds) / len(finite) if finite else 0.0
partial_frac = len(partial) / len(finite) if finite else 0.0

if holds_frac >= 0.80:
    verdict = "COINCIDENCE_SETS_HOLDS"
elif partial_frac > 0.50:
    verdict = "COINCIDENCE_SETS_PARTIAL"
else:
    verdict = "COINCIDENCE_SETS_FAILS"

summary = {
    "n_rows": len(rows), "n_admissible_anchor": n_adm, "n_no_anchor": len(noanchor), "n_error": len(errs),
    "n_vacuous_S_B": len(vacuous), "vacuous_pids": [[r["pid"], r["level"]] for r in vacuous],
    "frozen_verdict": verdict,
    "holds_count": len(holds), "holds_frac_of_finite": holds_frac,
    "partial_count": len(partial), "partial_frac_of_finite": partial_frac,
    "jaccard_B_R": {"n": len(jbr), "median": st.median(jbr) if jbr else None,
                    "min": min(jbr) if jbr else None, "max": max(jbr) if jbr else None,
                    "zero_count": sum(1 for x in jbr if x == 0.0)},
    "jaccard_BA_R": {"n": len(jbarr), "median": st.median(jbarr) if jbarr else None,
                     "min": min(jbarr) if jbarr else None, "max": max(jbarr) if jbarr else None},
    "frac_BA_and_R_of_BA": {"median": st.median([r["frac_BA_and_R_of_BA"] for r in recs if r["frac_BA_and_R_of_BA"] is not None]),
                            "min": min([r["frac_BA_and_R_of_BA"] for r in recs if r["frac_BA_and_R_of_BA"] is not None]),
                            "max": max([r["frac_BA_and_R_of_BA"] for r in recs if r["frac_BA_and_R_of_BA"] is not None])},
    "nBA_outside_both": {"total": sum(r["nBA_outside_both"] for r in recs),
                         "nonzero_tasks": [[r["pid"], r["level"], r["nBA_outside_both"]] for r in recs if r["nBA_outside_both"]],
                         "nBA_total": sum(r["nBA"] for r in recs)},
    "k1_pass": sum(1 for x in k1 if x["pass"]), "k1_n": len(k1),
    "k1_failures": [x for x in k1 if not x["pass"]],
    "k1b_pass_misaimed": sum(1 for x in k1b if x["pass"]), "k1b_n": len(k1b),
    "k1c_pass": sum(1 for x in k1c if x["pass"]), "k1c_n": len(k1c),
    "excluded": [{"pid": r["pid"], "level": r["level"], "status": r["status"], "error": r.get("error")} for r in noanchor + errs],
}
summary["k1_max_absdiff"] = max((x["absdiff"] for x in k1 if x["absdiff"] is not None), default=None)
summary["k1b_max_absdiff"] = max((x["absdiff"] for x in k1b if x["absdiff"] is not None), default=None)
summary["k1c_max_absdiff"] = max((x["absdiff"] for x in k1c if x["absdiff"] is not None), default=None)

with open(OUT, "w") as fh:
    for r in recs:
        fh.write(json.dumps(r) + "\n")
json.dump(summary, open(SUM, "w"), indent=1)

print(json.dumps({k: summary[k] for k in ("frozen_verdict", "n_admissible_anchor", "n_vacuous_S_B",
                                          "holds_frac_of_finite", "jaccard_B_R", "jaccard_BA_R",
                                          "frac_BA_and_R_of_BA", "nBA_outside_both", "k1_pass", "k1_n",
                                          "k1_max_absdiff", "k1b_pass_misaimed", "k1c_pass", "k1c_n",
                                          "k1c_max_absdiff")}, indent=1))
print("--- per-task J_BR / J_BA_R ---")
for r in recs:
    print(r["level"], r["pid"], r["op_class"], "nB", r["nB"], "nR", r["nR"], "nBA", r["nBA"],
          "J_BR", r["jaccard_B_R"], "J_BA_R", r["jaccard_BA_R"], "BA_outside", r["nBA_outside_both"])
