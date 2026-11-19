#!/usr/bin/env python3
"""s127 analysis: evaluate the frozen prereg clauses (lab/s127_prereg.md) from the artifact.

Prints the compared numbers for every coded verdict (P: a verdict label must carry the quantities it
compared). CPU only; reads results/s127_consequence_gemm.jsonl and results/s126_consequence.jsonl.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def load(name):
    rows = []
    with open(os.path.join(RES, name)) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def main():
    s127 = load("s127_consequence_gemm.jsonl")
    s126 = load("s126_consequence.jsonl")
    out = dict(artifact="results/s127_consequence_gemm.jsonl", prereg="lab/s127_prereg.md", clauses={})

    rep = [r for r in s127 if r.get("kind") == "repair"]
    tie = [r for r in s127 if r.get("kind") == "tieout"]

    # Q1 HIGH_CLOSURE
    q1_rows = []
    for r in rep:
        a = r.get("anchor") or {}
        q1_rows.append(dict(pid=r["pid"], ok=r.get("ok"), path=a.get("path"), shape=a.get("shape"),
                            probe_shape=r.get("out_shape"),
                            self_check_rel=(a.get("self_check") or {}).get("rel"),
                            shape_match=(a.get("shape") == r.get("out_shape"))))
    q1 = all(x["ok"] and x["path"] == "chunked" and x["shape_match"] and (x["self_check_rel"] is not None and x["self_check_rel"] <= 1e-9)
             for x in q1_rows)
    decidable_high = sum(1 for r in s127 if r.get("stratum") == "HIGH" and r.get("ok"))
    out["clauses"]["Q1"] = dict(verdict="HIGH_CLOSURE" if q1 else "HIGH_STILL_EXCLUDED", rows=q1_rows,
                                high_rows_decidable=decidable_high, high_rows_total=4)

    # Q2 INSTRUMENT
    q2_rows = []
    for r in rep:
        ci = r.get("anchor_chunk_invariance") or {}
        q2_rows.append(dict(pid=r["pid"], chunk_invariance_rel=ci.get("rel")))
    tie_rows = []
    for r in tie:
        rec126 = next((x for x in s126 if x["level"] == r["level"] and x["pid"] == r["pid"]), None)
        if not rec126:
            tie_rows.append(dict(pid=r["pid"], missing=True))
            continue
        got = r["ref_dev"]["0.0001"]
        want = rec126["ref_dev"]["0.0001"]
        rel_rho = abs(got["rho"] - want["rho"]) / max(abs(want["rho"]), 1e-30)
        rel_frac = abs(got["frac"] - want["frac"]) / max(abs(want["frac"]), 1e-30)
        tie_rows.append(dict(pid=r["pid"], rho_got=got["rho"], rho_recorded=want["rho"], rel_rho=rel_rho,
                             frac_got=got["frac"], frac_recorded=want["frac"], rel_frac=rel_frac))
    q2 = all((x.get("chunk_invariance_rel") is not None and x["chunk_invariance_rel"] <= 1e-9) for x in q2_rows) and \
         all((not x.get("missing")) and x["rel_rho"] <= 1e-6 and x["rel_frac"] <= 1e-6 for x in tie_rows)
    out["clauses"]["Q2"] = dict(verdict="INSTRUMENT_TRUSTED" if q2 else "INSTRUMENT_UNTRUSTED",
                                chunk_rows=q2_rows, tieout_rows=tie_rows)

    # Q3 CONSEQUENCE_REPLICATION
    inv_rows = []
    for r in s127:
        if not r.get("ok"):
            continue
        c = (r.get("classification") or {}).get("0.0001") or {}
        c2 = (r.get("classification") or {}).get("0.01") or {}
        inv_rows.append(dict(pid=r["level"], pid_num=r["pid"], kind=r["kind"], g1e4=c, g1e2=c2))
    inv_gemm = [x for x in inv_rows if x["kind"] == "repair"]
    q3 = all(x["g1e4"].get("compile_off") == "false_reject" and x["g1e4"].get("compile_B") == "false_accept"
             for x in inv_gemm)
    out["clauses"]["Q3"] = dict(verdict="CONSEQUENCE_REPLICATES_GEMM" if q3 else "CONSEQUENCE_IS_CONV_ONLY",
                                rows=inv_rows, inversion_rows_total=len(inv_rows))

    # Q4 GEMM_PROCEDURE
    q4_rows = []
    for r in rep:
        a = r["ref_dev"]["0.0001"]["rho"]
        b = r["refA_vs_refB"]["0.0001"]["rho"]
        q4_rows.append(dict(pid=r["pid"], rho_refB=a, rho_refA_vs_refB=b, ratio=(b / a if a else None),
                            refA_vs_anchor_rho=r["refA_dev"]["0.0001"]["rho"],
                            refA_frac=r["refA_dev"]["0.0001"]["frac"],
                            refB_frac=r["ref_dev"]["0.0001"]["frac"],
                            tf32_matmul_share_of_ref_deviation=(1 - r["refA_dev"]["0.0001"]["rho"] / a) if a else None))
    kill = all((x["ratio"] is not None and x["ratio"] <= 2.0) for x in q4_rows)
    pred = all((x["ratio"] is not None and x["ratio"] >= 10.0) for x in q4_rows)
    out["clauses"]["Q4"] = dict(verdict=("GEMM_PROCEDURE_SENSITIVITY" if not kill else "GEMM_PROCEDURE_ABSENT"),
                                prediction_10x_held=pred, rows=q4_rows)

    # Q5 timing (medians only, no claim)
    out["clauses"]["Q5"] = dict(rows=[dict(pid=r["pid"], kind=r["kind"], ref=r.get("ref_time_med_s"),
                                           refA=r.get("refA_time_med_s"),
                                           compile_B=(r.get("arms", {}).get("compile_B") or {}).get("time_med_s"),
                                           compile_off=(r.get("arms", {}).get("compile_off") or {}).get("time_med_s"))
                                    for r in s127])

    out["shipped_gate"] = {r["pid"]: dict(frac_1e2=r["ref_dev"]["0.01"]["frac"], rho_1e2=r["ref_dev"]["0.01"]["rho"])
                           for r in s127}
    out["largest_populations"] = sorted(
        [dict(pid=r["pid"], n_elems=int(r["ref_dev"]["0.0001"]["n_over"]), frac=r["ref_dev"]["0.0001"]["frac"],
              rho=r["ref_dev"]["0.0001"]["rho"]) for r in s127], key=lambda x: -x["n_elems"])

    print(json.dumps(out, indent=1))
    with open(os.path.join(RES, "s127_summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
