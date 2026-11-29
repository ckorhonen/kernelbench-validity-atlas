#!/usr/bin/env python3
"""s130 analysis: cost of the accurate arm on four gemm rows, from results/s130_m3_timing.jsonl.
CPU only. Prereg lab/s130_prereg.md frozen pre-run (a196242)."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
GATES = ["0.0001", "0.01"]

# task geometry, read from the KernelBench sources at rev 423217d (frozen constants, provenance below)
GEOM = {
    (1, 7): dict(M=32768, N=32768, K=64, flops=2 * 32768 * 32768 * 64, out_bytes=32768 * 32768 * 4,
                 provenance="level1/7_Matmul_with_small_K_dimension_.py M=16384*2 N=16384*2 K=32*2"),
    (1, 14): dict(N=4096, flops=2 * 4096 ** 3, out_bytes=4096 * 4096 * 4,
                  provenance="level1/14_Matmul_for_upper_triangular_matrices.py N=4096"),
    (2, 39): dict(batch=16384, fin=4096, fout=4096, flops=2 * 16384 * 4096 * 4096,
                  out_bytes=16384 * 4096 * 4,
                  provenance="level2/39_Gemm_Scale_BatchNorm.py batch_size=16384 in=4096 out=4096"),
    (2, 62): dict(batch=1024, fin=8192, fout=8192, flops=2 * 1024 * 8192 * 8192,
                  out_bytes=1024 * 8192 * 4,
                  provenance="level2/62_Matmul_GroupNorm_LeakyReLU_Sum.py batch_size=1024 in=8192 hidden=8192"),
}


def load(p):
    return [json.loads(l) for l in open(p)]


def ratio_bounds(a, b):
    """median ratio plus IQR-based bounds: (q1_a/q3_b, q3_a/q1_b)."""
    import statistics
    sa, sb = sorted(a), sorted(b)
    def q(x, p):
        i = min(len(x) - 1, max(0, int(round(p * (len(x) - 1)))))
        return x[i]
    med_a, med_b = statistics.median(a), statistics.median(b)
    return dict(med_ratio=med_a / med_b if med_b else None,
                lo=q(sa, 0.25) / q(sb, 0.75) if q(sb, 0.75) else None,
                hi=q(sa, 0.75) / q(sb, 0.25) if q(sb, 0.25) else None)


def main():
    recs = [r for r in load(os.path.join(RES, "s130_m3_timing.jsonl")) if r.get("kind") != "header"]
    cards = {(c["task"]["level"], c["task"]["problem_id"]): c
             for c in load(os.path.join(RES, "s129_reference_cards.jsonl"))}
    bw_path = os.path.join(RES, "s130b_bandwidth.json")
    bw = json.load(open(bw_path)) if os.path.exists(bw_path) else None
    out = dict(date=__import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime()),
               prereg="lab/s130_prereg.md", rows=[], Q1={}, Q2={}, Q3={}, Q4={}, Q5={}, bandwidth_probe=bw)
    ok_rows = [r for r in recs if r.get("ok")]
    out["measured_rows"] = len(ok_rows)
    out["declared_missing"] = [f"L{r['level']}/{r['pid']}" for r in recs if not r.get("ok")]

    for r in recs:
        key = (r["level"], r["pid"])
        row = dict(task=f"L{r['level']}/{r['pid']}", task_file=r.get("task_file"), ok=r.get("ok"))
        if not r.get("ok"):
            out["rows"].append(row); continue
        g = GEOM.get(key, {})
        t = r["timing"]
        row["timing_med_s"] = {k: v["med_s"] for k, v in t.items()}
        row["timing_cv"] = {k: v["cv"] for k, v in t.items()}
        row["drift_first4_last5"] = {k: v["first4_med"] / v["last5_med"] for k, v in t.items()}
        row["iqr_s"] = {k: v["iqr_s"] for k, v in t.items()}
        row["K0_cudnn_inert"] = r.get("K0_cudnn_inert")
        row["K1_refB_bit_identical"] = r.get("K1_refB_bit_identical")
        row["clock_before"] = r.get("clock_before"); row["clock_after"] = r.get("clock_after")
        row["geometry"] = g
        if g.get("flops"):
            row["achieved_tflops"] = {k: g["flops"] / v["med_s"] / 1e12 for k, v in t.items()}
            row["out_write_gbs"] = {k: g["out_bytes"] / v["med_s"] / 1e9 for k, v in t.items()}
            row["arithmetic_intensity_flop_per_byte"] = g["flops"] / g["out_bytes"]
        # Q1 cost of accuracy
        row["cost_refA_over_refB"] = ratio_bounds(t["ref_A"]["samples"], t["ref_B"]["samples"])
        row["cost_compileoff_over_compileB"] = ratio_bounds(t["compile_off"]["samples"], t["compile_B"]["samples"])
        # Q2 admissibility vs anchor
        sc = {arm: r.get(f"score_{arm}") for arm in ["ref_B", "ref_A", "compile_B", "compile_off"]}
        row["admissible"] = {arm: {gg: bool(v[gg]["rho_ew"] <= 1.0) for gg in GATES if v} for arm, v in sc.items() if v}
        row["rho_anchor"] = {arm: {gg: v[gg]["rho_ew"] for gg in GATES if v} for arm, v in sc.items() if v}
        row["frac_anchor"] = {arm: {gg: v[gg]["frac"] for gg in GATES if v} for arm, v in sc.items() if v}
        row["anchor_path"] = {arm: (r.get(f"anchor_{arm}") or {}).get("path") for arm in sc if sc[arm]}
        # K3 tie-out vs card (ref_B at both gates)
        c = cards.get(key)
        if c:
            cardB = {gg: c["deviation"]["gate_1e-4" if gg == "0.0001" else "gate_1e-2"]["B"] for gg in GATES}
            tie = {}
            for gg in GATES:
                got = sc["ref_B"][gg]
                exp = cardB[gg]
                tie[gg] = dict(rho_got=got["rho_ew"], rho_card=exp["rho_ew"],
                               rel_rho=abs(got["rho_ew"] - exp["rho_ew"]) / max(abs(exp["rho_ew"]), 1e-30),
                               frac_got=got["frac"], frac_card=exp["frac"],
                               rel_frac=abs(got["frac"] - exp["frac"]) / max(abs(exp["frac"]), 1e-30) if exp["frac"] else abs(got["frac"] - exp["frac"]))
            row["K3_tieout"] = tie
            row["K3_pass"] = all(v["rel_rho"] <= 1e-6 and v["rel_frac"] <= 1e-6 for v in tie.values())
        out["rows"].append(row)

    # Q1
    q1_rows = [r for r in out["rows"] if r.get("cost_refA_over_refB")]
    cost_rows = [r for r in q1_rows if r["cost_refA_over_refB"]["med_ratio"] > 1.15]
    indist = [r for r in q1_rows if r["cost_refA_over_refB"]["lo"] <= 1.0 <= r["cost_refA_over_refB"]["hi"]]
    faster = [r for r in q1_rows if r["cost_refA_over_refB"]["med_ratio"] < 1.0]
    out["Q1"] = dict(n=q1_rows.__len__(),
                     ratios={r["task"]: r["cost_refA_over_refB"] for r in q1_rows},
                     n_cost_gt_1_15=len(cost_rows), cost_rows=[r["task"] for r in cost_rows],
                     n_indistinguishable=len(indist), indistinguishable=[r["task"] for r in indist],
                     n_below_one=len(faster),
                     predicted="ref_A/ref_B > 1.0 on all four, band 1.15-3.0",
                     falsifier="ratio < 1.0 on >= 2 rows => ACCURACY_FREE",
                     falsifier_fired=len(faster) >= 2,
                     branch=("ACCURACY_COSTS_3_OF_4" if len(cost_rows) == 3 and len(faster) <= 1 else
                             ("ACCURACY_FREE" if len(faster) >= 2 else "PREDICTION_PARTIAL")))
    # Q2
    adm = {r["task"]: r["admissible"] for r in q1_rows}
    a_pass = sum(1 for r in q1_rows if r["admissible"]["ref_A"]["0.0001"])
    b_fail = sum(1 for r in q1_rows if not r["admissible"]["ref_B"]["0.0001"])
    tie_pass = sum(1 for r in q1_rows if r.get("K3_pass"))
    out["Q2"] = dict(ref_A_admissible_1e4=a_pass, ref_B_inadmissible_1e4=b_fail, n=len(q1_rows),
                     tieout_pass=tie_pass, admissible=adm,
                     predicted="ref_A admissible 4/4, ref_B inadmissible 4/4, tie-out rel <= 1e-6")
    # Q3
    q3_rows = [r for r in q1_rows if r.get("cost_compileoff_over_compileB")]
    slower = [r for r in q3_rows if r["cost_compileoff_over_compileB"]["med_ratio"] > 1.15]
    out["Q3"] = dict(ratios={r["task"]: r["cost_compileoff_over_compileB"] for r in q3_rows},
                     n_compile_off_slower=len(slower), rows=[r["task"] for r in slower],
                     compile_off_admissible_1e4=sum(1 for r in q3_rows if r["admissible"]["compile_off"]["0.0001"]),
                     compile_B_admissible_1e4=sum(1 for r in q3_rows if r["admissible"]["compile_B"]["0.0001"]),
                     compile_B_matches_refB_rho={r["task"]: (r["rho_anchor"]["compile_B"]["0.0001"] == r["rho_anchor"]["ref_B"]["0.0001"]) for r in q3_rows},
                     compile_off_matches_refA_rho={r["task"]: (r["rho_anchor"]["compile_off"]["0.0001"] == r["rho_anchor"]["ref_A"]["0.0001"]) for r in q3_rows},
                     predicted="compile_off slower on >=3/4; compile_B inadmissible, compile_off admissible")
    # Q4
    cvs = [max(v for v in r["timing_cv"].values() if v is not None) for r in q1_rows]
    drift = [max(abs(x - 1.0) for x in r["drift_first4_last5"].values()) for r in q1_rows]
    out["Q4"] = dict(max_cv=max(cvs) if cvs else None, max_drift=max(drift) if drift else None,
                     cv_pass=all(c < 0.15 for c in cvs), drift_pass=all(d < 0.15 for d in drift),
                     clocks="unlocked (nvidia-smi -lgc rc=4, permission denied); idle->active clock swing recorded per row")
    # Q5 cost column
    col = []
    for r in q1_rows:
        col.append(dict(task=r["task"], task_file=r["task_file"],
                        cost_of_accuracy=r["cost_refA_over_refB"],
                        compile_cost=r["cost_compileoff_over_compileB"],
                        median_s=r["timing_med_s"],
                        admissible_1e4={k: v["0.0001"] for k, v in r["admissible"].items()},
                        admissible_1e2={k: v["0.01"] for k, v in r["admissible"].items()},
                        arithmetic_intensity_flop_per_byte=r.get("arithmetic_intensity_flop_per_byte"),
                        achieved_tflops=r.get("achieved_tflops"),
                        out_write_gbs=r.get("out_write_gbs"),
                        tieout=r.get("K3_tieout")))
    out["Q5"] = dict(n_cards=len(col), cards=col,
                     note="four cards of the 27-row gemm stratum gain a cost column; the other 187 cards keep the declared no-cost-column status")
    json.dump(out, open(os.path.join(RES, "s130_analysis.json"), "w"), indent=1)
    json.dump(dict(date=out["date"], source="results/s130_m3_timing.jsonl", cards=col),
              open(os.path.join(RES, "s130_cost_column.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ["Q1", "Q2", "Q4"]}, indent=1)[:3000])
    print("Q3", json.dumps(out["Q3"])[:1200])


if __name__ == "__main__":
    main()
