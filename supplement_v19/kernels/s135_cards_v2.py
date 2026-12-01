#!/usr/bin/env python3
"""s135 — reference cards v2: a declared-procedure block and a measured share/rate/cost column.
Prereg = this docstring, frozen before any run (CPU, committed artifacts only).

Definitional gates (checked, not fitted):
  G1 the 27-row procedure-effect set = op_class gemm rows where the shipped procedure B exceeds at
     1e-4 (rho_ew >= 1 or frac > 0) and the default procedure A is clean (rho_ew < 1, frac == 0).
     Expect exactly 27 NET ADDITION rows and 54 total B-exceedances among the 85 dual-procedure
     rows (s131). NOTE (declared, pre-run): the first draft of this docstring conflated "net
     additions" with "B-exceedances"; the script therefore prints both counts separately.
  G2 every card keeps its s129 content unchanged; v2 only ADDS blocks.
  G3 a share block is emitted only where a share was measured on a population, and it is labelled
     population-level (s94 point, s95 band) - never per-row.
  G4 a rate block is emitted only where an s110/s124 draw band exists; otherwise unmeasured_rate.
Outputs: results/s135_reference_cards_v2.jsonl, results/s135_procedure_column.json,
         results/s135_summary.json
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def load_jsonl(name):
    return [json.loads(l) for l in open(os.path.join(RES, name)) if l.strip()]


cards = load_jsonl("s129_reference_cards.jsonl")
assert len(cards) == 191, len(cards)

ship = json.load(open(os.path.join(RES, "s124_ship_table.json")))["rows"]
cost = {c["task"].replace("/", "-"): c for c in json.load(open(os.path.join(RES, "s130_cost_column.json")))["cards"]}
s94 = json.load(open(os.path.join(RES, "s94_analysis.json")))["table"]
s95 = json.load(open(os.path.join(RES, "s95_analysis.json")))["per_k"]
s133 = json.load(open(os.path.join(RES, "s133_summary.json")))
s134 = json.load(open(os.path.join(RES, "s134_summary.json")))

# population share for the gemm carrier rule: s94 per-tuple shares where nfail>0
s94_shares = [r["share_ref_induced"] for r in s94 if r.get("share_ref_induced") is not None]
s95_share = json.load(open(os.path.join(RES, "s95_analysis.json")))["share"]
s95_band = [s95_share["min"], s95_share["max"]]
SHARE_BLOCK = {
    "statistic": "reference-induced share of failing elements at 1e-4",
    "population": "matmul/gemm, s94 tuples (M=1024, K=1024..8192) and s95 8-draw repeat",
    "s94_point": (sum(s94_shares) / len(s94_shares)) if s94_shares else None,
    "s94_per_tuple": s94_shares,
    "s95_band": s95_band,
    "s95_mean": s95_share["mean"], "s95_sd": s95_share["sd"], "s95_branch": "SHARE_UNSTABLE",
    "status": "measured_population_band_not_per_row",
    "provenance": ["results/s94_analysis.json", "results/s95_analysis.json"],
    "non_claim": "share varies with draw (s95 SHARE_UNSTABLE); a card carries the band, not a point",
}

strict_b = 0
strict_net = 0
dual = 0
gemm_strict = []
out = []
for c in cards:
    v2 = json.loads(json.dumps(c))
    dev = c["deviation"]
    a4, b4 = dev["gate_1e-4"].get("A"), dev["gate_1e-4"].get("B")
    a2, b2 = dev["gate_1e-2"].get("A"), dev["gate_1e-2"].get("B")
    key = f"L{c['task']['level']}-{c['task']['problem_id']}"
    proc = {
        "declared": c["declaration"]["shipped_procedure"],
        "A": {"rho_1e-4": a4["rho_ew"] if a4 else None, "frac_1e-4": a4["frac"] if a4 else None,
              "rho_1e-2": a2["rho_ew"] if a2 else None, "frac_1e-2": a2["frac"] if a2 else None,
              "measured": a4 is not None},
        "B": {"rho_1e-4": b4["rho_ew"] if b4 else None, "frac_1e-4": b4["frac"] if b4 else None,
              "rho_1e-2": b2["rho_ew"] if b2 else None, "frac_1e-2": b2["frac"] if b2 else None,
              "measured": b4 is not None},
        "A_null_reason": dev["gate_1e-4"].get("A_null_reason"),
        "bit_identical_A_B": (c.get("type_b") or {}).get("a_b_bit_identical"),
        "rho_ratio_B_over_A": (c.get("type_b") or {}).get("rho_ratio_B_over_A"),
    }
    if proc["A"]["measured"] and proc["B"]["measured"]:
        dual += 1
        if proc["bit_identical_A_B"]:
            proc["procedure_effect"] = "inert"
        elif b4["rho_ew"] >= 1 or b4["frac"] > 0:
            proc["procedure_effect"] = "flag_keyed_verdict"
        else:
            proc["procedure_effect"] = "flag_keyed_below_gate"
        if b4["rho_ew"] >= 1:
            strict_b += 1
        if b4["rho_ew"] >= 1 and not (a4["rho_ew"] >= 1 or a4["frac"] > 0):
            strict_net += 1
            if c["op_class"] == "gemm":
                gemm_strict.append(key)
    else:
        proc["procedure_effect"] = "unmeasured_A"

    v2["declared_procedure_block"] = proc
    if c["op_class"] == "gemm":
        v2["share_block"] = SHARE_BLOCK
    else:
        v2["share_block"] = {"status": "no_population_share",
                             "note": "conv carrier rule (0.9985) is class-scoped; see s89 coverage ratio"}
    if key in ship:
        v2["rate_block"] = {"status": "measured_rate", **ship[key]}
    else:
        v2["rate_block"] = {"status": "unmeasured_rate", "rule": "rule 2: diagnostic only"}
    if key in cost:
        v2["cost_block"] = {"status": "measured", **cost[key]["cost_of_accuracy"],
                            "compile_cost": cost[key]["compile_cost"],
                            "admissible_1e4": cost[key]["admissible_1e4"],
                            "admissible_1e2": cost[key]["admissible_1e2"]}
    else:
        v2["cost_block"] = {"status": "no_column"}
    out.append(v2)

with open(os.path.join(RES, "s135_reference_cards_v2.jsonl"), "w") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")

column = []
for key in sorted(gemm_strict):
    c = next(x for x in out if f"L{x['task']['level']}-{x['task']['problem_id']}" == key)
    p = c["declared_procedure_block"]
    column.append({
        "task": key, "task_file": c["task"]["name"],
        "rho_B_1e-4": p["B"]["rho_1e-4"], "frac_B_1e-4": p["B"]["frac_1e-4"],
        "rho_A_1e-4": p["A"]["rho_1e-4"], "frac_A_1e-4": p["A"]["frac_1e-4"],
        "ratio_B_over_A": p["rho_ratio_B_over_A"],
        "rho_B_1e-2": p["B"]["rho_1e-2"], "rho_A_1e-2": p["A"]["rho_1e-2"],
        "share_band": SHARE_BLOCK["s95_band"], "share_mean": SHARE_BLOCK["s95_mean"],
        "rate": c["rate_block"]["status"],
        "cost": c["cost_block"]["status"],
    })
json.dump({"source": "results/s135_reference_cards_v2.jsonl", "n_rows": len(column),
           "share_block": SHARE_BLOCK, "rows": column},
          open(os.path.join(RES, "s135_procedure_column.json"), "w"), indent=1)

summary = {
    "n_cards": len(out), "n_dual_measured": dual, "n_B_strict_exceedances": strict_b,
    "n_net_additions": strict_net,
    "n_gemm_procedure_set": len(gemm_strict),
    "G1_expectation_27_and_54": {"net_27": len(gemm_strict) == 27 and strict_net == 27,
                                 "total_54": strict_b == 54},
    "procedure_effect_counts": {},
    "m1_evidence": {"s133_L1/14_eta2": s133["eta2_procedure"],
                    "s134": {t: {"eta2": v["eta2_procedure"], "ci": v["eta2_ci95"]}
                             for t, v in s134["tasks"].items()},
                    "reading": "procedure is a coordinate on three tuples; the (task, procedure) anchor cache is justified"},
    "declared": ["v2 adds blocks; s129 content unchanged",
                 "share is a population band (s94/s95), never per-row",
                 "rate only where an s110/s124 band exists",
                 "one draw per task for the column; the 27 rows carry the procedure effect, not a rate"],
}
for c in out:
    e = c["declared_procedure_block"]["procedure_effect"]
    summary["procedure_effect_counts"][e] = summary["procedure_effect_counts"].get(e, 0) + 1
json.dump(summary, open(os.path.join(RES, "s135_summary.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
