#!/usr/bin/env python3
"""s136 column patch — measured per-(task, procedure) rate, rho, frac and attribution share for the 8
benchmark gemm rows s136 measured. Reads results/s136_analysis.json; writes results/s136_column_patch.json.
No new measurement; a projection of the measured artifact into the s135 column schema."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
a = json.load(open(os.path.join(HERE, "results", "s136_analysis.json")))
out = {"source": "results/s136_analysis.json", "n_rows": 0, "branch": a["branch"], "rows": []}
for t in ["L1/6", "L1/15", "L2/28", "L2/33", "L2/53", "L2/63", "L2/75", "L2/88"]:
    e = a["per_task"][t]
    out["rows"].append({
        "task": t,
        "procedure": "P_B (shipped: cudnn tf32 on, matmul precision high)",
        "rate": "measured_rate", "rate_value": e["rate"]["P_B"], "n_draws": e["arms"]["P_B"]["n_draws"],
        "rho_B_1e-4_med": e["arms"]["P_B"]["rho_1e-4_med"],
        "rho_B_1e-4_range": [e["arms"]["P_B"]["rho_1e-4_min"], e["arms"]["P_B"]["rho_1e-4_max"]],
        "frac_B_1e-4_med": e["arms"]["P_B"]["frac_1e-4_med"],
        "frac_B_1e-4_max": e["arms"]["P_B"]["frac_1e-4_max"],
        "rho_A_1e-4_med": e["arms"]["P_A"]["rho_1e-4_med"],
        "frac_A_1e-4_max": e["arms"]["P_A"]["frac_1e-4_max"],
        "rate_A": e["rate"]["P_A"], "rate_M": e["rate"]["P_M"],
        "share_B_1e-4_mean": e["share"]["share_B"]["mean"],
        "share_A_1e-4_mean": e["share"]["share_A"]["mean"],
        "share_band": "measured_per_task (synthetic [0.25,0.75] band NOT transferred)",
        "anchor_path": list(e["anchor_paths"]),
        "status": "measured_rate",
    })
out["n_rows"] = len(out["rows"])
json.dump(out, open(os.path.join(HERE, "results", "s136_column_patch.json"), "w"), indent=1)
print(json.dumps({r["task"]: {"rate": r["rate_value"], "rhoB": round(r["rho_B_1e-4_med"], 3),
                              "fracB": r["frac_B_1e-4_med"], "shareB": round(r["share_B_1e-4_mean"], 4)}
                  for r in out["rows"]}, indent=1))
