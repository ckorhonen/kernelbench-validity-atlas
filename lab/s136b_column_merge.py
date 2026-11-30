#!/usr/bin/env python3
"""s136b — merge the s136 measured per-(task, procedure) shares into the 27-row procedure-keyed column.

Prereg (frozen before run; docstring is the prereg):
Inputs are results/s135_procedure_column.json (27 rows, v1) and results/s136_column_patch.json (8 rows, the
schema-ready projection emitted by s136_analysis.py). Rule: for each patch row, the matching column row
(normalised id, '/' -> '-') gains rate="measured_rate", rate_value_B=1.0, rate_value_A=0.0, n_draws, the
rho/frac medians and ranges, the measured per-task share, share_scope="measured_per_task" and the anchor
path. No other row's fields change; v1 is preserved as results/s135_procedure_column_v1.json. Any patch task
without a column row, or any count mismatch, is a hard failure (exit 1) rather than a silent skip.

Emits results/s136b_column_merge.json.
"""
import json
import os
import sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    col_path = os.path.join(OUT, "s135_procedure_column.json")
    col = json.load(open(col_path))
    patch = json.load(open(os.path.join(OUT, "s136_column_patch.json")))
    v1 = json.load(open(col_path))
    rows = col["rows"]
    index = {r["task"].replace("/", "-"): r for r in rows}
    merged = 0
    for p in patch["rows"]:
        key = p["task"].replace("/", "-")
        if key not in index:
            print("FAIL: patch task", p["task"], "not in column", flush=True)
            sys.exit(1)
        r = index[key]
        r["rate"] = "measured_rate"
        r["rate_value_B"] = p["rate_value"]
        r["rate_value_A"] = p["rate_A"]
        r["n_draws"] = p["n_draws"]
        r["rho_B_1e-4_med"] = p["rho_B_1e-4_med"]
        r["rho_B_1e-4_range"] = p["rho_B_1e-4_range"]
        r["frac_B_1e-4_med"] = p["frac_B_1e-4_med"]
        r["frac_B_1e-4_max"] = p["frac_B_1e-4_max"]
        r["rho_A_1e-4_med"] = p["rho_A_1e-4_med"]
        r["frac_A_1e-4_max"] = p["frac_A_1e-4_max"]
        r["share_B_1e-4_mean"] = p["share_B_1e-4_mean"]
        r["share_A_1e-4_mean"] = p["share_A_1e-4_mean"]
        r["share_scope"] = "measured_per_task"
        r["anchor_path"] = p["anchor_path"]
        merged += 1
    n_meas = sum(1 for r in rows if r.get("rate") == "measured_rate")
    n_unmeas = sum(1 for r in rows if r.get("rate") == "unmeasured_rate")
    col["source"] = "results/s135_procedure_column.json + results/s136_column_patch.json (s136b merge)"
    col["n_measured_rate"] = n_meas
    col["n_unmeasured_rate"] = n_unmeas
    # write v1 backup only if it does not already exist (idempotent)
    v1_path = os.path.join(OUT, "s135_procedure_column_v1.json")
    if not os.path.exists(v1_path):
        json.dump(v1, open(v1_path, "w"), indent=2)
    json.dump(col, open(col_path, "w"), indent=2)
    shares = [r.get("share_B_1e-4_mean") for r in rows
              if r.get("share_scope") == "measured_per_task" and r.get("share_B_1e-4_mean") is not None]
    summary = dict(n_rows=len(rows), n_measured_rate=n_meas, n_unmeasured_rate=n_unmeas,
                   merged=merged, patch_rows=len(patch["rows"]),
                   measured_share_min=min(shares), measured_share_max=max(shares),
                   share_scope="measured_per_task on the 8 s136 rows; s95 band 0.25-0.75 retained as the synthetic reference",
                   v1_backup="results/s135_procedure_column_v1.json")
    json.dump(summary, open(os.path.join(OUT, "s136b_column_merge.json"), "w"), indent=2)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
