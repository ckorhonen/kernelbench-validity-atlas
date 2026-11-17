#!/usr/bin/env python3
"""s120 rescore: rerun the rows that failed on the dtype guard, merge, recompute frozen verdicts."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s120_tail_falsifier as S

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
rows = json.load(open(os.path.join(HERE, "s120_rows.json")))
recs = [json.loads(l) for l in open(os.path.join(OUT, "s120_tail_falsifier.jsonl"))]
have = {(r["level"], r["pid"]): r for r in recs}
missing = [r for r in rows if have[(r["level"], r["pid"])]["status"] != "ok"]
for row in missing:
    rec = S.run_row(row)
    print("rerun", row["level"], row["pid"], rec["status"], rec.get("frac_pred"), rec.get("error"), flush=True)
    have[(row["level"], row["pid"])] = rec
recs = [have[(r["level"], r["pid"])] for r in rows]
with open(os.path.join(OUT, "s120_tail_falsifier.jsonl"), "w") as fh:
    for r in recs:
        fh.write(json.dumps(r) + "\n")

ok = [r for r in recs if r["status"] == "ok"]
in_dom = [r for r in ok if r["label"] == "TF32_TENSOROP"]
out_dom = [r for r in ok if r["label"] != "TF32_TENSOROP"]
scored = [r for r in in_dom if r["frac_meas"] > 0]
zero = [r for r in in_dom if r["frac_meas"] == 0]
ratios = [r["frac_pred"] / r["frac_meas"] for r in scored]
bad_ratio = sum(1 for q in ratios if not (0.5 <= q <= 2.0))
zero_pass = sum(1 for r in zero if r["frac_pred"] <= 1e-4)
rho_rank = S.spearman([r["frac_pred"] for r in in_dom], [r["frac_meas"] for r in in_dom])
k1 = rho_rank < 0.5
k2 = bad_ratio >= 4
summary = dict(
    prereg="lab/s120_prereg.md",
    n_rows=len(rows), n_ok=len(ok), n_error=len(rows) - len(ok),
    n_in_domain=len(in_dom), n_out_domain=len(out_dom),
    n_scored_positive=len(scored), n_zero=len(zero),
    rho_rank=rho_rank, k1_fire=k1,
    ratios={f"L{r['level']}-{r['pid']}": round(r["frac_pred"] / r["frac_meas"], 3) for r in scored},
    pred_vs_meas={f"L{r['level']}-{r['pid']}": dict(pred=r["frac_pred"], meas=r["frac_meas"],
                                                    maxabs_d=r.get("maxabs_d"), max_ratio=r.get("max_ratio"),
                                                    ref_max_abs=r.get("ref_max_abs"), n=r.get("n_elems"))
                  for r in in_dom},
    n_bad_ratio=bad_ratio, k2_fire=k2, zero_rows_pass=f"{zero_pass}/{len(zero)}",
    out_domain={f"L{r['level']}-{r['pid']}": dict(frac_pred=r["frac_pred"], frac_meas=r["frac_meas"],
                                                  ratio=(r["frac_pred"] / r["frac_meas"] if r["frac_meas"] else None))
                for r in out_dom},
    verdict="TAIL_FAILS" if (k1 or k2) else "TAIL_COMPOSES",
    errors={f"L{r['level']}-{r['pid']}": r.get("error") for r in recs if r["status"] != "ok"},
)
json.dump(summary, open(os.path.join(OUT, "s120_tail_falsifier_summary.json"), "w"), indent=1)
print(json.dumps({k: summary[k] for k in ("n_ok", "n_in_domain", "n_scored_positive", "n_zero",
                                          "rho_rank", "k1_fire", "ratios", "n_bad_ratio", "k2_fire",
                                          "zero_rows_pass", "verdict", "errors")}, indent=1))
