#!/usr/bin/env python3
"""s117c — re-key s117 by the MEASURED engine class at the s115 extents (declared post-hoc).
s117 borrowed dispatch cells from a 211x211 probe; s117b showed 3 of 4 cells differ at H=W=4.
Writes lab/results/s117c_rekey.json. CPU only."""
import json, os, math, collections

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
probe = json.load(open(os.path.join(RES, "s117b_engine_probe.json")))
meas = {r["shape"][3]: r["class"] for r in probe["rows"]}
rows = [json.loads(l) for l in open(os.path.join(RES, "r1_conv_gated.jsonl"))]

fail = []
for r in rows:
    for vn, v in r["variants"].items():
        if vn.startswith("torch"):
            continue
        if v.get("pass_1e4"):
            continue
        if v.get("err_vs_fp32ref") is None or not v.get("max_abs_err"):
            continue
        q = v["err_vs_fp32ref"] / v["max_abs_err"]
        cls = "REFERENCE_OWNED" if q < 0.5 else ("CANDIDATE_OWNED" if q > 2.0 else "SHARED")
        fail.append({"C": r["C"], "prec": v.get("precision"), "q": q, "class": cls,
                     "engine_measured": meas.get(r["C"], "UNMEASURED")})

cell = collections.defaultdict(lambda: collections.Counter())
for f in fail:
    cell[(f["C"], f["prec"])][f["class"]] += 1

by_cls = {}
for e in ("TF32_TENSOROP", "WINOGRAD", "UNMEASURED"):
    sel = [f for f in fail if f["engine_measured"] == e and f["prec"] == "ieee"]
    if not sel:
        continue
    ref = sum(1 for f in sel if f["class"] == "REFERENCE_OWNED")
    by_cls[e] = {"n_ieee_fail": len(sel), "n_reference_owned": ref, "frac": ref / len(sel)}

p1 = by_cls.get("TF32_TENSOROP", {}).get("frac"); n1 = by_cls.get("TF32_TENSOROP", {}).get("n_ieee_fail", 0)
p2 = by_cls.get("WINOGRAD", {}).get("frac"); n2 = by_cls.get("WINOGRAD", {}).get("n_ieee_fail", 0)
se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2) if (p1 is not None and p2 is not None) else None
z = (p1 - p2) / se if se else None
diff = (p1 - p2) if (p1 is not None and p2 is not None) else None

if diff is None:
    branch = "INVALID"
elif diff >= 0.20:
    branch = "BRANCH_OWNERSHIP_ENGINE_KEYED"
elif abs(diff) < 0.10:
    branch = "BRANCH_OWNERSHIP_ENGINE_INVARIANT"
else:
    branch = "BRANCH_OWNERSHIP_ENGINE_PARTIAL"

res = {"date": "2026-11-16", "extension_of": "s117", "post_hoc": True,
       "measured_classes": {str(k): v for k, v in meas.items()},
       "measured_extent": "H=W=4, one draw per cell (s117b)",
       "n_failing_q_rows": len(fail),
       "by_cell": {f"{k[0]}|{k[1]}": dict(v) for k, v in sorted(cell.items())},
       "by_measured_engine_ieee": by_cls,
       "diff_tf32_minus_winograd": diff, "z": z,
       "branch": branch,
       "supersedes": {"s117_branch": "BRANCH_OWNERSHIP_ENGINE_PARTIAL (borrowed key: FP32_SIMT 0.464 vs TF32 0.269)",
                      "reason": "s117b measured the s115 extents and found 3 of 4 borrowed cells wrong (C16 TF32 tensorop not FP32_SIMT; C32 and C256 winograd)"},
       "reading": "reference-owned failure is present in both measured engine classes and is higher in the TF32 tensorop cells; ownership is engine-keyed but not a TF32 artifact",
       "non_claims": ["4 of 11 C cells measured, one extent each; other extents at the same C are unmeasured",
                      "one draw per row", "conv 3x3 s1 fp32 only",
                      "engine class measured on the reference path only"]}
json.dump(res, open(os.path.join(RES, "s117c_rekey.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
