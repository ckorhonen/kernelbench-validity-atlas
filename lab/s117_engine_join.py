#!/usr/bin/env python3
"""s117 — named-engine join to the s115 arm rows (M2). CPU only, committed rows.
Frozen rule verbatim from lab/s117_prereg.md. Writes lab/results/s117_engine_join.json."""
import json, os, collections, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
rows = [json.loads(l) for l in open(os.path.join(RES, "r1_conv_gated.jsonl"))]

MEASURED = {8: ("FP32_SIMT", "implicit_convolve_sgemm"),
            16: ("FP32_SIMT", "implicit_convolve_sgemm"),
            32: ("TF32_TENSOROP", "cutlass_tensorop_s1688fprop_optimized_tf32_128x64_32x3_nhwc_align4"),
            64: ("TF32_TENSOROP", "cutlass_tensorop_s1688fprop_optimized_tf32_128x64_32x3_nhwc_align4"),
            192: ("TF32_TENSOROP", "cutlass_tensorop_s1688fprop_optimized_tf32_128x64_32x3_nhwc_align4"),
            256: ("TF32_TENSOROP", "cutlass tensorop (s104b instance)")}
BRACKETS = [(8, 16), (32, 64), (64, 192), (192, 256)]  # mechanical fix pre-record: (8,16) omitted from the first listing

def classify(cin):
    if cin in MEASURED:
        return MEASURED[cin][0], MEASURED[cin][1], "MEASURED_EXACT"
    for a, b in BRACKETS:
        if a < cin < b:
            return MEASURED[a][0], MEASURED[a][1], "MEASURED_BRACKET"
    if cin < 8:
        return "FP32_SIMT", "implicit_convolve_sgemm", "EXTRAPOLATED"
    if cin > 256:
        return "TF32_TENSOROP", "cutlass tensorop (extrapolated)", "EXTRAPOLATED"
    if 16 < cin < 32:
        return "UNRESOLVED", None, "UNRESOLVED_GAP"
    raise RuntimeError(f"unhandled C_in {cin}")

checks = []
total_checks = 0
for r in rows:
    cls, inst, cov = classify(r["C"])
    for vn, v in r["variants"].items():
        total_checks += 1
        if vn.startswith("torch"):
            continue
        checks.append({"task": f"{r['tag']}_N{r['N']}_H{r['H']}_W{r['W']}_C{r['C']}_CO{r['CO']}",
                       "C_in": r["C"], "engine_class": cls, "engine_instance": inst, "coverage": cov,
                       "variant": vn, "precision": v.get("precision"),
                       "pass_1e4": bool(v.get("pass_1e4")),
                       "max_abs_err": v.get("max_abs_err"),
                       "err_vs_fp32ref": v.get("err_vs_fp32ref")})

fail = [c for c in checks if not c["pass_1e4"]]
qrows = []
for c in fail:
    if c["err_vs_fp32ref"] is None or not c["max_abs_err"]:
        continue
    q = c["err_vs_fp32ref"] / c["max_abs_err"]
    cls = "REFERENCE_OWNED" if q < 0.5 else ("CANDIDATE_OWNED" if q > 2.0 else "SHARED")
    qrows.append({**c, "q": q, "class": cls})

cov_counts = collections.Counter(c["coverage"] for c in checks)
k1 = {"n_rows": len(rows), "arm_checks": total_checks, "hand": len(checks), "hand_fail": len(fail),
      "n_q_rows": len(qrows),
      "class_counts": dict(collections.Counter(x["class"] for x in qrows)),
      "rows_with_reference_owned_failure": len({x["task"] for x in qrows if x["class"] == "REFERENCE_OWNED"})}
k1_ok = (k1["n_rows"] == 56 and k1["arm_checks"] == 672 and k1["hand_fail"] == 540
         and k1["n_q_rows"] == 540 and k1["class_counts"].get("REFERENCE_OWNED") == 175
         and k1["class_counts"].get("SHARED") == 365)
k2_ok = (cov_counts.get("UNRESOLVED_GAP", 0) + sum(v for k, v in cov_counts.items() if k != "UNRESOLVED_GAP")
         == len(checks))

by_engine = {}
for e in ("FP32_SIMT", "TF32_TENSOROP", "UNRESOLVED"):
    sel = [x for x in qrows if x["engine_class"] == e]
    if not sel:
        by_engine[e] = {"n": 0}
        continue
    ref = [x for x in sel if x["class"] == "REFERENCE_OWNED"]
    by_engine[e] = {"n": len(sel), "n_reference_owned": len(ref),
                    "reference_owned_frac": len(ref) / len(sel),
                    "med_q": statistics.median([x["q"] for x in sel]),
                    "n_tasks": len({x["task"] for x in sel}),
                    "n_tasks_ref_owned": len({x["task"] for x in ref})}

by_prec_engine = {}
for p in ("ieee", "tf32"):
    for e in ("FP32_SIMT", "TF32_TENSOROP"):
        sel = [x for x in qrows if x["precision"] == p and x["engine_class"] == e]
        if sel:
            ref = sum(1 for x in sel if x["class"] == "REFERENCE_OWNED")
            by_prec_engine[f"{p}|{e}"] = {"n": len(sel), "n_reference_owned": ref,
                                          "frac": ref / len(sel)}

f_simt = by_engine["FP32_SIMT"].get("reference_owned_frac")
f_tf32 = by_engine["TF32_TENSOROP"].get("reference_owned_frac")
if not (k1_ok and k2_ok):
    branch = "INVALID"
elif f_simt is None or f_tf32 is None:
    branch = "INVALID"
else:
    d = f_tf32 - f_simt
    if d >= 0.20:
        branch = "BRANCH_OWNERSHIP_ENGINE_KEYED"
    elif abs(d) < 0.10:
        branch = "BRANCH_OWNERSHIP_ENGINE_INVARIANT"
    else:
        branch = "BRANCH_OWNERSHIP_ENGINE_PARTIAL"

res = {"date": "2026-11-16", "artifact": "r1_conv_gated.jsonl", "prereg": "lab/s117_prereg.md",
       "K1": k1, "K1_ok": k1_ok, "K2_coverage": dict(cov_counts), "K2_ok": k2_ok,
       "by_engine": by_engine, "by_precision_engine": by_prec_engine,
       "diff_tf32_minus_simt": (f_tf32 - f_simt) if (f_simt is not None and f_tf32 is not None) else None,
       "branch": branch,
       "join_table_provenance": {"s101b_summary.json": "987a1a9f8b4e427a8446bf98cbc469b810eddbc78ef68530b12e9cf5957ded80",
                                 "s103b_summary.json": "0e217f3ded23b4335afe92784604506f7bd3ed4931acdd3f0a46b4d15eea5da3",
                                 "s104b_summary.json": "af8676fc3c0ed55d19d470ba9310fc930b8722568d02a98d2b55641126bec892",
                                 "s115_ownership.json": "dfab899c85ae3e80796726f5eeb3ec07165192d604226cfef801e7a52fea58a5"},
       "non_claims": ["one draw per row", "conv 3x3 s1 fp32 only",
                      "engine class borrowed from sibling shapes at matched C_in, not a per-row profile",
                      "class is a dispatch observation, not an op-class property"]}
json.dump(res, open(os.path.join(RES, "s117_engine_join.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
