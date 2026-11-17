#!/usr/bin/env python3
"""s119b — Q2 of the s119 prereg: re-key s115's failing arm-checks by each row's OWN measured
tuple class (no borrow), plus a declared post-hoc relabel of the s119 records to a pipeline rule.

Relabel rationale (declared post-hoc, from the s119 records themselves): at C_in=256 the s117b/s119
tie-out disagreed (WINOGRAD vs FP32_SIMT) while the stored event lists show BOTH a winograd pipeline
(filter+data+output transforms, 0.51-0.56 of device time) AND a cutlass SIMT sgemm that IS that
pipeline's multiply stage (0.42-0.51). Top-1 dominance therefore flips with the draw. Rule: a conv
runs winograd when both winogradForwardData4x4 and winogradForwardOutput4x4 are present; the class
then names the pipeline, not the stage that happens to dominate. Everything else keeps s119's
dominance rule. Writes lab/results/s119b_rekey_full.json. CPU only."""
import json, os, math, collections

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

s119 = json.load(open(os.path.join(RES, "s119_engine_extent.json")))


def relabel(rec):
    names = [e["name"] for e in rec["events"]]
    if any("winogradForwardData4x4" in n for n in names) and any("winogradForwardOutput4x4" in n for n in names):
        return "WINOGRAD_PIPELINE"
    if rec["class"] == "NO_ENGINE":
        if any("direct_kernel" in n for n in names):
            return "DIRECT_CUDNN"
        return "NO_ENGINE"
    return rec["class"]


by_tuple = {}
relabel_counts = collections.Counter()
for r in s119["rows"]:
    t = tuple(r["tuple"])
    new = relabel(r)
    relabel_counts[new] += 1
    by_tuple[t] = {"class_s119_dominance": r["class"], "class_relabelled": new,
                   "engine_share": r["engine_share"], "top1": r["top1"],
                   "events": [(e["name"], round(e["share"], 4)) for e in r["events"][:6]]}

rows = [json.loads(l) for l in open(os.path.join(RES, "r1_conv_gated.jsonl"))]
fail = []
unmatched = 0
for r in rows:
    t = (r["H"], r["W"], r["C"], r["CO"])
    cls = by_tuple.get(t, {}).get("class_relabelled")
    if cls is None:
        unmatched += 1
        cls = "UNMEASURED"
    for vn, v in r["variants"].items():
        if vn.startswith("torch"):
            continue
        if v.get("pass_1e4"):
            continue
        if v.get("err_vs_fp32ref") is None or not v.get("max_abs_err"):
            continue
        q = v["err_vs_fp32ref"] / v["max_abs_err"]
        c = "REFERENCE_OWNED" if q < 0.5 else ("CANDIDATE_OWNED" if q > 2.0 else "SHARED")
        fail.append({"tuple": t, "C": r["C"], "prec": v.get("precision"), "q": q,
                     "own": c, "engine": cls})

assert len(fail) == 540, f"tie-out to s115 failed: {len(fail)} != 540"

by_cls = {}
for e in sorted({f["engine"] for f in fail}):
    sel = [f for f in fail if f["engine"] == e and f["prec"] == "ieee"]
    if not sel:
        continue
    ref = sum(1 for f in sel if f["own"] == "REFERENCE_OWNED")
    by_cls[e] = {"n_ieee_fail": len(sel), "n_reference_owned": ref, "frac": ref / len(sel),
                 "n_rows": len({f["tuple"] for f in sel})}

p1 = by_cls.get("TF32_TENSOROP", {}).get("frac")
n1 = by_cls.get("TF32_TENSOROP", {}).get("n_ieee_fail", 0)
p2 = by_cls.get("WINOGRAD_PIPELINE", {}).get("frac")
n2 = by_cls.get("WINOGRAD_PIPELINE", {}).get("n_ieee_fail", 0)
diff = (p1 - p2) if (p1 is not None and p2 is not None) else None
se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2) if diff is not None else None
z = (diff / se) if se else None

if diff is None:
    branch = "INVALID"
elif diff >= 0.15 and z is not None and z >= 2.0:
    branch = "BRANCH_OWNERSHIP_CLASS_KEYED_FULL"
elif abs(diff) < 0.10:
    branch = "BRANCH_OWNERSHIP_CLASS_NOT_KEYED"
else:
    branch = "BRANCH_OWNERSHIP_CLASS_PARTIAL"

# per-C_in class profile under both rules (Q1 detail)
prof = {}
for (H, W, C, CO), v in sorted(by_tuple.items()):
    prof.setdefault(str(C), []).append({"H": H, "dominance": v["class_s119_dominance"],
                                        "relabelled": v["class_relabelled"],
                                        "engine_share": round(v["engine_share"], 3)})

# dominance-instability: cells where both winograd transforms and a gemm are present
mixed = [{"tuple": list(t), "dominance": v["class_s119_dominance"], "relabelled": v["class_relabelled"],
          "shares": v["events"][:4]}
         for t, v in sorted(by_tuple.items())
         if v["class_s119_dominance"] != v["class_relabelled"]]

res = {"date": "2026-11-17", "prereg": "lab/s119_prereg.md", "leg": "s119b",
       "question": "Q2 of s119: ownership re-keyed by each row's own measured tuple class",
       "tie_out_s115_failing_rows": len(fail), "tie_out_ok": len(fail) == 540,
       "unmatched_rows": unmatched,
       "relabel_rule": "WINOGRAD_PIPELINE when winogradForwardData4x4 AND winogradForwardOutput4x4 present; DIRECT_CUDNN when a cudnn direct kernel is the only compute kernel",
       "relabel_counts": dict(relabel_counts),
       "dominance_vs_relabelled": mixed,
       "per_c_in_profile": prof,
       "by_class_ieee": by_cls,
       "diff_tf32_minus_winograd": diff, "z": z, "branch": branch,
       "supersedes": {"s117c": "0.739 vs 0.533 (diff 0.206, z 2.91) keyed by ONE extent per C_in at H=W=4",
                      "s117": "borrowed 211x211 dispatch cells (3 of 4 wrong)"},
       "non_claims": ["one draw per tuple", "reference path only", "no timing claimed",
                      "conv 3x3 s1 p1 fp32 only", "covers the 56 s115 rows, not the benchmark",
                      "class is a pipeline observation on the reference path; the sgemm inside a winograd pipeline is its multiply stage"]}
json.dump(res, open(os.path.join(RES, "s119b_rekey_full.json"), "w"), indent=1)
print(json.dumps({k: res[k] for k in ("relabel_counts", "by_class_ieee", "diff_tf32_minus_winograd",
                                      "z", "branch", "unmatched_rows")}, indent=1))
print("MIXED cells:", len(mixed))
for m in mixed:
    print(" ", m["tuple"], m["dominance"], "->", m["relabelled"], [s[0][:40] for s in m["shares"][:3]])
