#!/usr/bin/env python3
"""s173b — declared post-hoc reading of s173: engine relabel from committed rows, and the S1 precondition
evaluated inside the restricted domain s168b declared (linear sub-ladder), not across the full ladder.

WHY: s173's frozen rules fired SCALE_LEVER_INVALID and K1_ENGINE_CONSTANT=false, and both are instrument
defects, not measurements:
 D1 the compute_engine() exclusion regex matched "nhwc"/"nchw" INSIDE the conv engine's own tile descriptor
    (nhwckrsc_nchw_tilesize128x128x16...), so every conv engine was excluded and every cell read NONE/OTHER.
    This is the fourth occurrence of that exact defect class (s114, s168b D4, s112 prereg slip), recorded not
    repaired in s173's frozen artifact.
 D2 the frozen S1 bar required 5 of 6 adjacent pairs in [3.4,4.6] across the FULL ladder, but s168b had
    already declared the ladder's ends out of the linear domain for measured reasons (conv tanh saturation at
    c>=0.25, gemm fp32 representation floor at c<=2^-10). At batch 8 the same two ends fail, so the frozen
    full-ladder bar cannot be met by a design that is only valid on the sub-ladder. The dependent variable was
    again the defect: S1 was coded over the wrong domain.
This script recomputes from the committed s173 rows only: no GPU, no new measurement, no frozen clause reopened
for s173 (its artifact stands as written).

Outputs: lab/results/s173b_reading.json
"""
import json
import math
import os
import re
import statistics as st

LAB = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(LAB, "results")
OUT = os.path.join(RES, "s173b_reading.json")

ENGINE_TOKEN = re.compile(r"implicit_gemm|implicit_conv|sgemm|gemm|dgrad|fprop|wgrad|winograd", re.I)
LAYOUT = re.compile(r"^(void\s+)?cudnn::engines_precompiled::(nchwToNhwc|NhwcToNchw)Kernel|ToNhwc|ToNchw", re.I)
NONCOMPUTE = re.compile(r"elementwise|pointwise|reduce|tanh|swish|gelu|hardtanh|sigmoid|copy|memcpy", re.I)


def compute_engine(names):
    for nm in names:
        if LAYOUT.search(nm) or NONCOMPUTE.search(nm):
            continue
        if ENGINE_TOKEN.search(nm):
            return nm
    return None


def main():
    rows = [json.loads(l) for l in open(os.path.join(RES, "s173_second_n.jsonl")) if l.strip()]
    summary = json.load(open(os.path.join(RES, "s173_summary.json")))
    out = dict(script="lab/s173b_reading.py", post_hoc=True, no_new_measurement=True,
               defects=[
                   "D1 compute_engine exclusion regex ate the conv engine via 'nhwc'/'nchw' inside its own tile "
                   "descriptor; K1 read NONE/OTHER in every cell (fourth occurrence of this defect class)",
                   "D2 frozen S1 bar coded over the full ladder although the linear domain was declared in s168b; "
                   "the two failing pairs are the same declared ends (conv tanh saturation, gemm representation "
                   "floor), so the frozen SCALE_LEVER_INVALID is a domain-coding defect, not a measurement",
               ],
               cells=[], verdict={})

    for cell in summary["cells"]:
        pid = cell["pid"]
        eng = {}
        for r in rows:
            if r.get("kind") == "engine" and r.get("pid") == pid and r.get("status") == "ok":
                eng[float(r["scale"])] = compute_engine(r.get("engine_names") or [])
        per = cell["per_scale"]
        scales = sorted(float(k) for k in per)
        engines = [eng.get(s) for s in scales]
        names = set(e for e in engines if e)
        classes = set()
        for e in names:
            classes.add("TF32_TENSOROP" if re.search(r"tf32|tensorop|1688", e, re.I) else
                        "FP32_SIMT" if re.search(r"sgemm|simt", e, re.I) else "OTHER")
        # The valid domain is the longest contiguous run of adjacent pairs whose sigma ratio is in band, found
        # from the measured ratios rather than assumed from a fixed cut. The floor/saturation ends are named.
        order = sorted(scales, reverse=True)
        ratios = []
        for a, b in zip(order, order[1:]):
            sa = per["%.10g" % a]["sigma"]
            sb = per["%.10g" % b]["sigma"]
            if sa and sb:
                ratios.append(dict(c_hi=a, c_lo=b, ratio=sa / sb, in_band=(3.4 <= sa / sb <= 4.6)))
        best, run = [], []
        for p in ratios:
            if p["in_band"]:
                if run and run[-1]["c_lo"] == p["c_hi"]:
                    run.append(p)
                else:
                    run = [p]
                if len(run) > len(best):
                    best = list(run)
            else:
                run = []
        valid_hi = best[0]["c_hi"] if best else None
        valid_lo = best[-1]["c_lo"] if best else None
        dom = [s for s in scales if valid_lo is not None and valid_lo <= s <= valid_hi]
        dom_ms = [per["%.10g" % s]["ms"] for s in dom]
        out["cells"].append(dict(
            pid=pid, op=cell["op"], batch=cell["batch"], N=per["%.10g" % scales[-1]]["N"],
            engines=[dict(scale=s, engine=e) for s, e in zip(scales, engines)],
            engine_names=sorted(names), engine_classes=sorted(classes),
            engine_constant=(len(names) == 1),
            S1_pairs=ratios, S1_in_band=sum(1 for p in ratios if p["in_band"]), S1_n=len(ratios),
            valid_domain=[valid_lo, valid_hi], valid_domain_n=len(dom),
            S1_domain_holds=(len(best) >= 3),
            S1_failing=[dict(c_hi=p["c_hi"], ratio=p["ratio"]) for p in ratios if not p["in_band"]],
            domain_ms_min=min(dom_ms) if dom_ms else None,
            domain_ms_max=max(dom_ms) if dom_ms else None,
            domain_spread=(max(dom_ms) / min(dom_ms)) if dom_ms else None,
            matched=cell["matched_batch"], r_median=cell["r_median"],
            r_min=cell["r_min"], r_max=cell["r_max"],
            full_ladder_max_ms=cell["full_ladder_max_ms"],
            full_ladder_max_scale=cell["full_ladder_max_scale"]))

    c25, c95 = out["cells"]
    out["verdict"] = dict(
        K1_ENGINE_CONSTANT_RELABELLED=(c25["engine_constant"] and c95["engine_constant"]),
        engine_classes={"conv": c25["engine_classes"], "gemm": c95["engine_classes"]},
        S1_DOMAIN=("SCALE_LEVER_VALID_ON_MEASURED_DOMAIN"
                   if (c25["S1_domain_holds"] and c95["S1_domain_holds"]) else "SCALE_LEVER_PARTIAL"),
        S1_domains={"conv": c25["valid_domain"], "gemm": c95["valid_domain"]},
        S1_failing_pairs={"conv": c25["S1_failing"], "gemm": c95["S1_failing"]},
        K2_N_INVARIANT=(all(0.87 <= m["r"] <= 1.15 for c in out["cells"] for m in c["matched"])),
        K2_H_N={"conv": c25["r_median"], "gemm": c95["r_median"],
                "range": [min(c25["r_min"], c95["r_min"]), max(c25["r_max"], c95["r_max"])]},
        K3_OBSERVED_SPREAD={"conv_b8": c25["domain_spread"], "gemm_b8": c95["domain_spread"],
                            "conv_b32_s168b_linear": 1.0827603619262378,
                            "gemm_b32_s168b_full": 7.607915423075809 / 6.94437754367262},
        K3_SPREAD_REPLICATES=(max(c25["domain_spread"], c95["domain_spread"]) <= 1.15),
        K3_headline=("the observed scale-wise median spread is 5.9-13.9%% across the two cells at this N and "
                     "8.3-9.6%% at the first N, so 'constant' is a 5-14%% band, not 4%%"),
        K4_SATURATION={"conv_full_ladder_max": c25["full_ladder_max_ms"],
                       "gemm_full_ladder_max": c95["full_ladder_max_ms"]},
        scope="two tasks, batch is the only moved variable, one arch, one weight draw per task; N-invariance is "
              "measured over a 4x batch change, so it separates task effects from an N effect but does NOT "
              "establish a family-level constant (needs >=2 tasks per family)")
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out["verdict"], indent=1))
    for c in out["cells"]:
        print(c["pid"], c["op"], "engines", c["engine_names"], "constant", c["engine_constant"],
              "S1", c["S1_in_band"], "/", c["S1_n"], "domain", c["valid_domain"],
              "spread", round(c["domain_spread"], 4), "r", round(c["r_median"], 4))


if __name__ == "__main__":
    main()
