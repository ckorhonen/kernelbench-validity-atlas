#!/usr/bin/env python3
"""s123 analysis: apply the frozen s120/s121 clauses to the shared-draw artifacts. No new thresholds."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
sys.path.insert(0, HERE)
from s120_tail_falsifier import spearman  # noqa: E402

FAILING = [(2, 95), (2, 25), (2, 77)]
CONTROLS = [(2, 81), (1, 81), (2, 26)]
# s122e measured these on the s110 draw with an inline copy of the same protocol; instrument check only.
S122E_VB = {(2, 95): 4.6395e-2, (2, 25): 4.2165e-4, (2, 77): 3.125e-2, (2, 81): 1.5843e-4}


def load(name):
    p = os.path.join(OUT, name)
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p)]


def main():
    rows = load("s123_shared_draw.jsonl")
    comp = load("s123_component.jsonl")
    ok = [r for r in rows if r.get("status") == "ok"]
    err = [r for r in rows if r.get("status") != "ok"]
    in_dom = [r for r in ok if r.get("label") == "TF32_TENSOROP"]
    out_dom = [r for r in ok if r.get("label") != "TF32_TENSOROP"]
    scored = [r for r in in_dom if (r.get("frac_meas") or 0) > 0]
    zero = [r for r in in_dom if (r.get("frac_meas") or 0) == 0]

    def ratio(r, key="V_b10"):
        fp = (r.get(key) or {}).get("frac_pred")
        fm = r.get("frac_meas")
        if fp is None or not fm:
            return None
        return fp / fm

    ratios = {f"L{r['level']}-{r['pid']}": round(ratio(r), 4) for r in scored}
    bad = sum(1 for r in scored if not (0.5 <= ratio(r) <= 2.0))
    zero_pass = sum(1 for r in zero if (r.get("V_b10") or {}).get("frac_pred", 1.0) <= 1e-4)
    rho_rank = spearman([r["V_b10"]["frac_pred"] for r in in_dom], [r["frac_meas"] for r in in_dom]) \
        if len(in_dom) >= 3 else float("nan")
    k1 = rho_rank < 0.5
    k2 = bad >= 4
    verdict1 = "TAIL_FAILS_SHARED_DRAW" if (k1 or k2) else "TAIL_COMPOSES_SHARED_DRAW"

    # Q3 diagnostic: mantissa sensitivity on the scored rows
    sens = {}
    for r in scored:
        k = f"L{r['level']}-{r['pid']}"
        sens[k] = {f"b{b}": round(ratio(r, f"V_b{b}"), 4) for b in (10, 12, 14) if r.get(f"V_b{b}")}

    # Q2 component, s121 coding
    cok = [r for r in comp if r.get("status") == "ok"]
    tieout = []
    for r in cok:
        a = (r.get("V_b") or {}).get("frac_pred")
        b = r.get("s123_V_b10")
        rel = abs(a - b) / b if (a is not None and b) else None
        tieout.append(dict(row=f"L{r['level']}-{r['pid']}", rel=rel))
    k1_fail = [t for t in tieout if t["rel"] is None or t["rel"] > 1e-6]

    per_row, localised, mixed, unexplained = {}, [], [], []
    for r in cok:
        key = f"L{r['level']}-{r['pid']}"
        fm = r.get("frac_meas") or 0.0
        e = {}
        for v in ("V_w", "V_x", "V_b"):
            fp = (r.get(v) or {}).get("frac_pred")
            e[v] = None if (not fm or fp is None) else dict(explains=(0.5 <= fp / fm <= 2.0), ratio=round(fp / fm, 4))
        per_row[key] = e
        if (r["level"], r["pid"]) in FAILING:
            ex = [v for v in ("V_w", "V_x") if e[v] and e[v]["explains"]]
            if len(ex) == 1:
                localised.append(key)
            elif len(ex) == 0:
                unexplained.append(key)
            else:
                mixed.append(key)
    if k1_fail:
        verdict2 = "INSTRUMENT_FAILED"
    elif localised:
        verdict2 = "COMPONENT_LOCALISED"
    elif unexplained and len(unexplained) == len(FAILING):
        verdict2 = "COMPONENT_UNEXPLAINED"
    else:
        verdict2 = "COMPONENT_MIXED"

    # instrument check vs s122e (declared, no verdict)
    inst = {}
    for r in rows:
        k = (r.get("level"), r.get("pid"))
        if k in S122E_VB and r.get("V_b10"):
            got = r["V_b10"]["frac_pred"]
            ref = S122E_VB[k]
            inst[f"L{k[0]}-{k[1]}"] = dict(s122e=ref, s123=got, rel=abs(got - ref) / ref if ref else None)

    summary = dict(
        prereg="lab/s123_prereg.md", protocol="s110", seed=0,
        n_rows=len(rows), n_ok=len(ok), n_error=len(err),
        n_in_domain=len(in_dom), n_out_domain=len(out_dom),
        n_scored_positive=len(scored), n_zero=len(zero),
        q1=dict(rho_rank=rho_rank, k1_fire=k1, n_bad_ratio=bad, k2_fire=k2,
                zero_rows_pass=f"{zero_pass}/{len(zero)}", ratios=ratios, verdict=verdict1),
        q2=dict(k1_tieout=tieout, k1_fail=k1_fail, localised=localised, mixed=mixed,
                unexplained=unexplained, per_row=per_row, verdict=verdict2),
        q3_diagnostic=sens,
        instrument_s122e=inst,
        errors={f"L{r['level']}-{r['pid']}": r.get("error") for r in err},
        pred_vs_meas={f"L{r['level']}-{r['pid']}": dict(pred=r["V_b10"]["frac_pred"], meas=r["frac_meas"],
                                                       maxabs_pred=r["V_b10"]["maxabs_d"],
                                                       maxabs_meas=r.get("maxabs_meas"),
                                                       ref_max_abs=r.get("ref_max_abs"))
                      for r in in_dom},
    )
    json.dump(summary, open(os.path.join(OUT, "s123_summary.json"), "w"), indent=1)
    print(json.dumps({k: summary[k] for k in ("n_ok", "n_error", "n_scored_positive", "n_zero", "q1", "q3_diagnostic",
                                              "instrument_s122e", "errors")}, indent=1))
    print("Q2:", json.dumps(summary["q2"]["verdict"]), summary["q2"]["localised"], summary["q2"]["unexplained"],
          "k1_fail", k1_fail)


if __name__ == "__main__":
    main()
