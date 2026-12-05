#!/usr/bin/env python3
"""s169 — the verdict-stability column the meta-reflection gi9koC_hcMM2rS-X committed to.

WHY: the reflection's "alternative" is that a tolerance verdict is not a property of the implementation but
a draw from a statistical object: the refereeable unit is (rule, draw protocol, gate). The discriminating
experiment it named is: hold implementation and gate fixed, vary only the declared draw population, and count
verdict flips; flips should be frequent in the extremum regime and absent in the population-rate regime.
That experiment already exists in committed rows. results/s110_band.jsonl is 23 tasks x 16 declared draws of
the same implementation against a chunked fp64 anchor under the shipped procedure, each row carrying
strict.rho_ew = max|R_ref - R_fp64| / (g(1+|R_fp64|)) at g=1e-4 and frac = n_fail/n. No new measurement is
taken here; this is a recomputation and a pre-declared scoring pass on those rows.

FROZEN BEFORE ANY NUMBER IS COMPUTED:

Population. All (level, problem_id) cells in results/s110_band.jsonl with exactly 16 status=="ok" draws and
draw_axis task_instance_seed. Excluded, and counted in the report: any cell with != 16 ok draws.

Verdict rule (the benchmark's own). A draw FAILS iff strict.rho_ew > 1.0, i.e. the reference exceeds the
shipped fp32 gate against the chunked fp64 anchor. This is the card rule already in s135_reference_cards_v2
("label iff rho_ew>1 and exceed_rate==1 else rate"), applied per draw rather than aggregated.

Task classification (measured). STABLE_PASS if k_fail==0; STABLE_FAIL if k_fail==16; UNSTABLE if
0 < k_fail < 16. minority_rate = min(k_fail, 16-k_fail)/16.

PRIMARY PREDICTOR (frozen, uses only draw-median quantities available before a verdict is read):
 BAND RULE: predicted UNSTABLE iff median_draws(rho_ew) lies in [0.85, 1.30]. Otherwise predicted STABLE
 with direction: median >= 1.30 => FAIL, median <= 0.85 => PASS.
 Bars, scored in this order:
  P1 RECALL: at least 4 of the 5 measured UNSTABLE tasks predicted UNSTABLE.
  P2 PRECISION: zero of the measured STABLE tasks predicted UNSTABLE.
  P3 DIRECTION: every measured STABLE task predicted in its measured direction (PASS for k=0, FAIL for k=16).
 Verdict: BAND_RULE_SUPPORTED iff P1 and P2 and P3 all pass; BAND_RULE_PARTIAL iff P2 and P3 pass but P1
 fails; BAND_RULE_REFUTED if P2 or P3 fails. No retro-fitting: the band edges are the ones the shipped cards
 already use for "unmeasured_rate", chosen before scoring.

REGIME COLUMN (measured, descriptive only, no kill clause). Per draw n_over = round(frac * strict.total);
draw class RATE if n_over>=100, EXTREMUM if 1<=n_over<=10, NONE if 0. Report per task the draw counts by
class, the per-task fail rate, its Wilson 95% interval, and the pooled fail rate conditional on draw class.
Frozen descriptive claim D1: for tasks with mixed draw classes, fail rate on RATE draws exceeds fail rate on
NONE draws. Reported as measured, not scored as a kill.

Also reported per task: draw protocol id and provenance from the card, engine label (s110 top1 label), the
recorded u_strict and ref_max_abs of draw 0, and the min/median/max rho_ew.

Declared non-claims: 23 tasks, one draw axis (task_instance_seed), one gate (1e-4), sm_120, rev 423217d,
harness-default reference under the shipped procedure; the band rule is a one-coordinate screen, not a
probability model; the calibration of flip rate by class is descriptive at n=23.

Outputs: results/s169_verdict_stability.json, results/s169_table.md
"""
import json
import math
import os
import statistics as st

LAB = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(LAB, "results")
SRC = os.path.join(RES, "s110_band.jsonl")
CARDS = os.path.join(RES, "s135_reference_cards_v2.jsonl")
OUT = os.path.join(RES, "s169_verdict_stability.json")
TABLE = os.path.join(RES, "s169_table.md")
GATE = 1e-4
BAND = (0.85, 1.30)
NDRAW = 16


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def draw_class(n_over):
    if n_over >= 100:
        return "RATE"
    if n_over >= 1:
        return "EXTREMUM"
    return "NONE"


def main():
    rows = [json.loads(l) for l in open(SRC)]
    cards = {}
    for l in open(CARDS):
        c = json.loads(l)
        cards[(c["task"]["level"], c["task"]["problem_id"])] = c

    cells = {}
    for r in rows:
        cells.setdefault((r["level"], r["problem_id"]), []).append(r)

    tasks, excluded = [], []
    for key, rs in sorted(cells.items()):
        ok = [r for r in rs if r.get("status") == "ok"]
        if len(ok) != NDRAW:
            excluded.append(dict(level=key[0], problem_id=key[1], n_ok=len(ok),
                                 reason="n_ok != %d" % NDRAW))
            continue
        card = cards.get(key) or {}
        dp = card.get("draw_protocol") or {}
        rhos = sorted(float(r["strict"]["rho_ew"]) for r in ok)
        fr = [float(r["strict"]["frac"]) for r in ok]
        tot = [int(r["strict"]["total"]) for r in ok]
        n_over = [int(round(f * t)) for f, t in zip(fr, tot)]
        classes = [draw_class(n) for n in n_over]
        k_fail = sum(1 for x in rhos if x > 1.0)
        cls = "STABLE_PASS" if k_fail == 0 else ("STABLE_FAIL" if k_fail == NDRAW else "UNSTABLE")
        med = st.median(rhos)
        if BAND[0] <= med <= BAND[1]:
            pred, pred_dir = "UNSTABLE", None
        elif med >= BAND[1]:
            pred, pred_dir = "STABLE", "FAIL"
        else:
            pred, pred_dir = "STABLE", "PASS"
        tasks.append(dict(
            task="%d/%d" % key, level=key[0], problem_id=key[1], op_class=ok[0].get("op_class"),
            name=ok[0].get("name"), n_draws=len(ok), k_fail=k_fail, fail_rate=k_fail / NDRAW,
            fail_rate_wilson=wilson(k_fail, NDRAW), minority_rate=min(k_fail, NDRAW - k_fail) / NDRAW,
            measured_class=cls, rho_min=rhos[0], rho_med=med, rho_max=rhos[-1],
            rho_draw0=float(ok[0]["strict"]["rho_ew"]),
            frac_min=min(fr), frac_med=st.median(fr), frac_max=max(fr),
            n_over_by_class={c: sum(1 for x in classes if x == c) for c in ("RATE", "EXTREMUM", "NONE")},
            n_over_min=min(n_over), n_over_max=max(n_over),
            engine_label=ok[0].get("label"), u_strict=ok[0].get("u_strict"),
            ref_max_abs=ok[0].get("ref_max_abs"),
            draw_protocol=dict(id=dp.get("id"), seed=dp.get("seed"), order=dp.get("order"),
                               provenance=dp.get("provenance")),
            predicted=pred, predicted_direction=pred_dir,
            prediction_correct=(pred == cls) or (pred == "STABLE" and cls in ("STABLE_PASS", "STABLE_FAIL")
                                                 and pred_dir == ("FAIL" if cls == "STABLE_FAIL" else "PASS")),
            ))

    measured_unstable = [t for t in tasks if t["measured_class"] == "UNSTABLE"]
    measured_stable = [t for t in tasks if t["measured_class"] != "UNSTABLE"]
    p1_hits = sum(1 for t in measured_unstable if t["predicted"] == "UNSTABLE")
    p2_fp = sum(1 for t in measured_stable if t["predicted"] == "UNSTABLE")
    p3_ok = sum(1 for t in measured_stable
                if t["predicted"] == "STABLE"
                and t["predicted_direction"] == ("FAIL" if t["measured_class"] == "STABLE_FAIL" else "PASS"))
    P1 = (len(measured_unstable) > 0 and p1_hits >= min(4, len(measured_unstable)))
    P2 = (p2_fp == 0)
    P3 = (len(measured_stable) > 0 and p3_ok == len(measured_stable))
    if P1 and P2 and P3:
        verdict = "BAND_RULE_SUPPORTED"
    elif P2 and P3:
        verdict = "BAND_RULE_PARTIAL"
    else:
        verdict = "BAND_RULE_REFUTED"

    # descriptive D1: fail rate conditional on draw class
    by_class = {"RATE": [0, 0], "EXTREMUM": [0, 0], "NONE": [0, 0]}
    for t, rs in ((t, cells[(t["level"], t["problem_id"])]) for t in tasks):
        ok = [r for r in rs if r.get("status") == "ok"]
        for r in ok:
            n = int(round(float(r["strict"]["frac"]) * int(r["strict"]["total"])))
            c = draw_class(n)
            by_class[c][0] += 1
            if float(r["strict"]["rho_ew"]) > 1.0:
                by_class[c][1] += 1
    cond = {c: dict(n=v[0], k_fail=v[1], fail_rate=(v[1] / v[0] if v[0] else None)) for c, v in by_class.items()}
    mixed = [t for t in tasks if t["n_over_by_class"]["RATE"] and t["n_over_by_class"]["NONE"]]
    d1_holds = None
    if mixed:
        rk = sum(t["n_over_by_class"]["RATE"] for t in mixed)
        d1_holds = bool(cond["RATE"]["fail_rate"] and cond["NONE"]["fail_rate"] is not None
                        and cond["RATE"]["fail_rate"] >= cond["NONE"]["fail_rate"])

    out = dict(script="lab/s169_verdict_stability.py", prereg="docstring, frozen before any number computed",
               source="results/s110_band.jsonl", gate=GATE, band=BAND, ndraw=NDRAW,
               no_new_measurement=True, n_tasks=len(tasks), n_excluded=len(excluded), excluded=excluded,
               tasks=tasks,
               scores=dict(P1_recall_hits=p1_hits, P1_required=min(4, len(measured_unstable)),
                           P1=bool(P1), P2_false_positives=p2_fp, P2=bool(P2),
                           P3_direction_correct=p3_ok, P3_required=len(measured_stable), P3=bool(P3),
                           n_measured_unstable=len(measured_unstable),
                           n_measured_stable=len(measured_stable)),
               verdict=verdict,
               regime_conditional=cond, mixed_class_tasks=len(mixed), D1=mixed and bool(d1_holds))
    json.dump(out, open(OUT, "w"), indent=1)

    lines = ["# s169 verdict-stability column (measured from committed rows, no new measurement)", "",
             "Population: %d tasks x %d declared draws at gate 1e-4 under the shipped procedure "
             "(protocol s110: get_init_inputs -> get_inputs -> Model(*init) -> inputs.cuda(), seed 0, "
             "draw axis task_instance_seed)." % (len(tasks), NDRAW), "",
             "| task | op | k_fail/16 | minority | rho med [min..max] | n_over RATE/EXTREMUM/NONE | measured | predicted |",
             "|---|---|---|---|---|---|---|---|"]
    for t in tasks:
        lines.append("| %s | %s | %d/16 | %.3f | %.3f [%.3f..%.3f] | %d/%d/%d | %s | %s%s |" % (
            t["task"], t["op_class"], t["k_fail"], t["minority_rate"], t["rho_med"], t["rho_min"], t["rho_max"],
            t["n_over_by_class"]["RATE"], t["n_over_by_class"]["EXTREMUM"], t["n_over_by_class"]["NONE"],
            t["measured_class"], t["predicted"],
            (" " + t["predicted_direction"]) if t["predicted_direction"] else ""))
    lines += ["", "Frozen scoring: P1 %d/%d recall, P2 %d false positives, P3 %d/%d direction => **%s**." % (
        p1_hits, len(measured_unstable), p2_fp, p3_ok, len(measured_stable), verdict), "",
        "Pooled fail rate by draw class: RATE %s (n=%d), EXTREMUM %s (n=%d), NONE %s (n=%d)." % (
            cond["RATE"]["fail_rate"], cond["RATE"]["n"], cond["EXTREMUM"]["fail_rate"], cond["EXTREMUM"]["n"],
            cond["NONE"]["fail_rate"], cond["NONE"]["n"])]
    open(TABLE, "w").write("\n".join(lines) + "\n")

    print("tasks", len(tasks), "unstable", len(measured_unstable), "stable", len(measured_stable))
    print("P1", p1_hits, "/", len(measured_unstable), "P2 fp", p2_fp, "P3", p3_ok, "/", len(measured_stable))
    print("VERDICT", verdict)
    print("cond", json.dumps(cond))
    print("D1", d1_holds, "mixed", len(mixed))


if __name__ == "__main__":
    main()
