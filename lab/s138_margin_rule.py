#!/usr/bin/env python3
"""s138: margin-keyed (measured-realization) rule vs s58 arm-class baseline on gemm cells.
Frozen prereg: lab/s138_margin_rule_prereg.md (committed before execution).
CPU-only rescoring of committed artifacts: s128 cells + s135 cards v2. No GPU, no re-measurement.
"""
import gzip
import json, os, hashlib, math

LAB = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(LAB, "results")
GATE = 1.0
OUT = os.path.join(RES, "s138_margin_rule.json")


def load_jsonl(p):
    for cand in (p, p + ".gz"):
        if os.path.exists(cand):
            op = gzip.open if cand.endswith(".gz") else open
            with op(cand, "rt") as f:
                return [json.loads(l) for l in f if l.strip()]
    raise FileNotFoundError(p)


def _load_jsonl_unused(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - hw), 6), round(min(1.0, c + hw), 6)]


def main():
    cards = load_jsonl(os.path.join(RES, "s135_reference_cards_v2.jsonl"))
    by_task = {}
    for c in cards:
        t = c["task"]
        key = (t["level"], t["problem_id"])
        dev = c.get("deviation", {}).get("gate_1e-4", {})
        by_task[key] = dict(
            op_class=c.get("op_class"),
            rho_B=(dev.get("B") or {}).get("rho_ew"),
            rho_A=(dev.get("A") or {}).get("rho_ew"),
            ab_bit=(c.get("type_b") or {}).get("a_b_bit_identical"),
            label_B=(c.get("reference") or {}).get("label_B"),
        )
    s128 = json.load(open(os.path.join(RES, "s128_analysis.json")))
    rows = s128["rows"]

    cells = []
    tieout = []
    for r in rows:
        key = (r["level"], r["pid"])
        card = by_task.get(key)
        rec = dict(level=r["level"], pid=r["pid"], op_class=r["op_class"], arm=r["arm"],
                   rho_ref=r["rho_ref"], rho_cand=r["rho_cand"], actual=bool(r["actual"]),
                   card_present=card is not None)
        if card is None:
            rec["card"] = None
            rec["M"] = None
            cells.append(rec)
            continue
        rec["card"] = dict(rho_B=card["rho_B"], rho_A=card["rho_A"], ab_bit=card["ab_bit"])
        # Q2 tie-out: card rho_B vs s128 rho_ref (both draw 0)
        if card["rho_B"] is not None and r["rho_ref"]:
            rel = abs(card["rho_B"] - r["rho_ref"]) / max(abs(r["rho_ref"]), 1e-30)
            rec["tieout_rel"] = rel
            tieout.append(dict(level=r["level"], pid=r["pid"], arm=r["arm"],
                               card_rho_B=card["rho_B"], s128_rho_ref=r["rho_ref"], rel=rel))
        # frozen rule M
        same = (r["arm"] == "compile_B") or (r["arm"] in ("ref_A", "compile_off") and card["ab_bit"] is True)
        margin_pass = (card["rho_B"] is not None and card["rho_B"] <= GATE)
        rec["same_measured_realization"] = bool(same)
        rec["margin_pass"] = bool(margin_pass)
        rec["M"] = bool(same or margin_pass)
        rec["B0"] = r["arm"] in ("compile_B", "ref_A")
        rec["B1"] = True
        rec["ORACLE"] = bool(r["rho_cand"] <= GATE)
        cells.append(rec)

    def score(subset, key):
        n = len(subset)
        k = sum(1 for c in subset if c.get(key) is not None and c[key] == c["actual"])
        return dict(n=n, correct=k, accuracy=(k / n if n else None), wilson=wilson(k, n))

    gemm = [c for c in cells if c["op_class"] == "gemm"]
    allc = [c for c in cells if c.get("M") is not None]
    out = dict(
        prereg="lab/s138_margin_rule_prereg.md",
        date="2026-11-30",
        inputs=dict(s128=sha(os.path.join(RES, "s128_analysis.json")),
                    cards=sha(os.path.join(RES, "s135_reference_cards_v2.jsonl"))),
        gate=GATE, bar_s58=0.964286,
        n_cells_total=len(cells), n_cells_scored=len(allc), n_gemm=len(gemm),
        gemm={k: score(gemm, k) for k in ("M", "B0", "B1", "ORACLE")},
        all={k: score(allc, k) for k in ("M", "B0", "B1", "ORACLE")},
        gemm_actual_pass=sum(1 for c in gemm if c["actual"]),
        all_actual_pass=sum(1 for c in allc if c["actual"]),
        tieout_max_rel=max([t["rel"] for t in tieout], default=None),
        tieout_n=len(tieout),
        tieout_bad=[t for t in tieout if t["rel"] > 1e-3],
        cells=cells,
    )
    gM = out["gemm"]["M"]["accuracy"]
    gB0 = out["gemm"]["B0"]["accuracy"]
    out["kill"] = dict(
        threshold=0.964286,
        M_at_or_below_bar=(gM is not None and gM <= 0.964286),
        M_not_better_than_B0=(gM is not None and gB0 is not None and gM <= gB0),
    )
    out["kill"]["fired"] = out["kill"]["M_at_or_below_bar"] or out["kill"]["M_not_better_than_B0"]
    out["branch"] = "SELECTOR_KILLED_ROUTE_C" if out["kill"]["fired"] else "SELECTOR_MARGIN_HOLDS"
    # error table
    errs = [dict(level=c["level"], pid=c["pid"], op_class=c["op_class"], arm=c["arm"],
                 rho_ref=c["rho_ref"], rho_cand=c["rho_cand"], actual=c["actual"], M=c["M"],
                 same=c["same_measured_realization"], margin_pass=c["margin_pass"],
                 card_rho_B=c["card"]["rho_B"] if c.get("card") else None)
            for c in allc if c["M"] != c["actual"]]
    out["M_errors"] = errs
    out["M_error_classes"] = {
        "false_reject": sum(1 for e in errs if not e["M"] and e["actual"]),
        "false_accept": sum(1 for e in errs if e["M"] and not e["actual"]),
    }
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("n_gemm", "gemm", "gemm_actual_pass", "all", "all_actual_pass",
                                         "branch", "kill", "M_error_classes", "tieout_n",
                                         "tieout_max_rel")}, indent=1))
    print("M_errors:", json.dumps(out["M_errors"], indent=1)[:1800])
    print("OUT", OUT, sha(OUT))


if __name__ == "__main__":
    main()
