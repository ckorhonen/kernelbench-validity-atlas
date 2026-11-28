#!/usr/bin/env python3
"""s128 analysis: score the frozen reference-conditional rule R* and the arm-class baseline B0
against the benchmark's own 1e-4 verdict on the stratified sample. CPU only, committed records."""
import json, os, sys, glob
import math

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
OUT = os.path.join(D, "s128_analysis.json")
REF_PROC = (True, True)
ARM_PROC = {"compile_B": (True, True), "compile_off": (False, False), "ref_A": (False, True)}
TF32_ARM = {"compile_B": True, "compile_off": False, "ref_A": True}


def load():
    rows = {}
    for f in ("s128_selector.jsonl", "s128_selector_retry.jsonl"):
        p = os.path.join(D, f)
        if not os.path.exists(p):
            continue
        for line in open(p):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("ok"):
                rows[(r["level"], r["pid"])] = r
    return rows


def rule_R(arm, rho_ref):
    if ARM_PROC[arm] == REF_PROC:
        return True
    return rho_ref <= 1.0


def rule_R_measured(arm, rho_ref, bit_identical):
    if bit_identical:
        return True
    return rho_ref <= 1.0


def rule_B0(arm):
    return TF32_ARM[arm]


def spearman(xs, ys):
    def rank(v):
        s = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0]*len(v)
        i = 0
        while i < len(s):
            j = i
            while j+1 < len(s) and v[s[j+1]] == v[s[i]]:
                j += 1
            avg = (i+j)/2.0 + 1
            for k in range(i, j+1):
                r[s[k]] = avg
            i = j+1
        return r
    rx, ry = rank(xs), rank(ys)
    n = len(xs)
    mx, my = sum(rx)/n, sum(ry)/n
    num = sum((a-mx)*(b-my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a-mx)**2 for a in rx)*sum((b-my)**2 for b in ry))
    return num/den if den else None


def main():
    rows = load()
    cells = []
    fam = {}
    for (l, p), r in sorted(rows.items()):
        rd = r.get("ref_dev", {}).get("0.0001", {})
        rho_ref = rd.get("rho")
        sc = r.get("scoring", {})
        for arm, a in sc.items():
            if not a.get("ok"):
                continue
            c = a.get("0.0001")
            if not c:
                continue
            actual = bool(c["pass_ref"])
            pred_R = rule_R(arm, rho_ref)
            pred_Rm = rule_R_measured(arm, rho_ref, bool(c["vs_ref"]["rho"] == 0.0))
            pred_B0 = rule_B0(arm)
            cells.append(dict(level=l, pid=p, op_class=r["op_class"], arm=arm,
                              rho_ref=rho_ref, actual=actual, pred_R=pred_R, pred_Rm=pred_Rm,
                              pred_B0=pred_B0, rho_cand=c["vs_ref"]["rho"],
                              frac_ref=c["vs_ref"]["frac"], pass_anchor=c["pass_anchor"],
                              false_reject=c["false_reject"], false_accept=c["false_accept"]))
            fam.setdefault(r["op_class"], []).append((arm, actual, c))

    n = len(cells)
    acc = lambda k: sum(1 for c in cells if c[k] == c["actual"]) / n
    res = dict(n_rows=len(rows), n_cells=n,
               accuracy_R=acc("pred_R"), accuracy_R_measured=acc("pred_Rm"),
               accuracy_B0=acc("pred_B0"),
               accuracy_B1=sum(1 for c in cells if c["actual"]) / n,
               kill_threshold=0.964286,
               kill_fired_R=bool(acc("pred_R") <= 0.964286),
               kill_fired_R_measured=bool(acc("pred_Rm") <= 0.964286))
    # candidate-only (compile arms) decomposition
    cand = [c for c in cells if c["arm"] in ("compile_B", "compile_off")]
    res["candidate_only"] = dict(
        n=len(cand),
        accuracy_R=sum(1 for c in cand if c["pred_R"] == c["actual"])/len(cand),
        accuracy_R_measured=sum(1 for c in cand if c["pred_Rm"] == c["actual"])/len(cand),
        accuracy_B0=sum(1 for c in cand if c["pred_B0"] == c["actual"])/len(cand))
    # per-arm
    res["per_arm"] = {}
    for arm in ("compile_B", "compile_off", "ref_A"):
        sub = [c for c in cells if c["arm"] == arm]
        if not sub:
            continue
        res["per_arm"][arm] = dict(n=len(sub),
            accuracy_R=sum(1 for c in sub if c["pred_R"] == c["actual"])/len(sub),
            accuracy_R_measured=sum(1 for c in sub if c["pred_Rm"] == c["actual"])/len(sub),
            accuracy_B0=sum(1 for c in sub if c["pred_B0"] == c["actual"])/len(sub),
            n_actual_pass=sum(1 for c in sub if c["actual"]))
    # named failures of R*
    res["failures_R"] = [dict(level=c["level"], pid=c["pid"], op_class=c["op_class"], arm=c["arm"],
                              rho_ref=c["rho_ref"], rho_cand=c["rho_cand"], actual=c["actual"],
                              pred=c["pred_R"], pred_measured=c["pred_Rm"])
                         for c in cells if c["pred_R"] != c["actual"]]
    res["failures_R_measured"] = [dict(level=c["level"], pid=c["pid"], op_class=c["op_class"], arm=c["arm"],
                                       rho_ref=c["rho_ref"], rho_cand=c["rho_cand"], actual=c["actual"])
                                  for c in cells if c["pred_Rm"] != c["actual"]]
    # Q2 margin diagnostic
    pairs = [(c["rho_ref"], c["rho_cand"]) for c in cells
             if c["arm"] != "compile_B" and c["rho_ref"] and c["rho_ref"] > 0 and c["rho_cand"] > 0]
    res["Q2_spearman_rho_ref_vs_cand"] = spearman([a for a, _ in pairs], [b for _, b in pairs]) if len(pairs) >= 5 else None
    res["Q2_n"] = len(pairs)
    # Q4 inversion by family
    inv = {}
    for c in cells:
        if c["arm"] == "compile_B":
            continue
        key = c["op_class"]
        d = inv.setdefault(key, dict(n=0, false_reject=0, false_accept=0, decidable=0))
        d["n"] += 1
        d["false_reject"] += int(bool(c["false_reject"]))
        d["false_accept"] += int(bool(c["false_accept"]))
        d["decidable"] += int(bool(c["pass_anchor"] != c["pass_anchor"] is False) or True)
    res["Q4_inversion_by_family"] = inv
    # Q3 1e-2 agreement between compile arms per row
    agree = 0; tot = 0; detail = []
    for (l, p), r in sorted(rows.items()):
        sc = r.get("scoring", {})
        a, b = sc.get("compile_B", {}), sc.get("compile_off", {})
        if not (a.get("ok") and b.get("ok")):
            continue
        ca, cb = a.get("0.01"), b.get("0.01")
        if not (ca and cb):
            continue
        tot += 1
        same = bool(ca["pass_ref"] == cb["pass_ref"])
        agree += int(same)
        detail.append(dict(level=l, pid=p, op_class=r["op_class"], agree=same,
                           compile_B_pass=ca["pass_ref"], compile_off_pass=cb["pass_ref"]))
    res["Q3"] = dict(n_rows=tot, agreement=agree/tot if tot else None, rows=detail)
    # K3 tie-out to s126/s127 on shared rows
    tie = {}
    for f in ("s126_consequence.jsonl", "s127_consequence_gemm.jsonl"):
        p = os.path.join(D, f)
        if not os.path.exists(p):
            continue
        for line in open(p):
            r = json.loads(line)
            if not r.get("ok"):
                continue
            tie[(r["level"], r["pid"])] = r
    t = []
    for key in ((2, 14), (2, 18), (1, 66), (2, 48)):
        if key in rows and key in tie:
            a = rows[key].get("ref_dev", {}).get("0.0001", {}).get("rho")
            b = tie[key].get("ref_dev", {}).get("0.0001", {}).get("rho")
            if a is not None and b is not None:
                t.append(dict(level=key[0], pid=key[1], mine=a, s126=a and b,
                              rel=abs(a-b)/max(abs(b), 1e-30)))
    res["K3_tieout"] = t
    # instrument checks
    res["K1_all_bit_identical"] = sum(1 for r in rows.values() if r.get("K1_bit_identical")) / max(len(rows), 1)
    rels = [(r.get("ref_dev", {}).get("0.0001", {}).get("self_rel")) for r in rows.values()]
    rels = [x for x in rels if x is not None]
    res["K2_max_self_rel"] = max(rels) if rels else None
    res["anchor_paths"] = sorted({str(r.get("ref_dev", {}).get("0.0001", {}).get("path")) for r in rows.values()})
    res["rows"] = cells
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "Q3", "Q4_inversion_by_family")}, indent=1)[:3000])
    print("Q3", res["Q3"]["n_rows"], res["Q3"]["agreement"])
    print("Q4", json.dumps(res["Q4_inversion_by_family"]))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
