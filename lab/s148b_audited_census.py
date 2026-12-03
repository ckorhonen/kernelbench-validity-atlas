#!/usr/bin/env python
"""s148b — declared post-hoc: audited census on the 191 cards under s141's completion procedure.

s148 audited the shipped labels row-by-row from recorded kernel names and found 74 of 200 labels
change, including every FP64 label. This leg re-runs the COMPLETION procedure s141 used (dominance
label, then restricted-profile label for the previously-OTHER rows, then s114's measured engine for
its 15 rows) but with s148's type-aware classifier, so the census in §3.5 can be quoted under a
label definition that survives audit rather than one that is regex inference.

No new measurement: inputs are the committed s105b profiles, s135 cards, s141 blind profiles,
s114/s114b restricted profiles. Declared post-hoc (the completion procedure was not in s148's prereg).
"""
import json
import os
import collections
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
if not os.path.isdir(RES):
    RES = os.path.join(os.path.dirname(HERE), "results")
OUT = os.path.join(RES, "s148b_audited_census.json")

def _open(path):
    if os.path.exists(path):
        return open(path)
    if os.path.exists(path + ".gz"):
        import gzip as _gz
        return _gz.open(path + ".gz", "rt")
    raise FileNotFoundError(path)


spec = importlib.util.spec_from_file_location("s148", os.path.join(HERE, "s148_label_audit.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def main():
    cards = [json.loads(l) for l in _open(os.path.join(RES, "s135_reference_cards_v2.jsonl"))]
    prof = [json.loads(l) for l in _open(os.path.join(RES, "s105b_map_engine_class.jsonl"))]
    prof_by = {(r["level"], r["problem_id"]): r for r in prof}
    blind = [json.loads(l) for l in _open(os.path.join(RES, "s141_blind_profile.jsonl"))]
    blind_by = {(b["level"], b["problem_id"]): b for b in blind}
    s114 = json.load(_open(os.path.join(RES, "s114b_engine_relabel.json")))

    # s114 measured engines by task ("L/pid" -> (class, name)); re-audit the name, do not trust the class.
    meas = {}
    for r in s114["rows"]:
        if not r.get("engine_present"):
            continue
        task = r["task"]
        lv, pid = task.split("/")
        lab, ev = m.audit_one(r.get("engine_name"))
        meas[(int(lv), int(pid))] = (lab, ev, r.get("engine_name"))

    census = collections.Counter()
    over = collections.Counter()
    rows = []
    for c in cards:
        key = (c["task"]["level"], c["task"]["problem_id"])
        base = c["reference"].get("label_B")
        source = "dominance"
        aud, ev, name = None, None, None
        if key in meas:
            aud, ev, name = meas[key]
            source = "s114_restricted_profile"
        elif key in blind_by:
            aud, ev = m.audit_one(blind_by[key].get("compute_name"))
            name = blind_by[key].get("compute_name")
            source = "s141_restricted_profile"
        if aud is None or aud in ("UNKNOWN", "OTHER_NONCOMPUTE"):
            pr = prof_by.get(key)
            if pr is not None:
                a2, e2, n2, u2 = m.classify_row(pr)
                if a2 not in ("UNKNOWN", "OTHER_NONCOMPUTE") or aud is None:
                    aud, ev, name = a2, e2, n2
                    source = "s105b_recorded_profile"
        if aud is None:
            aud = "UNKNOWN"
        rho = (((c.get("deviation") or {}).get("gate_1e-4") or {}).get("B") or {}).get("rho_ew")
        strict = rho is not None and rho > 1.0
        census[aud] += 1
        if strict:
            over[aud] += 1
        rows.append(dict(task="L%d/%d" % key, op=c["op_class"], shipped=base, audited=aud,
                         source=source, rho=rho, strict=strict, kernel=(name or "")[:140]))

    n_tf = census.get("TF32_TENSOROP", 0)
    tf_over = over.get("TF32_TENSOROP", 0)
    agree = sum(1 for r in rows if (r["audited"] == "TF32_TENSOROP") == bool(r["strict"]))
    out = dict(prereg="s148 docstring (s148b declared post-hoc, no new measurement)",
               n=len(rows), audited_census=dict(census), exceedances_by_class=dict(over),
               n_strict_over=sum(over.values()),
               tf32_rows=n_tf, tf32_over=tf_over,
               tf32_over_fraction=(tf_over / n_tf) if n_tf else None,
               class_rule_accuracy=(agree / len(rows)) if rows else None,
               s141_completed_census={"TF32_TENSOROP": 112, "FP32_SIMT": 16, "OTHER": 36,
                                      "NO_COMPUTE": 15, "FP64": 11, "CUTLASS": 1},
               s141_quoted={"tf32_rows": 112, "over": 81, "within": 31, "accuracy": 158 / 191},
               non_tf32_exceeders=[r["task"] for r in rows
                                   if r["strict"] and r["audited"] != "TF32_TENSOROP"],
               fp64_rows_after_audit=[r["task"] for r in rows if r["audited"] == "FP64"])
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out, indent=1)[:3000])


if __name__ == "__main__":
    main()
