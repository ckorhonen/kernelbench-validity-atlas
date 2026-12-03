#!/usr/bin/env python
"""S141 analysis — recomputation of every quoted number for the class-key audit from the committed artifacts
(leg A: results/s141_class_key.json; leg B: results/s141_blind_profile.jsonl + summary; control: results/s141b_k1.json).
CPU only. Conventions frozen here BEFORE this run (P3): every figure below is recomputed from rows, not copied.

Frozen recomputations:
- label census, measured-engine coverage, OTHER share.
- T1 dominance-vs-restricted agreement and hidden-engine count on the 13 s114 rows.
- T2 TF32-class exceedance fraction at 1e-4 and the class-alone rule accuracy vs the base-rate rule.
- T3 within-budget TF32 census by op class.
- Leg B: hidden-engine rate on the 46 completed rows under the leg-B frozen definition (compute class not in
  {OTHER, NO_COMPUTE} with share >= 1%), plus the declared residual class: rows whose reference rho at 1e-4
  exceeds 1 while their completed class is not TF32_TENSOROP (a class blind spot the frozen definition does not
  count, reported so it is not hidden).
- Control: s141b branch must be K1_CONTROL_OK for the leg-B class claims to be instrument-verified.
- Branches: REALIZATION_NOT_VERDICT (T2 < 0.90) and HIDDEN_ENGINE_RARE (leg-B hidden rate <= 0.50) are the
  expected outcomes; the analysis fails loudly if the frozen branches disagree with the recomputation.
"""
import collections
import gzip
import json
import os

def _kb_open(path):
    for cand in (path, path + ".gz"):
        if os.path.exists(cand):
            return gzip.open(cand, "rt") if cand.endswith(".gz") else open(cand)
    raise FileNotFoundError(path)


HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
if not os.path.isdir(RES):
    RES = os.path.join(os.path.dirname(HERE), "results")

leg_a = json.load(_kb_open(os.path.join(RES, "s141_class_key.json")))
cards = {}
for line in _kb_open(os.path.join(RES, "s135_reference_cards_v2.jsonl")):
    c = json.loads(line)
    t = c.get("task") or {}
    cards["L%d/%s" % (t.get("level"), t.get("problem_id"))] = c
leg_b = [json.loads(l) for l in _kb_open(os.path.join(RES, "s141_blind_profile.jsonl"))]
ctrl = json.load(_kb_open(os.path.join(RES, "s141b_k1.json")))

# recompute label census from cards
labels = collections.Counter()
rho = {}
for tid, c in cards.items():
    r = c.get("reference") or {}
    labels[r.get("label_B") or "NULL"] += 1
    g = (c.get("deviation") or {}).get("gate_1e-4") or {}
    rho[tid] = ((g.get("B") or {}).get("rho_ew"), (g.get("B") or {}).get("frac"))
measured = sum(1 for c in cards.values() if (c.get("reference") or {}).get("measured_engine"))

# T1 from the card records
t1_rows = [(tid, (c.get("reference") or {}).get("measured_engine"))
           for tid, c in cards.items() if (c.get("reference") or {}).get("measured_engine")]
t1_agree = sum(1 for tid, m in t1_rows if (cards[tid].get("reference") or {}).get("label_B") == m.get("class"))
t1_hidden = sum(1 for tid, m in t1_rows
                if (cards[tid].get("reference") or {}).get("label_B") == "OTHER"
                and m.get("class") not in (None, "OTHER", "NO_COMPUTE") and (m.get("share") or 0) >= 0.01)

# T2
tf32 = [t for t, c in cards.items() if (c.get("reference") or {}).get("label_B") == "TF32_TENSOROP" and rho[t][0] is not None]
tf32_over = [t for t in tf32 if rho[t][0] > 1.0]
t2 = len(tf32_over) / len(tf32) if tf32 else None
n_meas = sum(1 for t in rho if rho[t][0] is not None)
n_over = sum(1 for t in rho if rho[t][0] is not None and rho[t][0] > 1.0)
hits = sum(1 for t in rho if rho[t][0] is not None
           and (((cards[t].get("reference") or {}).get("label_B") == "TF32_TENSOROP") == (rho[t][0] > 1.0)))
base = max(n_over, n_meas - n_over) / n_meas

# T3
within = [t for t in tf32 if not rho[t][0] > 1.0]
t3 = collections.Counter((cards[t].get("op_class")) for t in within)

# leg B
b_hidden = [r for r in leg_b if r.get("status") == "ok"
            and r.get("compute_class") not in (None, "OTHER", "NO_COMPUTE") and (r.get("compute_share") or 0) >= 0.01]
b_ok = [r for r in leg_b if r.get("status") == "ok"]
b_rate = len(b_hidden) / len(b_ok) if b_ok else None
# declared residual: rho>1 but class not TF32
residual = []
for r in b_ok:
    t = r["task"]
    rr = (r.get("strict") or {}).get("rho_ew")
    cls = r.get("compute_class")
    if rr is not None and rr > 1.0 and cls != "TF32_TENSOROP":
        residual.append(dict(task=t, op=cards[t].get("op_class"), compute_class=cls,
                             compute_name=(r.get("compute_name") or "")[:80],
                             share=r.get("compute_share"), rho=rr))
# coverage after completion: merge leg B with the 13 s114 restricted profiles (same method) for OTHER rows
coverage = len(cards)
classes_after = collections.Counter()
unmeasured_other = []
for t, c in cards.items():
    lab = (c.get("reference") or {}).get("label_B")
    if lab == "OTHER":
        m = (c.get("reference") or {}).get("measured_engine")
        if m:
            classes_after[m.get("class")] += 1
            continue
        rb = next((r for r in b_ok if r["task"] == t), None)
        if rb:
            classes_after[rb.get("compute_class")] += 1
        else:
            classes_after["UNMEASURED"] += 1
            unmeasured_other.append(t)
    else:
        classes_after[lab] += 1

branch_t2 = "REALIZATION_NOT_VERDICT" if (t2 is not None and t2 < 0.90) else "REALIZATION_DETERMINES_VERDICT"
branch_b = ("INSTRUMENT_FAILED" if ctrl.get("branch") != "K1_CONTROL_OK"
            else ("HIDDEN_ENGINE_COMMON" if (b_rate is not None and b_rate > 0.50) else "HIDDEN_ENGINE_RARE"))
out = dict(
    date="2026-11-30",
    source="s141_class_key.json + s141_blind_profile.jsonl + s141b_k1.json + s135_reference_cards_v2.jsonl",
    label_census=dict(labels),
    measured_engine_rows=measured,
    t1=dict(n=len(t1_rows), agree=t1_agree, hidden=t1_hidden),
    t2=dict(n_tf32=len(tf32), n_over=len(tf32_over), frac=t2, class_rule_accuracy=hits / n_meas,
            base_rate=base, n_measured=n_meas, n_over_all=n_over, kill_fired=bool(t2 is not None and t2 < 0.90)),
    t3=dict(n=len(within), by_op=dict(t3)),
    leg_b=dict(n_ok=len(b_ok), hidden=b_hidden, hidden_rate=b_rate, residual=residual,
               classes_after_completion=dict(classes_after)),
    control=dict(branch=ctrl.get("branch"), k1=ctrl.get("k1_all_bit_identical"), k2=ctrl.get("k2_anchor_rel")),
    coverage_total=coverage,
    branch_realization=branch_t2,
    branch_class=branch_b,
    branch_consistency=dict(leg_a_matches=leg_a["branch_leg_a"] == branch_t2,
                            leg_b_matches=leg_a["leg_b_rows"] == len(b_ok)),
)
json.dump(out, open(os.path.join(RES, "s141_analysis.json"), "w"), indent=1)
print(json.dumps({k: out[k] for k in ("label_census", "measured_engine_rows", "t1", "t2", "t3",
                                     "coverage_total", "branch_realization", "branch_class",
                                     "branch_consistency")}, indent=1))
print("leg_b", json.dumps({k: out["leg_b"][k] for k in ("n_ok", "hidden_rate", "classes_after_completion")}))
print("residual", json.dumps(out["leg_b"]["residual"], indent=1))
assert out["branch_consistency"]["leg_a_matches"], "leg A branch disagreement"
assert out["branch_consistency"]["leg_b_matches"], "leg B row count disagreement"
