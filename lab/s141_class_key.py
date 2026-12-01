#!/usr/bin/env python
"""S141 class key audit, leg A — does the profiler class identify the realization, and does the
realization determine the gate verdict? CPU only, from committed artifacts.

PREREG, frozen here BEFORE computation (P1/P3/P5):
Population: the 191 reference cards (results/s135_reference_cards_v2.jsonl), each carrying
reference.label_B (profiler top-1 dominance class, basis=profiler_top1_dominance), reference.measured_engine
(restricted-profile class, 13 rows from s114), deviation at gate_1e-4 / gate_1e-2, and type_b bit identity.

Fixed definitions:
- CLASS FIELD: label_B where non-null; "OTHER" = top-1 kernel is a helper (layout/pointwise/batch-norm), so the
  compute engine is not identified by dominance.
- RESTRICTED CLASS: the compute kernel found after excluding layout and pointwise families (s114 extractor),
  i.e. the engine-restricted measurement.
- VERDICT: rho_ew(B) > 1 at gate_1e-4 (reference's own deviation exceeds the benchmark's strict gate).
- WITHIN-BUDGET TF32: a card whose label_B is TF32_TENSOROP and whose B rho at 1e-4 is <= 1 with frac 0.0.
- HIDDEN ENGINE: a card whose label_B is OTHER but whose restricted class is a compute class with share >= 1%.

Frozen tests:
T1 dominance-vs-restricted agreement on the 13 s114 rows (declared selection bias: s114 targeted rows whose
   whole-model top-1 was blind, so this is not a representative sample).
T2 class->verdict: within the TF32_TENSOROP class, the exceedance fraction at 1e-4. Frozen kill for the claim
   "the realization determines the verdict": if that fraction is < 0.90, the realization is a necessary but not
   sufficient coordinate and magnitude stays a per-shape measurement. (This is the claim s137/s139 invite; the
   cards test it on 105 rows instead of 12.)
T3 within-budget TF32 census: the 29 predicted cards (label TF32, rho <= 1, frac 0.0), by op class and rho, to
   show whether the counterexamples are small-K gemm shapes rather than mislabels.
T4 coverage: the number of cards that receive a compute class from dominance (132) versus from dominance plus
   restricted profiling (191 if leg B succeeds), and the OTHER share (59/191 = 30.9%).

Frozen branch (evaluated after leg B):
- REALIZATION_NOT_VERDICT if T2 fraction < 0.90: the class key is a realization key, not a verdict key; the
  certificate keeps per-task measured magnitude.
- CLASS_KEY_BLIND if the hidden-engine rate on the leg-B rows (restricted class compute with share >= 1%)
  exceeds 50%: dominance labels cannot stand in for the class and the class must be measured per row.
- Otherwise CLASS_KEY_USABLE_PARTIAL.
Outputs: results/s141_class_key.json (leg A), results/s141_blind_rows.json (leg-B row list).
"""
import json
import os
import gzip
import collections

def _kb_open(path):
    for cand in (path, path + ".gz"):
        if os.path.exists(cand):
            return gzip.open(cand, "rt") if cand.endswith(".gz") else open(cand)
    raise FileNotFoundError(path)


HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
if not os.path.isdir(RES):
    RES = os.path.join(os.path.dirname(HERE), "results")

CARDS = os.path.join(RES, "s135_reference_cards_v2.jsonl")
GUARD = os.path.join(RES, "s140_guard_band.json")

cards = []
for line in _kb_open(CARDS):
    c = json.loads(line)
    r = c.get("reference") or {}
    g = (c.get("deviation") or {}).get("gate_1e-4") or {}
    B = g.get("B") or {}
    t = c.get("task") or {}
    cards.append(dict(
        task="L%d/%s" % (t.get("level"), t.get("problem_id")),
        op_class=c.get("op_class"),
        label=(r.get("label_B") or "NULL"),
        top1=(r.get("top1_B") or ""),
        measured=(r.get("measured_engine") or None),
        rho_b=B.get("rho_ew"), frac_b=B.get("frac"),
        bitid=(c.get("type_b") or {}).get("a_b_bit_identical"),
    ))

label_counts = collections.Counter(c["label"] for c in cards)
measured_n = sum(1 for c in cards if c["measured"])
rho_null = sum(1 for c in cards if c["rho_b"] is None)

# T1: dominance vs restricted on the 13 s114 rows
t1_rows = [c for c in cards if c["measured"]]
t1 = []
for c in t1_rows:
    m = c["measured"]
    t1.append(dict(task=c["task"], dominance=c["label"], restricted=m.get("class"),
                   share=m.get("share"), rho_b=c["rho_b"]))
t1_agree = sum(1 for r in t1 if r["dominance"] == r["restricted"])
t1_hidden = sum(1 for r in t1 if r["dominance"] == "OTHER" and r["restricted"] not in (None, "OTHER", "NO_COMPUTE")
                and (r["share"] or 0) >= 0.01)

# T2: class -> verdict within TF32_TENSOROP
tf32 = [c for c in cards if c["label"] == "TF32_TENSOROP" and c["rho_b"] is not None]
tf32_over = [c for c in tf32 if c["rho_b"] > 1.0]
tf32_within = [c for c in tf32 if not (c["rho_b"] > 1.0)]
t2_frac = len(tf32_over) / len(tf32) if tf32 else None
# OTHER class with a measured rho
oth = [c for c in cards if c["label"] == "OTHER" and c["rho_b"] is not None]
oth_over = [c for c in oth if c["rho_b"] > 1.0]
# overall class-alone rule accuracy vs base rate
n_meas = sum(1 for c in cards if c["rho_b"] is not None)
over_all = sum(1 for c in cards if c["rho_b"] is not None and c["rho_b"] > 1.0)
rule_hits = sum(1 for c in cards if c["rho_b"] is not None
                and ((c["label"] == "TF32_TENSOROP") == (c["rho_b"] > 1.0)))
base_rate_rule = max(over_all, n_meas - over_all) / n_meas if n_meas else None

# T3: within-budget TF32 census
t3 = collections.Counter(c["op_class"] for c in tf32_within)
t3_rows = sorted((dict(task=c["task"], op=c["op_class"], rho=c["rho_b"], frac=c["frac_b"], top1=c["top1"][:70])
                  for c in tf32_within), key=lambda r: -(r["rho"] or 0))

# T4 coverage + guard-band join
guard = json.load(_kb_open(GUARD))
gstat = collections.Counter()
for r in guard["rows"]:
    g = r["gates"]["gate_1e-4"]
    lab = next((c["label"] for c in cards if c["task"] == r["task"]), "NULL")
    if g.get("undecidable"): st = "undecidable"
    elif g.get("realization_split"): st = "split"
    elif g.get("decided"): st = "decided"
    else: st = "other"
    gstat[(st, lab)] += 1
split_tf32 = sum(1 for r in guard["rows"] if r["gates"]["gate_1e-4"].get("realization_split")
                 and next((c["label"] for c in cards if c["task"] == r["task"]), None) == "TF32_TENSOROP")

# leg B: OTHER rows without a measured engine
blind = [dict(level=int(c["task"].split("/")[0][1:]), problem_id=int(c["task"].split("/")[1]),
              task=c["task"], op_class=c["op_class"], label=c["label"])
         for c in cards if c["label"] == "OTHER" and not c["measured"]]

branch_a = "REALIZATION_NOT_VERDICT" if (t2_frac is not None and t2_frac < 0.90) else "REALIZATION_DETERMINES_VERDICT"
out = dict(
    date="2026-11-30",
    source="results/s135_reference_cards_v2.jsonl + results/s140_guard_band.json",
    n_cards=len(cards),
    label_counts=dict(label_counts),
    measured_engine_rows=measured_n,
    rho_null_rows=rho_null,
    t1=dict(n=len(t1), agree=t1_agree, hidden_engine=t1_hidden, rows=t1,
            note="biased sample: s114 targeted dominance-blind rows"),
    t2=dict(n_tf32=len(tf32), n_over=len(tf32_over), frac_over=t2_frac,
            n_other_measured=len(oth), n_other_over=len(oth_over),
            class_rule_accuracy=rule_hits / n_meas if n_meas else None,
            base_rate_rule=base_rate_rule, n_measured=n_meas, n_over_all=over_all,
            kill_fraction=0.90, fired=(t2_frac is not None and t2_frac < 0.90)),
    t3=dict(n=len(tf32_within), by_op=dict(t3), rows=t3_rows),
    t4=dict(coverage_dominance=len(cards) - label_counts.get("OTHER", 0) - label_counts.get("NULL", 0),
            coverage_total=len(cards), other_share=label_counts.get("OTHER", 0) / len(cards),
            guard_status_by_label={"%s|%s" % k: v for k, v in sorted(gstat.items(), key=lambda x: str(x[0]))},
            split_tf32=split_tf32),
    leg_b_rows=len(blind),
    branch_leg_a=branch_a,
)
json.dump(out, open(os.path.join(RES, "s141_class_key.json"), "w"), indent=1)
json.dump(blind, open(os.path.join(RES, "s141_blind_rows.json"), "w"), indent=1)
print(json.dumps({k: out[k] for k in ("n_cards", "label_counts", "measured_engine_rows", "rho_null_rows",
                                     "branch_leg_a", "leg_b_rows")}, indent=1))
print("T1 agree %d/%d hidden %d" % (t1_agree, len(t1), t1_hidden))
print("T2 tf32 over %d/%d = %.4f  class-rule acc %.4f base %.4f  other over %d/%d"
      % (len(tf32_over), len(tf32), t2_frac or 0, out["t2"]["class_rule_accuracy"] or 0,
         base_rate_rule or 0, len(oth_over), len(oth)))
print("T3 within-budget tf32", len(tf32_within), dict(t3))
print("T4 other_share %.4f split_tf32 %d" % (out["t4"]["other_share"], split_tf32))
