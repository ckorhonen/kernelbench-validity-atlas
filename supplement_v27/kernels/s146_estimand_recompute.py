"""s146 — estimand and classification-population recomputation (round-22 review findings 1-3).

PREREG frozen before computation. CPU only, no GPU, no service touched.

The round-22 review makes three claims about the manuscript's reported numbers. This script
recomputes each from committed records and states, for every quantity, the population and the
estimand it is computed over. Nothing here is a new measurement.

FINDING 1 — admissible-set change counts exclude the baseline and compiled comparator.
  The manuscript reported 15/56 (tf32-off) and 48/56 (fp64) as "admissible-set membership change".
  Those numbers come from gate_from_pass's `admissible` field, which retains only names beginning
  with "imp_" (the hand pool). The full declared pool P is the 12 arms in gate_stability.jsonl.
  Recomputed here for each reference R in {def, ieee, 64}:
    A_R = {a in P : pass_R(a)}                      (full declared pool)
    H_R = {a in A_R : a startswith "imp_"}          (hand-only subset)
    rows with A_R != A_def   (full-pool set change)
    rows with H_R != H_def   (hand-pool set change)
    individual verdict flips (row,arm) pairs where pass differs
    rows where a baseline arm (torch, torch_cmp) flips  -- the mechanical cause if F1 is right
  Estimand note: A_R is the set of arms that PASS the reference predicate. It is not a delivery
  set: under policy F a delivery is the fastest admitted arm, under policy R it is the shipped
  restricted rule's arm. The paper's membership claim must name A_R or H_R, never both silently.

FINDING 2 — engine-class prediction mixes two label definitions.
  label_B = the original profiler-top1-dominance label in s135_reference_cards_v2.jsonl.
  completed = label_B with the 13 s114 restricted-profile labels and the 46 leg-B restricted
  labels substituted for rows labelled OTHER (s141_class_key.json t1 + s141_blind_profile.jsonl).
  For each definition: census, measured rows, over-budget rows at 1e-4 (defined as B-arm
  rho_ew > 1.0, the definition s141_analysis.py used), within-budget rows, and the class-alone
  rule's accuracy ((label==TF32_TENSOROP) == (rho>1)). Both analyses are reported explicitly.

FINDING 3 — the matmul crossing bracket and the magnitude claim.
  From a10_crossing_neighborhood.json (11 K values x 6 seeds): pass fraction per K, per-seed
  monotonicity, and the bracket cells. The artifact's own frozen verdict is quoted; this script
  checks that the manuscript's threshold-like sentence is not supported by it.

Kill / falsifier (written before the run): if any recomputed count differs from the review's
stated number, the review's arithmetic is wrong for that item and the discrepancy is reported as
MISMATCH_<item> with both values; no prose is written against a mismatched item.

Outputs: lab/results/s146_estimand_recompute.json
"""
import json, os, collections

def _kb_res_dir(here):
    for cand in (os.path.join(here, "results"), os.path.join(os.path.dirname(here), "results"),
                 os.path.join(os.path.dirname(os.path.dirname(here)), "results")):
        if os.path.isdir(cand):
            return cand
    raise SystemExit("no results dir found")

HERE = os.path.dirname(os.path.abspath(__file__))
RES = _kb_res_dir(HERE)

def _open(path):
    if path.endswith(".gz"):
        import gzip
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")

def _jsonl(name):
    for cand in (os.path.join(RES, name), os.path.join(RES, name + ".gz")):
        if os.path.exists(cand):
            return [json.loads(l) for l in _open(cand)]
    raise SystemExit("missing " + name)

def _load_json(name):
    for cand in (os.path.join(RES, name), os.path.join(RES, name + ".gz")):
        if os.path.exists(cand):
            return json.load(_open(cand))
    raise SystemExit("missing " + name)


gs = _jsonl("gate_stability.jsonl")
arms = gs[0]["arms"]
assert len(gs) == 56, len(gs)
assert len(arms) == 12, len(arms)

def pool(r, key):
    return {a for a in arms if r[key][a]}

f1 = {}
for key, label in (("pass_ieee", "tf32-off"), ("pass_64", "fp64")):
    full_rows = hand_rows = flips = base_rows = 0
    for r in gs:
        A0, A1 = pool(r, "pass_def"), pool(r, key)
        if A1 != A0:
            full_rows += 1
        h0 = {a for a in A0 if a.startswith("imp_")}
        h1 = {a for a in A1 if a.startswith("imp_")}
        if h1 != h0:
            hand_rows += 1
        flips += sum(1 for a in arms if r["pass_def"][a] != r[key][a])
        if (r["pass_def"]["torch"] != r[key]["torch"]
                or r["pass_def"]["torch_cmp"] != r[key]["torch_cmp"]):
            base_rows += 1
    f1[label] = dict(n_rows=len(gs), full_pool_set_change=full_rows,
                     hand_pool_set_change=hand_rows, verdict_flips=flips,
                     rows_with_baseline_flip=base_rows,
                     review_stated=dict(full_pool_set_change=35 if label == "tf32-off" else 52,
                                        hand_pool_set_change=15 if label == "tf32-off" else 48,
                                        verdict_flips=145 if label == "tf32-off" else 341))

cards = _jsonl("s135_reference_cards_v2.jsonl")
key = {"L%s/%s" % (c["task"]["level"], c["task"]["problem_id"]): c for c in cards}
ck = _load_json("s141_class_key.json")
restricted = {r["task"]: r["restricted"] for r in ck["t1"]["rows"]}
blind = {r["task"]: r["compute_class"] for r in _jsonl("s141_blind_profile.jsonl")}
assert len(key) == 191 and len(restricted) == 13 and len(blind) == 46

completed = {}
for k, c in key.items():
    lab = (c.get("reference") or {}).get("label_B")
    if k in restricted:
        lab = restricted[k]
    elif k in blind:
        lab = blind[k]
    completed[k] = lab

def rhoB(k):
    g = (key[k].get("deviation") or {}).get("gate_1e-4") or {}
    return (g.get("B") or {}).get("rho_ew")

def t2(defn):
    meas = [k for k in key if rhoB(k) is not None]
    over = [k for k in meas if rhoB(k) > 1.0]
    tf = [k for k in meas if defn[k] == "TF32_TENSOROP"]
    tf_over = [k for k in tf if rhoB(k) > 1.0]
    hits = sum(1 for k in meas if (defn[k] == "TF32_TENSOROP") == (rhoB(k) > 1.0))
    return dict(census=dict(collections.Counter(defn.values())), n_measured=len(meas),
                n_over_all=len(over), n_tf32_measured=len(tf), n_tf32_over=len(tf_over),
                n_tf32_within=len(tf) - len(tf_over),
                frac_tf32_over=(len(tf_over) / len(tf)) if tf else None,
                class_rule_accuracy=hits / len(meas),
                base_rate=max(len(over), len(meas) - len(over)) / len(meas),
                over_but_not_tf32=sorted(k for k in over if defn[k] != "TF32_TENSOROP"))

f2 = dict(label_B=t2({k: (c.get("reference") or {}).get("label_B") for k, c in key.items()}),
          completed=t2(completed))

cross = _load_json("a10_crossing_neighborhood.json")
f3 = dict(frozen_verdict=cross["verdict"], bracket=cross["bracket"],
          n_monotone_seeds=cross["verdict"]["P2_n_monotone_seeds"],
          pass_fraction_by_K={K: v["pass_fraction"] for K, v in cross["by_K"].items()})

# verdicts against the review's stated numbers
checks = {
    "F1_tf32off_full_pool": f1["tf32-off"]["full_pool_set_change"] == 35,
    "F1_tf32off_hand_pool": f1["tf32-off"]["hand_pool_set_change"] == 15,
    "F1_tf32off_flips": f1["tf32-off"]["verdict_flips"] == 145,
    "F1_fp64_full_pool": f1["fp64"]["full_pool_set_change"] == 52,
    "F1_fp64_hand_pool": f1["fp64"]["hand_pool_set_change"] == 48,
    "F1_fp64_flips": f1["fp64"]["verdict_flips"] == 341,
    "F2_completed_census_112": f2["completed"]["census"].get("TF32_TENSOROP") == 112,
    "F2_completed_over_81": f2["completed"]["n_tf32_over"] == 81,
    "F2_completed_within_31": f2["completed"]["n_tf32_within"] == 31,
    "F2_completed_accuracy_158": abs(f2["completed"]["class_rule_accuracy"] - 158 / 191) < 1e-12,
    "F2_labelB_over_76": f2["label_B"]["n_tf32_over"] == 76,
    "F3_bracket_4_of_6": f3["bracket"]["3608"]["pass_fraction"] == 4 / 6,
    "F3_bracket_2_of_6": f3["bracket"]["3632"]["pass_fraction"] == 2 / 6,
    "F3_zero_monotone_seeds": f3["n_monotone_seeds"] == 0,
}
failed = [k for k, v in checks.items() if not v]

out = dict(
    date="2026-12-01T16:30Z", source="gate_stability.jsonl, s135_reference_cards_v2.jsonl, "
    "s141_class_key.json, s141_blind_profile.jsonl, a10_crossing_neighborhood.json",
    prereg="docstring frozen before computation; commit precedes artifact",
    finding1=dict(pool_definition="A_R = {a in 12 declared arms : pass_R(a)}; H_R = hand-only subset",
                  **f1),
    finding2=dict(estimand="over = gate_1e-4.B.rho_ew > 1.0 (definition used by s141_analysis.py)",
                  **f2),
    finding3=f3,
    checks=checks, checks_failed=failed,
    verdict="RECOMPUTATION_REPRODUCES_REVIEW" if not failed else "MISMATCH_" + ",".join(failed),
)
with open(os.path.join(RES, "s146_estimand_recompute.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1, sort_keys=True)
print(json.dumps(dict(verdict=out["verdict"], failed=failed,
                      f1={k: {kk: vv for kk, vv in v.items() if kk != "review_stated"}
                          for k, v in f1.items()},
                      f2={k: {kk: vv for kk, vv in v.items() if kk != "over_but_not_tf32"}
                          for k, v in f2.items()}), indent=1))
