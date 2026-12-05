#!/usr/bin/env python3
"""s151 — refereeability predicate: per-task (gate, procedure, engine class, rho, frac, class)
plus an action instruction. CPU only, from committed cards.

PREREG (frozen before the run; this docstring is the prereg):

Inputs (committed, no new measurement):
  results/s135_reference_cards_v2.jsonl  (191 cards; per-card declared_procedure_block A/B
      rho_1e-4, frac_1e-4, rho_1e-2, frac_1e-2, measured flags, bit_identical_A_B,
      procedure_effect; reference.label_B + top1_B; task identity; op_class)
  results/s148b_audited_census.json      (type-audited engine census, for cross-check only)

Populations:
  P_dual  = cards with A.measured and B.measured (expected 85)
  P_all   = all 191 cards
  Gate: 1e-4 = shipped fp32 gate at rev 423217d (eval.py:83-95); 1e-2 = reduced-precision gate.
  Exceedance: rho_1e-4 > 1 (anchor-normalised diagnostic; the benchmark's own allclose is
  candidate-scaled and the two predicates agreed on 2,016/2,016 cells, s63).

Classes (decision classes, mutually exclusive, assigned on P_dual at the 1e-4 gate):
  C1 REF_JUDGEABLE_SHIPPED : neither procedure exceeds. Instruction: judge the candidate
      against the shipped reference. (POST-HOC CLARIFICATION, declared: the frozen prereg's
      rationale read "the reference is inside the budget under both procedures, so the verdict
      is not reference-conditional at this gate". That implication is FALSE in general and was
      withdrawn after the round-25 review: reference accuracy is a reference-side diagnostic and
      does not certify candidate agreement — see the counterexample and the candidate-margin
      measurement in lab/s155_c1_candidate_margin.py / results/s155_summary.json. The class
      definition above is unchanged; only the rationale and the instruction text are.)
  C2 UNDECLARED_FLAG       : producer procedure (B) exceeds, environment default (A) does
      not. Instruction: judge against an accuracy anchor, because the exceedance exists
      only under a flag the harness never declares.
  C3 REF_OUT_OF_BUDGET     : both procedures exceed. Instruction: judge against an accuracy
      anchor, because the shipped reference is out of budget regardless of the flag.
  C4 DEFAULT_ONLY          : A exceeds, B does not. Declared as an expected-empty class
      (the producer procedure adds TF32 permission, it does not remove it).
  C5 UNMEASURED_A          : no A measurement (106 cards). Instruction: judge against the
      anchor and mark the class provisional; the class cannot be assigned.

MECHANISM TEST (predeclared, with the falsifier written here before the run):
  The account behind C3 is that conv/conv_transpose exceed under both procedures because
  the only flag that differs between A and B (matmul tf32) is inert on the cuDNN conv path,
  so both procedures land in ONE effective realization; the deviation is then
  reference-induced and cannot be removed by setting a flag.
  Statistic: among C3 rows whose op_class is conv or conv_transpose, the fraction with
  bit_identical_A_B == True AND procedure_effect == 'inert'.
  FALSIFIER: if more than 1/5 (20%) of those conv rows are NOT flag-inert, the single-
  realization account is incomplete and the split ships as a measured observation with the
  mechanism left open. It must NOT be forced.
  Secondary (descriptive, no kill): distribution of reference.label_B inside C3, and
  whether any C3 conv row carries a non-TF32 engine label (a TF32-tensorop conv row is the
  expected carrier, so the falsifier is the flag-inertness, not the label).

PREDECLARED COUNTS (from the committed cards, computed before the run by hand on the
class tally already in the diary): P_dual 85 -> C1 31, C2 27 (all gemm), C3 27 (conv/
conv_transpose), C4 0, C5 106. If the run disagrees with these, the disagreement is
reported as a defect, not silently repaired.

LIMITS (fixed, to ship with the predicate):
  L1 106 of 191 cards have no procedure-A measurement; their class is provisional.
  L2 the chunked fp64 anchor is an approximation (self-check rel 0.0 where recorded, but a
     whole-model fallback exists and is declared per card).
  L3 scope is sm_120, repo rev 423217d, one draw per task for the card population.
  L4 the 26 C3 conv/conv_transpose rows rest on one effective realization (the 27th C3 row is
     gemm, L2/14, and is out of budget for a reason other than the flag); the class is not a claim
     that no flag exists that moves conv (s139 shows cudnn.allow_tf32 does move it).
  L5 'unrefereeable' here means the shipped reference is out of the benchmark's own budget;
     the anchor remedy is the instruction, not a claim that no correct verdict exists.

Outputs: results/s151_predicate.json (predicate table + class counts + mechanism test),
         results/s151_instruction_column.csv (one row per task: class + instruction).
"""
import json, csv, os, collections, gzip

HERE = os.path.dirname(os.path.abspath(__file__))


def _kb_res_dir(here):
    """Frozen packaging convention: lab/results in the repo, ../results beside kernels/ in the package."""
    for cand in (os.path.join(here, "results"), os.path.join(os.path.dirname(here), "results")):
        if os.path.isdir(cand):
            return cand
    return os.path.join(here, "results")


def _kb_open(path):
    """Open a plain or gzipped artifact; row-streams may ship gzipped in the package."""
    if os.path.exists(path):
        return open(path)
    if os.path.exists(path + ".gz"):
        return gzip.open(path + ".gz", "rt")
    raise FileNotFoundError(path)


RES = _kb_res_dir(HERE)
CARDS = os.path.join(RES, "s135_reference_cards_v2.jsonl")
OUT = os.path.join(RES, "s151_predicate.json")
OUT_CSV = os.path.join(RES, "s151_instruction_column.csv")

GATE = "1e-4"
PRED = {"C1": 31, "C2": 27, "C3": 27, "C4": 0, "C5": 106, "P_dual": 85}


def load_cards():
    rows = []
    with _kb_open(CARDS) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def classify(card):
    dp = card.get("declared_procedure_block") or {}
    A = dp.get("A") or {}
    B = dp.get("B") or {}
    am, bm = bool(A.get("measured")), bool(B.get("measured"))
    ra, rb = A.get("rho_1e-4"), B.get("rho_1e-4")
    if not am:
        return "C5"
    ea = ra is not None and ra > 1.0
    eb = bm and rb is not None and rb > 1.0
    if ea and eb:
        return "C3"
    if eb and not ea:
        return "C2"
    if ea and not eb:
        return "C4"
    return "C1"


INSTR = {
    "C1": "judge against the shipped reference (reference inside budget under both procedures)",
    "C2": "judge against an accuracy anchor: exceedance exists only under an undeclared flag",
    "C3": "judge against an accuracy anchor: shipped reference is out of budget under both procedures",
    "C4": "judge against the shipped reference and flag the default-only class (expected empty)",
    "C5": "judge against an accuracy anchor; class provisional (no procedure-A measurement)",
}


def main():
    cards = load_cards()
    rows_out = []
    counts = collections.Counter()
    c3_conv = []
    for c in cards:
        cls = classify(c)
        counts[cls] += 1
        dp = c.get("declared_procedure_block") or {}
        A = dp.get("A") or {}
        B = dp.get("B") or {}
        ref = c.get("reference") or {}
        row = {
            "task": c.get("task"),
            "op_class": c.get("op_class"),
            "gate": GATE,
            "class": cls,
            "instruction": INSTR[cls],
            "procedure_A": {"measured": bool(A.get("measured")), "rho_1e-4": A.get("rho_1e-4"),
                            "frac_1e-4": A.get("frac_1e-4"), "rho_1e-2": A.get("rho_1e-2")},
            "procedure_B": {"measured": bool(B.get("measured")), "rho_1e-4": B.get("rho_1e-4"),
                            "frac_1e-4": B.get("frac_1e-4"), "rho_1e-2": B.get("rho_1e-2")},
            "bit_identical_A_B": dp.get("bit_identical_A_B"),
            "procedure_effect": dp.get("procedure_effect"),
            "engine_label_B": ref.get("label_B"),
            "engine_top1_B": ref.get("top1_B"),
            "declaration_status": ((c.get("declaration") or {}).get("shipped_procedure") or {}).get("status"),
        }
        rows_out.append(row)
        if cls == "C3" and row["op_class"] in ("conv", "conv_transpose"):
            c3_conv.append(row)

    dual = sum(1 for r in rows_out if r["class"] in ("C1", "C2", "C3", "C4"))
    # mechanism test
    inert = [r for r in c3_conv if r["bit_identical_A_B"] is True and r["procedure_effect"] == "inert"]
    frac_inert = (len(inert) / len(c3_conv)) if c3_conv else None
    non_inert = [r for r in c3_conv if not (r["bit_identical_A_B"] is True and r["procedure_effect"] == "inert")]
    mech = {
        "population": len(c3_conv),
        "flag_inert": len(inert),
        "frac_flag_inert": frac_inert,
        "bar": 0.8,
        "non_inert_rows": [{"task": r["task"], "op_class": r["op_class"],
                            "procedure_effect": r["procedure_effect"],
                            "bit_identical_A_B": r["bit_identical_A_B"]} for r in non_inert],
        "engine_labels_in_C3_conv": dict(collections.Counter(r["engine_label_B"] for r in c3_conv)),
        "verdict": None,
    }
    if frac_inert is not None:
        mech["verdict"] = ("MECHANISM_SUPPORTED" if frac_inert >= 0.8 else
                           "MECHANISM_INCOMPLETE_SHIP_AS_OBSERVATION")
    else:
        mech["verdict"] = "MECHANISM_UNTESTABLE"

    # descriptive: engine label distribution per class on P_dual
    label_by_class = {k: dict(collections.Counter(r["engine_label_B"] for r in rows_out if r["class"] == k))
                      for k in ("C1", "C2", "C3", "C4")}
    op_by_class = {k: dict(collections.Counter(r["op_class"] for r in rows_out if r["class"] == k))
                   for k in ("C1", "C2", "C3", "C4", "C5")}

    # class-alone accuracy: does the engine label predict "exceeds at 1e-4 under B"?
    # restricted to P_dual where the outcome is known.
    dual_rows = [r for r in rows_out if r["class"] in ("C1", "C2", "C3", "C4")]
    tf32 = [r for r in dual_rows if r["engine_label_B"] == "TF32_TENSOROP"]
    tf32_exceed = [r for r in tf32 if (r["procedure_B"]["rho_1e-4"] or 0) > 1.0]
    nontf32 = [r for r in dual_rows if r["engine_label_B"] != "TF32_TENSOROP"]
    nontf32_exceed = [r for r in nontf32 if (r["procedure_B"]["rho_1e-4"] or 0) > 1.0]
    class_alone = {
        "n_dual": len(dual_rows),
        "tf32_n": len(tf32), "tf32_exceed": len(tf32_exceed),
        "nontf32_n": len(nontf32), "nontf32_exceed": len(nontf32_exceed),
        "rule_predict_all_tf32_exceed": (len(tf32_exceed) + (len(nontf32) - len(nontf32_exceed))) / len(dual_rows),
        "note": "class-alone accuracy is descriptive; s148 audited census gives 0.8168 on the 200-label population",
    }

    # declared-count check
    got = {"C1": counts["C1"], "C2": counts["C2"], "C3": counts["C3"], "C4": counts["C4"],
           "C5": counts["C5"], "P_dual": dual}
    drift = {k: {"prereg": PRED[k], "measured": got[k]} for k in PRED if PRED[k] != got[k]}

    summary = {
        "script": "lab/s151_refereeability_predicate.py",
        "prereg": "docstring, frozen before run",
        "inputs": ["results/s135_reference_cards_v2.jsonl"],
        "gate": GATE,
        "n_cards": len(cards),
        "class_counts": dict(counts),
        "P_dual": dual,
        "prereg_counts": PRED,
        "prereg_drift": drift,
        "mechanism_test": mech,
        "engine_label_by_class": label_by_class,
        "op_class_by_class": op_by_class,
        "class_alone": class_alone,
        "limits": [
            "L1 106/191 cards have no procedure-A measurement; class provisional",
            "L2 chunked fp64 anchor is an approximation; whole-model fallback declared per card",
            "L3 sm_120, rev 423217d, one draw per task for the card population",
            "L4 the 26 C3 conv/conv_transpose rows rest on one effective realization (the 27th C3 row is "
            "gemm, L2/14, out of budget for a reason other than the flag); cudnn.allow_tf32 does move conv (s139)",
            "L5 'unrefereeable' = the shipped reference is out of the benchmark's own budget; the anchor remedy is the instruction",
        ],
    }
    with open(OUT, "w") as f:
        json.dump({"summary": summary, "rows": rows_out}, f, indent=1)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["level", "problem_id", "op_class", "class", "instruction", "rho_A_1e-4",
                    "rho_B_1e-4", "frac_A_1e-4", "frac_B_1e-4", "engine_label_B", "bit_identical_A_B"])
        for r in rows_out:
            t = r["task"] or {}
            w.writerow([t.get("level"), t.get("problem_id"), r["op_class"], r["class"],
                        r["instruction"], r["procedure_A"]["rho_1e-4"], r["procedure_B"]["rho_1e-4"],
                        r["procedure_A"]["frac_1e-4"], r["procedure_B"]["frac_1e-4"],
                        r["engine_label_B"], r["bit_identical_A_B"]])
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
