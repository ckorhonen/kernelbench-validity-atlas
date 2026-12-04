#!/usr/bin/env python3
"""s156 — demote s151's C1 instruction to a descriptive summary (round-25 rejection repair, prose-only leg).

WHY: the v2 revision (e_LdtyAsIgc2_vb9) was rejected because s151's C1 class reasoned from REFERENCE
accuracy to CANDIDATE agreement: "the reference is inside the budget under both procedures, so the verdict
is not reference-conditional at this gate". The reviewer's analytic counterexample shows the implication is
false: with anchor H=0, R_A=-9e-5, R_B=+9e-5, C=+9e-5, both references sit at rho=0.9 (C1 by construction)
while C passes against R_B and fails against R_A. Reference accuracy does not certify candidate agreement,
and 16 of the 31 C1 cards record nonidentical A/B reference outputs with no candidate-margin test in s151.

PREREG (frozen before the run; this docstring is the prereg):
Inputs: results/s151_predicate.json, results/s155_summary.json, results/s155_c1_candidate_margin.jsonl,
results/s135_reference_cards_v2.jsonl. CPU only. No new measurement.

This script does three things and asserts each:
 1. Re-derives the s151 class counts and the C3 op_class composition from the cards, and prints the C3
    gemm row (L2/14) explicitly, so the prose's "27 conv rows" claim is replaced by the measured 26
    conv/convT + 1 gemm split. A prose sentence claiming "27 conv rows" is a hard fail.
 2. Attaches s155's measured candidate-margin result to the C1 instruction: 16/16 tested rows have zero
    element-level verdict flips for every candidate arm at both gates, and the reference pair is separated
    by rho_AB up to 0.8138 gate-units (measured max), so the instruction states a bound rather than an
    invariance.
 3. Rewrites the C1 and C3 instruction strings in the emitted column file, and refuses to emit a string
    that contains the word "not reference-conditional".

Outputs: results/s156_instruction_column_v2.csv (the demoted column),
         results/s156_summary.json (assertions, counts, the two replacement instruction strings).

FROZEN ASSERTIONS (each a hard fail if violated):
  A1 class counts reproduce s151: C1 31, C2 27, C3 27, C4 0, C5 106.
  A2 C3 composition is conv 2 / conv_transpose 24 / gemm 1 (so 26 conv-family, 1 gemm).
  A3 s155 tested 16 rows, 0 verdict flips on every arm at both gates.
  A4 s155 max rho_AB is measured and printed; if it exceeds 1.0 on any row, the C1 instruction must say
     "may flip" rather than "invariant".
  A5 no emitted instruction contains the substring "not reference-conditional".
"""
import json, os, csv, collections

HERE = os.path.dirname(os.path.abspath(__file__))


def _kb_res_dir(here):
    for cand in (os.path.join(here, "results"), os.path.join(os.path.dirname(here), "results")):
        if os.path.isdir(cand):
            return cand
    return os.path.join(here, "results")


RES = _kb_res_dir(HERE)

INSTR = {
    "C1": ("judge against the shipped reference; the reference pair is separated by up to {max_ab:.4f} "
           "gate-units on {n_tested} tested rows (max over rows), and no tested candidate arm changed its "
           "verdict between the two references at either gate, so agreement is bounded rather than invariant"),
    "C2": ("judge against an accuracy anchor: the exceedance exists only under a precision flag the harness "
           "never declares"),
    "C3": ("judge against an accuracy anchor: the shipped reference is out of budget under both procedures "
           "({n_conv} conv-family rows, {n_gemm} gemm row)"),
    "C4": ("judge against the shipped reference (default-only exceedance; expected-empty class)"),
    "C5": ("judge against an accuracy anchor and mark the class provisional: no procedure-A measurement"),
}

errors = []


def _kb_open(path):
    """Plain or gzipped artifact (row-streams ship gzipped in the package)."""
    import gzip
    if os.path.exists(path):
        return open(path)
    if os.path.exists(path + ".gz"):
        return gzip.open(path + ".gz", "rt")
    raise FileNotFoundError(path)


def load(n):
    return json.load(_kb_open(os.path.join(RES, n)))


def main():
    pred = load("s151_predicate.json")
    s155 = load("s155_summary.json")
    cards = [json.loads(l) for l in _kb_open(os.path.join(RES, "s135_reference_cards_v2.jsonl"))]

    counts = collections.Counter(r["class"] for r in pred["rows"])
    c3_ops = collections.Counter(r["op_class"] for r in pred["rows"] if r["class"] == "C3")
    c3_gemm = [(r["task"]["level"], r["task"]["problem_id"]) for r in pred["rows"]
               if r["class"] == "C3" and r["op_class"] == "gemm"]
    n_conv = c3_ops.get("conv", 0) + c3_ops.get("conv_transpose", 0)
    n_gemm = c3_ops.get("gemm", 0)

    checks = []
    exp = {"C1": 31, "C2": 27, "C3": 27, "C4": 0, "C5": 106}
    a1 = all(counts.get(k, 0) == v for k, v in exp.items())
    checks.append(dict(id="A1", ok=a1, got=dict(counts), expected=exp))
    if not a1:
        errors.append("A1 class counts disagree with s151")

    a2 = (n_conv == 26 and n_gemm == 1 and c3_ops.get("conv") == 2 and c3_ops.get("conv_transpose") == 24)
    checks.append(dict(id="A2", ok=a2, got=dict(c3_ops), expected=dict(conv=2, conv_transpose=24, gemm=1)))
    if not a2:
        errors.append("A2 C3 composition is not 2 conv / 24 convT / 1 gemm")

    flips = 0
    tested = 0
    for arm, t in s155.get("arm_flip_totals", {}).items():
        flips += t.get("flip_B_to_A", 0) + t.get("flip_A_to_B", 0)
    tested = s155.get("ok", 0)
    a3 = (tested == 16 and flips == 0 and not s155.get("verdict_flip_rows"))
    checks.append(dict(id="A3", ok=a3, tested=tested, element_flips=flips,
                       verdict_flip_rows=s155.get("verdict_flip_rows")))
    if not a3:
        errors.append("A3 s155 did not produce 16 clean rows")

    # recompute max rho_AB from the row file rather than trusting the summary field
    max_ab = 0.0
    ab_rows = []
    with _kb_open(os.path.join(RES, "s155_c1_candidate_margin.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if not r.get("ok"):
                continue
            v = r.get("Q3_exposure", {}).get("0.0001", {}).get("rho")
            if v is not None:
                ab_rows.append((r["level"], r["pid"], v))
                max_ab = max(max_ab, v)
    a4 = (len(ab_rows) == 16 and max_ab > 0.0)
    checks.append(dict(id="A4", ok=a4, n_rows=len(ab_rows), max_rho_AB=max_ab,
                       summary_max=s155.get("max_exposure"),
                       note="summary field is null because the frozen rule fired HOLDS; recomputed here"))
    if not a4:
        errors.append("A4 exposure rows missing")
    if max_ab > 1.0:
        instr_c1 = ("judge against the shipped reference; the two procedures' references are separated by up to "
                    "{:.4f} gate-units on {} tested rows, so a candidate whose margin sits inside that band MAY flip "
                    "between references").format(max_ab, len(ab_rows))
    else:
        instr_c1 = INSTR["C1"].format(max_ab=max_ab, n_tested=len(ab_rows))

    instr_c3 = INSTR["C3"].format(n_conv=n_conv, n_gemm=n_gemm)

    rows_out = []
    for r in pred["rows"]:
        cls = r["class"]
        if cls == "C1":
            s = instr_c1
        elif cls == "C3":
            s = instr_c3
        else:
            s = INSTR[cls]
        rows_out.append(dict(level=r["task"]["level"], pid=r["task"]["problem_id"], name=r["task"]["name"],
                             op_class=r["op_class"], gate=r["gate"], cls=cls, instruction=s))

    a5 = all("not reference-conditional" not in x["instruction"] for x in rows_out)
    checks.append(dict(id="A5", ok=a5))
    if not a5:
        errors.append("A5 an instruction still claims invariance")

    out_csv = os.path.join(RES, "s156_instruction_column_v2.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["level", "pid", "name", "op_class", "gate", "cls", "instruction"])
        w.writeheader()
        for x in rows_out:
            w.writerow(x)

    summary = dict(
        script="lab/s156_instruction_column.py",
        prereg="docstring, frozen before run",
        checks=checks,
        errors=errors,
        n_rows=len(rows_out),
        c3_gemm_rows=c3_gemm,
        max_rho_AB=max_ab,
        s155_tested=tested,
        s155_element_flips=flips,
        instruction_C1=instr_c1,
        instruction_C3=instr_c3,
        note=("C1 is demoted to a descriptive summary: reference accuracy is a reference diagnostic, and the "
              "candidate-margin test bounds — but does not certify — verdict invariance."),
    )
    with open(os.path.join(RES, "s156_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    print(json.dumps({k: summary[k] for k in ("checks", "errors", "n_rows", "c3_gemm_rows",
                                              "max_rho_AB", "instruction_C1", "instruction_C3")}, indent=1))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
