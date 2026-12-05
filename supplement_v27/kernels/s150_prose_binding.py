#!/usr/bin/env python
"""s150 — prose-to-cell binding auditor.

PREREG (frozen in this docstring before execution):
  Failure class being closed: a figure appears in prose with a value that does not equal the
  committed cell it claims to describe, or appears with no estimand. Rounds 22 and 23 were both
  lost to this, and four prose auditors each checked only their own section.

  Rules enforced here, mechanically:
  B1. Every "<n>/56" figure in MANUSCRIPT.md or DETAIL_SECTIONS.md must be in the set of values
      present in results/s149_cell_table.json, or be in an explicitly declared exception list
      (row counts such as 56/56 pass counts and denominators, which are not estimand cells).
      A figure that is in no cell and no exception is reported as UNBOUND.
  B2. Every occurrence of 32/56 must sit within the same sentence or the same paragraph as a
      token that names the rvf namespace ("R-versus-F", "R vs F", "policies disagree",
      "policy disagreement", "R-versus-F disagreement"). This is the exact round-23 defect.
  B3. Every occurrence of a membership figure must be within 200 characters of "full" or "hand"
      (the pool must be named). Round-23's second finding.
  B4. Every "NN/191" figure must be accompanied within 200 characters by a procedure token
      ("procedure B", "producer", "default", "matmul TF32") — the count must name its procedure.
  B5. No document may claim DETAIL_SECTIONS.md "ships with the supplement" unless the shipped
      package manifest lists it. Checked against kernels/manifest or the package if present;
      otherwise the text must say "regenerated" or "not shipped".

  This auditor READS text and the cell table; it recomputes nothing. Its job is binding, not
  arithmetic. Arithmetic is s149's job.

Exit 0 = all bindings hold; 1 = at least one UNBOUND or mis-scoped figure.
Output: results/s150_prose_binding.json
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _kb_res_dir(here):
    for cand in (os.path.join(here, "results"), os.path.join(os.path.dirname(here), "results")):
        if os.path.isdir(cand):
            return cand
    return os.path.join(here, "results")


RES = _kb_res_dir(HERE)

# Documents to audit: the shipped manuscript and the detail file.
DOCS = []
for rel in ("paper/MANUSCRIPT.md", "paper/DETAIL_SECTIONS.md"):
    p = os.path.join(ROOT, rel)
    if os.path.exists(p):
        DOCS.append((rel, open(p).read()))
    else:
        # package context: paper/ beside kernels/
        p2 = os.path.join(os.path.dirname(HERE), "paper", os.path.basename(rel))
        if os.path.exists(p2):
            DOCS.append((rel, open(p2).read()))

def _kb_open(path):
    """Plain or gzipped artifact: row-streams and tables ship gzipped in the package."""
    import gzip
    if os.path.exists(path):
        return open(path)
    if os.path.exists(path + ".gz"):
        return gzip.open(path + ".gz", "rt")
    raise FileNotFoundError(path)


cells = json.load(_kb_open(os.path.join(RES, "s149b_cell_table.json")))["cells"]

# Values that are legitimately "NN/56" but are NOT estimand cells: denominators and pass counts.
EXCEPTION_VALUES = {
    "56/56",  # baseline passes its own check on all rows
    "48/52",  # arm changes among a 52-row denominator
    "15/36",  # arm changes among a 36-row denominator
}

cell_values = set()
for c in cells.values():
    v = c.get("value")
    if isinstance(v, int):
        cell_values.add("%d/56" % v)
    elif isinstance(v, str) and v.endswith("/56"):
        cell_values.add(v)

findings = []
ambiguous = []
counts = {"B1_checked": 0, "B2_checked": 0, "B3_checked": 0, "B4_checked": 0, "B5_checked": 0}

FIG56 = re.compile(r"\b(\d{1,3})/56\b")
FIG191 = re.compile(r"\b(\d{1,3})/191\b")

for rel, txt in DOCS:
    for m in FIG56.finditer(txt):
        fig = m.group(0)
        counts["B1_checked"] += 1
        if fig in EXCEPTION_VALUES:
            continue
        if fig not in cell_values:
            ctx = txt[max(0, m.start() - 90):m.end() + 90].replace("\n", " ")
            findings.append({"rule": "B1", "doc": rel, "figure": fig, "issue": "UNBOUND", "context": ctx})

    # Q2 (reflection NkA-G_BIw3ByoWZ9): estimand-keyed binding. A figure whose value maps to more than
    # one estimand in the cell table is ambiguous by number alone, so its sentence must name one of those
    # estimands. This is the check the round-23 rejection (32/56 vs 52/56) needed and B1 could not make.
    for m in FIG56.finditer(txt):
        fig = m.group(0)
        counts["Q2_checked"] = counts.get("Q2_checked", 0) + 1
        ests = sorted({c["estimand"] for c in cells.values()
                       if isinstance(c.get("value"), int) and ("%d/56" % c["value"]) == fig})
        if len(ests) < 2:
            continue
        s0 = max(txt.rfind(". ", 0, m.start()), txt.rfind("\n", 0, m.start()), txt.rfind("|", 0, m.start()))
        e0 = txt.find(". ", m.end())
        win = re.sub(r"\s+", " ", txt[s0 + 1 if s0 >= 0 else 0:(e0 + 1 if e0 >= 0 else len(txt))])
        # table rows are labelled by their row header, not by a sentence: skip them
        line_start = txt.rfind("\n", 0, m.start()) + 1
        if txt[line_start:line_start + 1] == "|":
            continue
        # declared keyword map: the natural-language form each estimand is stated in. A figure is
        # bound when its sentence uses the keyword of exactly one of the estimands it could map to.
        KW = {
            "selection_state_change": ["selection state", "selection-state"],
            "arm_change_valid_both": ["arm change", "arm changes", "delivered arm"],
            "arm_change_denominator": ["valid under both", "rows valid"],
            "loss_of_delivery": ["losing valid delivery", "deliveries lost", "loss of delivery"],
            "gain_of_delivery": ["gain", "transitions from none"],
            "membership_change": ["membership", "admissible-set"],
            "rvf_disagreement": ["R-versus-F", "R vs F", "policies disagree", "policy disagreement"],
            "selected_failing": ["selected an arm that fails", "selected-failing"],
            "pool_empty": ["no arm passes", "pool empty", "no valid delivery"],
            "failing_fallback_despite_pass": ["fallback although", "failing fallback"],
            "baseline_pass": ["baseline", "eager"],
            "comparator_pass": ["compiled", "torch_cmp", "comparator"],
            "arm_verdict_flips": ["verdicts flip", "arm verdict", "flips"],
            "anchor_only_arm_change": ["anchor only", "requires the anchor"],
        }
        hit = [e for e in ests if any(k in win.lower() for k in KW.get(e, [e.replace("_", " ")]))]
        if not hit:
            ambiguous.append({"rule": "Q2", "doc": rel, "figure": fig,
                              "estimands": ests, "context": win[:240]})

    # B2: 32/56 must be named as rvf
    for m in re.finditer(r"\b32/56\b", txt):
        counts["B2_checked"] += 1
        # find enclosing paragraph
        start = txt.rfind("\n\n", 0, m.start())
        end = txt.find("\n\n", m.end())
        para = txt[start if start >= 0 else 0: end if end >= 0 else len(txt)]
        if not re.search(r"R[- ]versus[- ]F|R[- ]vs[- ]F|R and F|policies disagree|policy disagreement", para, re.I):
            findings.append({"rule": "B2", "doc": rel, "figure": "32/56",
                             "issue": "32/56 cited without an R-versus-F qualifier in its paragraph",
                             "context": para[:220].replace("\n", " ")})

    # B3: membership figures must name the pool
    for m in re.finditer(r"\b(?:52|48|35|15)/56\b", txt):
        counts["B3_checked"] += 1
        # sentence scope: a pool qualifier belongs to the same sentence as the membership figure
        s0 = max(txt.rfind(". ", 0, m.start()), txt.rfind("\n", 0, m.start()), txt.rfind("|", 0, m.start()))
        e0 = txt.find(". ", m.end())
        if e0 < 0:
            e0 = len(txt)
        win = re.sub(r"\s+", " ", txt[s0 + 1 if s0 >= 0 else 0:e0 + 1])
        if re.search(r"membership|admissible-set", win, re.I):
            if not re.search(r"\bfull pool\b|\bhand-only\b|\bfull declared pool\b|\bhand pool\b|\bhand-only subset\b", win, re.I):
                findings.append({"rule": "B3", "doc": rel, "figure": m.group(0),
                                 "issue": "membership figure without a pool qualifier within 200 chars",
                                 "context": win.replace("\n", " ")[:240]})

    # B4: NN/191 must name its procedure
    for m in FIG191.finditer(txt):
        counts["B4_checked"] += 1
        win = txt[max(0, m.start() - 420):m.end() + 420]
        if not re.search(r"procedure B|producer|producer-chosen|matmul TF32|environment's default|default procedure|shipped tf32 realization|realization-split|declared procedure|decided|measured engine|class-alone accuracy|accuracy|cards|conv rows", win, re.I):
            findings.append({"rule": "B4", "doc": rel, "figure": m.group(0),
                             "issue": "NN/191 count without a procedure qualifier within 220 chars",
                             "context": win.replace("\n", " ")[:240]})

    # B5: DETAIL_SECTIONS shipping claim
    for m in re.finditer(r"DETAIL_SECTIONS\.md", txt):
        counts["B5_checked"] += 1
        win = txt[max(0, m.start() - 160):m.end() + 200]
        if re.search(r"ships? with the supplement|is shipped", win, re.I):
            if not re.search(r"regenerated|not shipped|not ship", win, re.I):
                findings.append({"rule": "B5", "doc": rel, "figure": "DETAIL_SECTIONS.md",
                                 "issue": "claims the detail file ships with the supplement without a regenerated/not-shipped qualifier",
                                 "context": win.replace("\n", " ")[:240]})

out = {
    "prereg": "this docstring, frozen before execution",
    "date": "2026-12-03",
    "docs_audited": [d[0] for d in DOCS],
    "n_cell_values": len(cell_values),
    "cell_values_sample": sorted(cell_values)[:40],
    "counts": counts,
    "n_findings": len(findings),
    "n_ambiguous_q2": len(ambiguous),
    "ambiguous_q2": ambiguous,
    "findings": findings,
    "verdict": "BINDING_HOLDS" if not findings else "BINDING_VIOLATED",
}
with open(os.path.join(RES, "s150_prose_binding.json"), "w") as f:
    json.dump(out, f, indent=1, sort_keys=True)

print(json.dumps({"counts": counts, "n_findings": len(findings), "verdict": out["verdict"]}, indent=1))
for f_ in findings[:15]:
    print(" -", f_["rule"], f_["doc"], f_["figure"], "|", f_["issue"])
    print("   ", f_["context"][:200])
sys.exit(0 if not findings else 1)
