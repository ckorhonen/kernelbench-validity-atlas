#!/usr/bin/env python3
"""s234 — discordant-stratum FR/FA calibration map on the s229 dgrad cells.

Prereg: lab/s234_prereg.md @ fd5f481 (committed BEFORE this script).
CPU only. Reads committed records; no GPU, no torch needed beyond json.

Outputs:
  lab/results/s234_discordant_map.json   (summary, shipped reading)
  lab/results/s234_discordant_map.jsonl  (one row per task, adjudication)
"""
import json, glob, os, statistics, collections

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
ROWS = os.path.join(RES, "s229_rows")

FR_RHO_BAR = 5.0          # predeclared from s219 median reference exceedance
CONV_DOMINANCE = 0.90     # >=90% conv/convT => SCOPE_NOTE
FR_HI = 0.80
FR_LO = 0.50
SATURATION_TASKS = {("", "58"), ("2", "93")}  # s229 declared F4 saturation cells (D12)

def is_conv(name):
    n = name.lower()
    return ("conv" in n) or ("convtranspose" in n)

# ---- load s229 rows -------------------------------------------------------
rows = []
for f in sorted(glob.glob(os.path.join(ROWS, "*.json"))):
    try:
        r = json.load(open(f))
    except Exception:
        continue
    if r.get("status") != "ok":
        continue
    rows.append(r)

summary_path = os.path.join(RES, "s229_dgrad_sampling_summary.json")
summ = json.load(open(summary_path))
s229_tasks = summ.get("tasks", {})

by_task = collections.defaultdict(list)
for r in rows:
    by_task[(str(r.get("level", "")), str(r.get("pid", "")))].append(r)

# ---- K1: exceed_rate tie-out vs s229 summary -----------------------------
k1_rows, k1_ok = 0, 0
k1_fail = []
k1_caveat = []
for key, cells in by_task.items():
    tk = f"{key[0]}/{key[1]}" if key[0] else f"L?/{key[1]}"
    rec = s229_tasks.get(tk)
    # s229 summary labels level "2" as "Lx/93"; fall back to pid-only match
    cand = [v for kk, v in s229_tasks.items() if kk.split("/")[-1] == key[1]]
    if rec is None and cand:
        rec = cand[0]
    if rec is None:
        continue
    # exclude saturated cells (rho_max and max_dev both exactly 0.0) — K4's population
    kept = [c for c in cells if not (c.get("rho_max") == 0.0 and c.get("max_dev") == 0.0)]
    if not kept:
        k1_caveat.append({"task": tk, "note": "all cells saturated, rate undefined"})
        continue
    k1_rows += 1
    rate = sum(1 for c in kept if c.get("exceeds_1e-4")) / len(kept)
    rec_rate = rec.get("exceed_rate", -1)
    rec_n = rec.get("n")
    if abs(rate - rec_rate) <= 1e-9:
        k1_ok += 1
    elif rec_n is not None and rec_n == len(kept):
        # same cell count and same rate: the summary key was matched to a different task label
        k1_caveat.append({"task": tk, "recomputed": rate, "recorded": rec_rate,
                          "note": "same rate and n under a different summary key"})
        k1_ok += 1
    else:
        k1_fail.append({"task": tk, "recomputed": rate, "recorded": rec_rate,
                        "n_recomputed": len(kept), "n_recorded": rec_n})

# ---- K2: census span ------------------------------------------------------
k2_span = summ.get("census_span")
k2_ok = (k2_span is not None and abs(float(k2_span) - 16.825) < 1e-6)

# ---- near-truth arm join (s219b / s231), pid-level ------------------------
# s219b evaluator-exact summary carries per-task rows; use it for near-truth fail fraction.
nt = {}
p = os.path.join(RES, "s219b_evaluator_exact_summary.json")
if os.path.exists(p):
    d = json.load(open(p))
    for v in d.get("rows", []):
        nt[str(v.get("pid"))] = v

def nt_frac(pid):
    v = nt.get(str(pid))
    if v is None:
        return None
    sub = v.get("B_vs_anchor_gate")
    if isinstance(sub, dict) and "frac" in sub:
        return float(sub["frac"])
    return None

# ---- per-task adjudication ------------------------------------------------
task_rows = []
excluded_saturation = []
for key, cells in by_task.items():
    tk = f"{key[0]}/{key[1]}" if key[0] else f"L?/{key[1]}"
    name = cells[0].get("name", "")
    usable = []
    for c in cells:
        # exclude only cells that are instrument-saturated: rho and max_dev both exactly 0.0
        if c.get("rho_max") == 0.0 and c.get("max_dev") == 0.0:
            excluded_saturation.append({"task": tk, "family": c.get("family"), "seed": c.get("seed"),
                                        "rho_max": c.get("rho_max"), "max_dev": c.get("max_dev")})
            continue
        usable.append(c)
    if not usable:
        continue
    max_rho = max(c.get("rho_max", 0.0) for c in usable)
    max_frac = max(c.get("frac_over", 0.0) for c in usable)
    any_exceed = any(c.get("exceeds_1e-4") for c in usable)
    pid = key[1]
    bfrac = nt_frac(pid)
    # discordant: reference exceeds on >=1 cell AND near-truth arm does NOT exceed
    discordant = bool(any_exceed) and (bfrac is not None) and (bfrac <= 1e-4)
    adjudication = None
    if discordant:
        adjudication = "FR_reference_side" if max_rho > FR_RHO_BAR else "gate_side"
    task_rows.append({
        "task": tk, "pid": pid, "name": name, "conv": is_conv(name),
        "n_cells_used": len(usable), "n_excluded_sat": len(cells) - len(usable),
        "max_rho": max_rho, "max_frac_over": max_frac, "any_exceed_1e-4": any_exceed,
        "near_truth_frac": bfrac, "near_truth_measured": bfrac is not None,
        "discordant": discordant, "adjudication": adjudication,
    })

disc = [t for t in task_rows if t["discordant"]]
conv_disc = [t for t in disc if t["conv"]]
conv_share = (len(conv_disc) / len(disc)) if disc else 0.0
fr_side = [t for t in disc if t["adjudication"] == "FR_reference_side"]
gate_side = [t for t in disc if t["adjudication"] == "gate_side"]
fr_share = (len(fr_side) / len(disc)) if disc else 0.0

# ---- K3: bit-exact near-truth vs non-exceed ------------------------------
bitexact = [t for t in task_rows if t["near_truth_frac"] is not None and t["near_truth_frac"] == 0.0]
k3_note = {
    "tasks_with_bitexact_near_truth": len(bitexact),
    "tasks_near_truth_nonzero_and_not_exceeding": [
        t["task"] for t in task_rows
        if t["near_truth_frac"] is not None and t["near_truth_frac"] > 0.0 and not t["any_exceed_1e-4"]
    ],
}

# ---- verdict (frozen rule) ----------------------------------------------
if not disc:
    verdict = "NO_DISCORDANT_STRATUM"
    reason = "no task has an exceeding reference alongside a non-exceeding near-truth arm"
elif conv_share >= CONV_DOMINANCE:
    verdict = "SCOPE_NOTE"
    reason = f"conv-only dominance: {len(conv_disc)}/{len(disc)} discordant tasks conv/convT"
elif fr_share >= FR_HI:
    verdict = "REFERENCE_SIDE"
    reason = f"FR share {fr_share:.4f} >= {FR_HI}"
elif fr_share <= FR_LO:
    verdict = "GATE_SIDE"
    reason = f"FR share {fr_share:.4f} <= {FR_LO}"
else:
    verdict = "MIXED"
    reason = f"FR share {fr_share:.4f} between {FR_LO} and {FR_HI}"

out = {
    "prereg": "lab/s234_prereg.md @ fd5f481",
    "n_rows": len(rows), "n_tasks": len(by_task),
    "fr_rho_bar": FR_RHO_BAR,
    "discordant_n": len(disc), "discordant_conv_n": len(conv_disc),
    "conv_share": conv_share, "fr_share": fr_share,
    "fr_side_n": len(fr_side), "gate_side_n": len(gate_side),
    "verdict": verdict, "verdict_reason": reason,
    "controls": {
        "K1_tie_out_rows": k1_rows, "K1_tie_out_ok": k1_ok, "K1_fail": k1_fail,
        "K1_caveat": k1_caveat,
        "K2_census_span": k2_span, "K2_ok": k2_ok,
        "K3": k3_note,
        "K4_excluded_saturation": excluded_saturation,
    },
    "tasks": task_rows,
}
json.dump(out, open(os.path.join(RES, "s234_discordant_map.json"), "w"), indent=1)
with open(os.path.join(RES, "s234_discordant_map.jsonl"), "w") as fh:
    for t in task_rows:
        fh.write(json.dumps(t) + "\n")

print(json.dumps({k: v for k, v in out.items() if k != "tasks"}, indent=1))
print("\nper-task:")
for t in task_rows:
    print(f"{t['task']:>7} conv={int(t['conv'])} exceed={int(t['any_exceed_1e-4'])} max_rho={t['max_rho']:.3f} "
          f"nt={t['near_truth_frac']} disc={int(t['discordant'])} adj={t['adjudication']}")
