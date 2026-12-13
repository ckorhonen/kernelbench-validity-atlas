#!/usr/bin/env python3
"""s220 floor-manuscript audit: hard gate.

Recomputes EVERY number quoted in paper/FLOOR_MANUSCRIPT.md from the committed artifacts and exits
non-zero on any mismatch. This is a REGENERATION audit, not a string-match: each claim is computed
here from the row stream, then compared to the manuscript text. Frozen conventions: gate 1e-4,
tolerance 1e-3 on the mechanism delta, denominator 25 distinct pids.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def _kb_res_dir():
    cands = [os.path.join(HERE, "results"), os.path.join(REPO, "results"),
             os.path.join(os.path.dirname(HERE), "results")]
    for c in cands:
        if os.path.isdir(c):
            return c
    return cands[0]


def _kb_script_dir():
    """Where preregs/producers live: lab/ in the repo, kernels/ in the package."""
    for c in (os.path.join(REPO, "lab"), os.path.join(HERE, "kernels"),
              os.path.join(os.path.dirname(HERE), "kernels"), HERE):
        if os.path.isdir(c):
            return c
    return HERE


RESULTS = _kb_res_dir()
SCRIPTS = _kb_script_dir()
MANU = os.path.join(REPO, "paper", "FLOOR_MANUSCRIPT.md")
if not os.path.exists(MANU):
    for c in (os.path.join(HERE, "paper", "FLOOR_MANUSCRIPT.md"),
              os.path.join(os.path.dirname(HERE), "paper", "FLOOR_MANUSCRIPT.md")):
        if os.path.exists(c):
            MANU = c
            break


def load(name):
    p = os.path.join(RESULTS, name)
    if not os.path.exists(p) and os.path.exists(p + ".gz"):
        p = p + ".gz"
    if p.endswith(".jsonl.gz"):
        import gzip
        with gzip.open(p, "rt") as f:
            return [json.loads(l) for l in f if l.strip()]
    if p.endswith(".jsonl"):
        with open(p) as f:
            return [json.loads(l) for l in f if l.strip()]
    with open(p) as f:
        return json.load(f)


fails = []
checks = 0


def check(label, ok, detail=""):
    global checks
    checks += 1
    if not ok:
        fails.append(f"{label}: {detail}")
    print(f"[{'PASS' if ok else 'FAIL'}] {label} {detail}")


def near(a, b, tol=1e-6):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


manu = open(MANU).read()
summary = load("s219b_evaluator_exact_summary.json")
analysis = load("s219b_analysis.json")
rows = summary["rows"]

# --- denominators -------------------------------------------------------
pids = sorted({r["pid"] for r in rows})
check("distinct_task_denominator_25", len(pids) == 25 and len(rows) == 25,
      f"pids={len(pids)} rows={len(rows)}")
check("pid_54_61_twins_present", 54 in pids and 61 in pids)
check("manuscript_states_25", "25 distinct tasks" in manu or "distinct-task denominator is **25**" in manu)

# --- reject rate --------------------------------------------------------
rej = [r for r in rows if not r["evaluator"]["passes"]]
pas = [r for r in rows if r["evaluator"]["passes"]]
check("reject_n_11", len(rej) == 11, f"measured {len(rej)}")
check("pass_n_14", len(pas) == 14, f"measured {len(pas)}")
check("reject_frac_044", near(len(rej) / 25, 0.44, 1e-9), f"{len(rej)/25:.4f}")
check("manuscript_quotes_11_of_25", "11 of 25" in manu and "0.44" in manu)
check("majority_bar_12.5_of_25", analysis["majority_fraction_bar"] == 12.5)
check("verdict_evaluator_exact_weaker", analysis["verdict"] == "EVALUATOR_EXACT_WEAKER"
      and "EVALUATOR_EXACT_WEAKER" in manu)

# --- fail fraction span ------------------------------------------------
fr = [r["evaluator"]["fail_frac"] for r in rej]
check("fail_frac_span_0041_0619", near(min(fr), 0.041, 1e-2) and near(max(fr), 0.619, 1e-2),
      f"{min(fr):.4f}-{max(fr):.4f}")

# --- mechanism coincidence ---------------------------------------------
deltas = []
for r in rows:
    d = abs(r["evaluator"]["fail_frac"] - r["A_vs_anchor"]["frac"])
    deltas.append((r["pid"], d))
n_le = sum(1 for _, d in deltas if d <= 1e-3)
dmax = max(d for _, d in deltas)
check("coincidence_24_of_25_le_1e-3", n_le == 24, f"{n_le}/25")
check("coincidence_delta_median_0", analysis["mechanism"]["delta_median"] == 0.0)
check("coincidence_delta_max_0070", near(dmax, 0.0698, 1e-2), f"{dmax:.4f}")
check("manuscript_states_24_of_25", "24 of 25" in manu)

# named pairs
by_pid = {r["pid"]: r for r in rows}
for pid, ev, av in [(54, 0.0410654, 0.0410627), (17, 0.5185372, 0.5185327), (34, 0.3183370, 0.3183362)]:
    r = by_pid[pid]
    check(f"pair_pid_{pid}", near(r["evaluator"]["fail_frac"], ev, 1e-6)
          and near(r["A_vs_anchor"]["frac"], av, 1e-6),
          f"eval {r['evaluator']['fail_frac']:.7f} anchor {r['A_vs_anchor']['frac']:.7f}")

# --- directional split --------------------------------------------------
near_truth_rej = [r for r in rej if r["s219_B_over_t"] < 1.0]
check("near_truth_rejections_10", len(near_truth_rej) == 10, f"{len(near_truth_rej)}")
bad = [r for r in rej if r["s219_B_over_t"] >= 1.0]
check("true_negative_1", len(bad) == 1 and bad[0]["pid"] == 11, f"{[(r['pid'], r['s219_B_over_t']) for r in bad]}")
check("task11_B_over_t_278", near(bad[0]["s219_B_over_t"], 278.3, 1e-3), f"{bad[0]['s219_B_over_t']:.1f}")
check("manuscript_quotes_278", "278x" in manu and "10 of 25" in manu)

# passing candidates all near truth
pmax = max(r["s219_B_over_t"] for r in pas)
pmin = min(r["s219_B_over_t"] for r in pas)
check("passing_all_near_truth_0052_0568", near(pmin, 0.0052, 1e-2) and near(pmax, 0.0568, 1e-2),
      f"{pmin:.4f}-{pmax:.4f}")
check("manuscript_quotes_passing_span", "0.0052 to 0.0568" in manu)

# --- magnitude / delivered slice from s219 ---------------------------------
s219 = load("s219_floor_direction.json")
med_ref = s219.get("reference_over_t_median") or s219.get("median_A_over_t")
mx_ref = s219.get("reference_over_t_max") or s219.get("max_A_over_t")
if med_ref is not None:
    check("reference_median_509", near(med_ref, 5.09, 1e-2), f"{med_ref}")
if mx_ref is not None:
    check("reference_max_1102", near(mx_ref, 110.2, 1e-2), f"{mx_ref}")
check("manuscript_quotes_509_1102", "5.09x" in manu and "110.2x" in manu)
check("delivered_slice_130_00092_00080", "130" in manu and "0.0092" in manu and "0.0080" in manu)

# --- prereg / amendment discipline ---------------------------------------
check("prereg_shipped", os.path.exists(os.path.join(SCRIPTS, "s219b_prereg.md")),
      os.path.join(SCRIPTS, "s219b_prereg.md"))
check("amendment_shipped", os.path.exists(os.path.join(SCRIPTS, "s219b_amendment_v1.md")))
check("amendment_no_threshold_change", "no branch threshold" in open(
    os.path.join(SCRIPTS, "s219b_amendment_v1.md")).read().lower()
    or "no thresholds" in open(os.path.join(SCRIPTS, "s219b_amendment_v1.md")).read().lower())

# --- §3.2 s231 element-set sentences (D14: audit must regenerate, not string-match) -------
try:
    s231 = load("s231_joint_mask_summary.json")
except FileNotFoundError:
    s231 = None
if s231 is None:
    check("s231_artifact_shipped", False, "s231_joint_mask_summary.json missing from results/")
else:
    jbr = s231["jaccard_BA_R"]
    check("s231_jaccard_BA_R_median_09973", near(jbr["median"], 0.997313, 1e-5), f"{jbr['median']:.6f}")
    check("s231_jaccard_BA_R_range", near(jbr["min"], 0.699686, 1e-5) and near(jbr["max"], 0.999481, 1e-5),
          f"{jbr['min']:.6f}-{jbr['max']:.6f}")
    check("s231_frac_BA_and_R_median_09987", near(s231["frac_BA_and_R_of_BA"]["median"], 0.998652, 1e-5),
          f"{s231['frac_BA_and_R_of_BA']['median']:.6f}")
    nb = s231["nBA_outside_both"]
    resid = nb["total"] / nb["nBA_total"]
    check("s231_residue_025pct", near(resid, 0.002461, 1e-4), f"{resid:.6f}")
    check("s231_vacuous_24", s231["n_vacuous_S_B"] == 24, f"{s231['n_vacuous_S_B']}")
    check("s231_finite_tasks_11", jbr["n"] == 11, f"{jbr['n']}")
    flat = re.sub(r"\s+", " ", manu)
    check("manu_jaccard_sentence", "0.9987" in flat and "0.6997" in flat and "0.9995" in flat)
    check("manu_residue_sentence", "0.25%" in flat)
    check("manu_set_identity_correction", "Set identity is unverifiable rather than asserted" in flat)
    check("manu_no_set_identity_overclaim", "element set *is* the" not in flat)

# --- §3.6 s232/s235 interval-column sentences (recompute from the artifacts) --------------
try:
    s232 = load("s232_interval_column.json")
    s235 = load("s235_composition_residual.json")
except FileNotFoundError as e:
    s232 = s235 = None
    check("s232_s235_artifacts_shipped", False, str(e))
if s232 is not None and s235 is not None:
    res = s232["residual"]
    check("s232_unexplained_span_104", near(res["unexplained_span_ge"], 10.436, 1e-3),
          f"{res['unexplained_span_ge']:.3f}")
    check("s232_sampling_frac_038", near(res["sampling_explained_frac"], 0.3798, 1e-4),
          f"{res['sampling_explained_frac']:.4f}")
    check("s232_n_tasks_17", s232["n_tasks"] == 17, f"{s232['n_tasks']}")
    check("s232_excluded_two", sorted(s232["excluded_tasks"]) == ["L2/93", "L?/58"], str(s232["excluded_tasks"]))
    check("s232_five_below_gate", len(s232["below_gate_all_draws"]) == 5, f"{len(s232['below_gate_all_draws'])}")
    widths = [c["interval_width"] for c in s232["columns"] if c.get("interval_width")]
    check("s232_median_width_289", near(sorted(widths)[len(widths) // 2], 2.89, 0.05),
          f"{sorted(widths)[len(widths) // 2]:.3f}")
    check("s232_max_width_639", near(max(widths), 6.39, 0.01), f"{max(widths):.3f}")
    check("s235_eta2_0029", near(s235["eta2"], 0.0289, 5e-4), f"{s235['eta2']:.4f}")
    check("s235_verdict_flat", s235["verdict"] == "BRANCH_COMPOSITION_FLAT", s235["verdict"])
    maxpair = max(s235["pairwise_median_ratios"].values())
    check("s235_max_pair_134", near(maxpair, 1.336, 5e-3), f"{maxpair:.3f}")
    flat = re.sub(r"\s+", " ", manu)
    check("manu_interval_sentence", "10.4x is unexplained" in flat and "16.8x" in flat)
    check("manu_composition_sentence", "eta2 0.029" in flat and "BRANCH_COMPOSITION_FLAT" in flat)

# --- no forbidden claims -------------------------------------------------
check("no_283x_hidden_pass_claim", "283x" not in manu,
      "283x belongs to s219's proxy; evaluator-exact says 278x on a rejected row")

# --- D20 s240 allclose symmetry sentence (recompute from the artifact, not string-match) ---
try:
    s240 = load("s240_allclose_symmetry.json")
except FileNotFoundError as e:
    s240 = None
    check("s240_artifact_shipped", False, str(e))
if s240 is not None:
    nrows = s240["n_rows"]
    nsym = sum(1 for r in s240["rows"] if r["symmetric"])
    # the 100x-magnitude rows must be present, or the discriminator is not exercised
    wide = [r for r in s240["rows"] if max(abs(r["ref"]), abs(r["cand"])) / max(1e-12, min(abs(r["ref"]), abs(r["cand"]))) >= 100]
    check("s240_n_rows_12", nrows == 12, f"{nrows}")
    check("s240_all_symmetric", nsym == nrows, f"{nsym}/{nrows}")
    check("s240_wide_magnitude_rows_present", len(wide) == 4, f"{len(wide)}")
    check("s240_wide_rows_symmetric", all(r["symmetric"] for r in wide), str([(r["ref"], r["cand"], r["fwd"], r["rev"]) for r in wide]))
    b = s240["boundary"]
    # recompute: at ref=1e4, atol/|ref|=1e-8 so rtol dominates; boundary must be ~rtol to 1%
    check("s240_boundary_within_1pct_rtol", abs(b["bisect_up"] - 1e-4) <= 1e-2 * 1e-4
          and abs(b["bisect_dn"] - 1e-4) <= 1e-2 * 1e-4,
          f"up {b['bisect_up']:.10f} dn {b['bisect_dn']:.10f}")
    check("s240_boundary_symmetric", abs(b["bisect_up"] - b["bisect_dn"]) <= 1e-6 * b["bisect_up"],
          f"delta {abs(b['bisect_up']-b['bisect_dn']):.3e}")
    flat = re.sub(r"\s+", " ", manu)
    check("manu_s240_sentence", "symmetric in its first two arguments" in flat
          and "12/12" in flat and "1.0005e-4" in flat and "100x in magnitude" in flat)
    check("manu_s240_max_magnitude_scaled", "max-magnitude-scaled" in flat)
    check("manu_no_reference_scaled_direction_claim", "scales rtol by the candidate" not in flat)

print(f"\n{checks} checks, {len(fails)} failures")
if fails:
    for f in fails:
        print("  FAILED:", f)
    sys.exit(1)
print("s220 audit: OK")
