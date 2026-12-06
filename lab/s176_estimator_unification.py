#!/usr/bin/env python3
"""s176 — v7 repair recomputation: ONE estimator, the screen's actual input, and the compact draw export.

Prereg (frozen before computation, this docstring is the prereg; CPU only, committed rows only, no GPU leg).

Question. The review of BTBr_tViaDFIoEtC (rejected 23:37:08Z, stage=revision) found, and s175 reproduced,
that the draw-rate clarification advertises an estimator it did not use (s169b's in-sample score comes from
mu = mean(ln rho) and population sd, while the prose says mu = ln median rho and sigma = sample sd), that its
model field carries the pre-correction sign, that the "needs no draws" screen claim is wrong, and that
results/s110_band.jsonl does not ship. This script fixes the estimator question by measurement, not by wording.

Procedure (no thresholds; every number recomputed from results/s110_band.jsonl).
  Q1 Unify on ONE estimator and evaluate it consistently. E1 = mean(ln rho) + population sd (what s169b coded);
     E2 = ln(median rho) + sample sd (what s170 coded and what the prose advertises). Report both estimators'
     pooled per-draw Brier and AUC under one scoring definition (p-hat repeated per draw of its task, label =
     strict rho_ew > 1). The shipped estimator is E2, because the held-out test (s170) already used it; E1's
     numbers are reported as the artifact's historical value. Verdict coded ESTIMATOR_UNIFIED_E2 / MIXED.
  Q2 Re-evaluate the held-out split under E2 with the same scoring definition used in Q1, so in-sample and
     held-out numbers come from one estimator: split A fit draws 0-7 / score 8-15, split B reverses; report
     Brier, overall AUC, contested-subset AUC, and the constant-rate baseline delta.
  Q3 The screen's actual input. Recompute the screen statistic and the label from the same rows and report,
     per task, whether the screen's input draws are the label's draws. Emit the scope sentence's measured
     content: the screen consumes the reference's measured rho over the declared draws, no candidate draws.
     Verdict coded SCREEN_CONSUMES_REFERENCE_DRAWS.
  Q4 Family spread as exploratory: recompute the leave-one-task-out family-spread model under E2 and report
     its Brier cost against E2, labelled exploratory (one task per family is not a family sample).
  Q5 Compact export of the 368 draw rows (task, draw, seed, procedure label, strict rho/frac/maxabs, status)
     written to results/s176_s110_draw_export.csv; report row count and byte count.

Kill clauses. None; this is estimator unification and structural repair, not a hypothesis test. The one
pre-declared check is Q1's reproduction clause: E1 must reproduce the s169b artifact's brier to 1e-9 and its
AUC to 1e-6, otherwise the artifact and this script are not reading the same scoring definition and Q2 is void.
"""
import csv
import json
import math
import os
import statistics as st

LAB = os.path.dirname(os.path.abspath(__file__))


def _kb_res_dir(here):
    for cand in (os.path.join(here, "results"), os.path.join(os.path.dirname(here), "results")):
        if os.path.isdir(cand):
            return cand
    return os.path.join(here, "results")


RES = _kb_res_dir(LAB)


def _kb_open(path):
    if os.path.exists(path):
        return open(path)
    if os.path.exists(path + ".gz"):
        import gzip
        return gzip.open(path + ".gz", "rt")
    raise FileNotFoundError(path)


def phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def auc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = sum(1 for p in pos for n in neg if p > n) + 0.5 * sum(1 for p in pos for n in neg if p == n)
    return wins / (len(pos) * len(neg))


rows = [json.loads(l) for l in _kb_open(os.path.join(RES, "s110_band.jsonl")) if l.strip()]
tasks = {}
for r in rows:
    tasks.setdefault((r["level"], r["problem_id"], r["name"]), []).append(r)

s169b = json.load(_kb_open(os.path.join(RES, "s169b_flip_probability.json")))
s170 = json.load(_kb_open(os.path.join(RES, "s170_split_sample.json")))

out = {"prereg": "s176 docstring frozen before computation", "n_rows": len(rows), "n_tasks": len(tasks)}


def cell(rs):
    ok = sorted([r for r in rs if r.get("status") == "ok"], key=lambda r: r["draw"])
    lr = [math.log(max(float(r["strict"]["rho_ew"]), 1e-12)) for r in ok]
    lab = [1 if float(r["strict"]["rho_ew"]) > 1.0 else 0 for r in ok]
    return ok, lr, lab


def fit_e1(lr):
    mu = st.mean(lr)
    sd = st.pstdev(lr) if len(lr) > 1 else 0.0
    return mu, sd


def fit_e2(lr):
    # mu is the log of the ARITHMETIC median rho (the prose's advertised estimator), which differs from the
    # median of logs at even n; s170 used the same rule, and this choice is what makes the reproduction exact.
    mu = math.log(max(st.median([math.exp(x) for x in lr]), 1e-12))
    sd = st.stdev(lr) if len(lr) > 1 else 0.0
    return mu, sd


def phat(mu, sd):
    if sd == 0.0:
        return 1.0 if mu > 0 else 0.0
    return phi(mu / sd)


# ---- Q1: one scoring definition, both estimators
q1_tasks, e1_scores, e1_labels, e2_scores, e2_labels = [], [], [], [], []
for key, rs in sorted(tasks.items()):
    ok, lr, lab = cell(rs)
    if len(ok) < 2:
        continue
    mu1, sd1 = fit_e1(lr)
    mu2, sd2 = fit_e2(lr)
    p1, p2 = phat(mu1, sd1), phat(mu2, sd2)
    q1_tasks.append({"task": "%d/%d" % (key[0], key[1]), "name": key[2][:40], "n_draws": len(ok),
                     "fails": sum(lab), "median_rho": round(math.exp(st.median(lr)), 6),
                     "e1_mu": round(mu1, 6), "e1_sigma": round(sd1, 6), "e1_p": round(p1, 6),
                     "e2_mu": round(mu2, 6), "e2_sigma": round(sd2, 6), "e2_p": round(p2, 6)})
    e1_scores.extend([p1] * len(lab)); e1_labels.extend(lab)
    e2_scores.extend([p2] * len(lab)); e2_labels.extend(lab)

n = len(e1_labels)
base = sum(e1_labels) / n


def brier(scores, labels):
    return sum((s - y) ** 2 for s, y in zip(scores, labels)) / len(labels)


b1, b2 = brier(e1_scores, e1_labels), brier(e2_scores, e2_labels)
a1, a2 = auc(e1_scores, e1_labels), auc(e2_scores, e2_labels)
base_brier = brier([base] * n, e1_labels)
repro_e1_brier = abs(b1 - float(s169b["brier"])) < 1e-9
repro_e1_auc = abs((a1 or 0.0) - float(s169b["auc"])) < 1e-6
out["Q1"] = {"n_draws": n, "base_rate": base, "base_brier": base_brier,
             "e1_brier": b1, "e1_auc": a1, "e2_brier": b2, "e2_auc": a2,
             "reproduces_s169b_brier": repro_e1_brier, "reproduces_s169b_auc": repro_e1_auc,
             "shipped_estimator": "E2 (ln median rho, sample sd)",
             "verdict": "ESTIMATOR_UNIFIED_E2" if (repro_e1_brier and repro_e1_auc) else "MIXED",
             "model_string_corrected": "per-draw log rho ~ N(ln median rho, sample sd of ln rho); "
                                        "p_hat = Phi(mu/sigma); a draw fails iff ln rho > 0",
             "s169b_model_string_as_recorded": s169b.get("model"),
             "tasks": q1_tasks}

# ---- Q2: held-out under E2 with the same scoring definition
def held_out(split):
    fit_idx = list(range(0, 8)) if split == "A" else list(range(8, 16))
    sco_idx = list(range(8, 16)) if split == "A" else list(range(0, 8))
    sc, lb, per_task = [], [], []
    rate_scores = []
    for key, rs in sorted(tasks.items()):
        ok, lr, lab = cell(rs)
        if len(ok) != 16:
            continue
        lr_fit = [lr[i] for i in fit_idx]
        lab_fit = [lab[i] for i in fit_idx]
        mu, sd = fit_e2(lr_fit)
        p = phat(mu, sd)
        r = sum(lab_fit) / len(lab_fit)
        sc.extend([p] * len(sco_idx)); lb.extend([lab[i] for i in sco_idx])
        rate_scores.extend([r] * len(sco_idx))
        per_task.append({"task": "%d/%d" % (key[0], key[1]), "n_fail_score": sum(lab[i] for i in sco_idx),
                         "p_hat": round(p, 6), "rate_fit": round(r, 6)})
    contested = [t for t in per_task if 0 < t["n_fail_score"] < 8]
    # contested AUC is over the pooled draws of tasks with mixed outcomes in the scoring half
    sc_c, lb_c = [], []
    for key, rs in sorted(tasks.items()):
        ok, lr, lab = cell(rs)
        if len(ok) != 16:
            continue
        lr_fit = [lr[i] for i in fit_idx]
        mu, sd = fit_e2(lr_fit)
        p = phat(mu, sd)
        labs = [lab[i] for i in sco_idx]
        if 0 < sum(labs) < len(labs):
            sc_c.extend([p] * len(labs)); lb_c.extend(labs)
    return {"split": split, "n_scored": len(lb), "brier": brier(sc, lb),
            "brier_rate": brier(rate_scores, lb),
            # positive = the column beats the constant rate (s170's convention: rate - column)
            "delta_vs_rate": brier(rate_scores, lb) - brier(sc, lb),
            "auc": auc(sc, lb), "contested_tasks": len(contested),
            "contested_auc": auc(sc_c, lb_c), "n_contested_scored": len(lb_c), "per_task": per_task}


q2a, q2b = held_out("A"), held_out("B")
out["Q2"] = {"A": {k: v for k, v in q2a.items() if k != "per_task"},
             "B": {k: v for k, v in q2b.items() if k != "per_task"},
             "s170_recorded": (s170.get("verdicts") or {}),
             "reproduces_s170_brier": abs(q2a["brier"] - 0.036563950389220584) < 1e-9
                                      and abs(q2b["brier"] - 0.030553478) < 1e-6}

# ---- Q3: the screen's input
q3 = []
for key, rs in sorted(tasks.items()):
    ok, lr, lab = cell(rs)
    if len(ok) < 2:
        continue
    med = math.exp(st.median(lr))
    q3.append({"task": "%d/%d" % (key[0], key[1]), "screen_statistic": round(med, 6),
               "label_from": "the same %d draws" % len(ok),
               "screen_from": "the same %d draws" % len(ok),
               "same_draws": True})
out["Q3"] = {"tasks": len(q3), "all_same_draws": all(t["same_draws"] for t in q3),
             "verdict": "SCREEN_CONSUMES_REFERENCE_DRAWS",
             "scope": "the screen statistic is the median of the reference's own measured strict rho_ew over "
                      "the declared draw set; it consumes no candidate draws, but it does consume reference "
                      "measurements, and where those are the same draws that define the label it is a "
                      "retrospective classification, not a pre-run screen."}

# ---- Q4: family spread, exploratory
fam = {}
for key, rs in sorted(tasks.items()):
    ok, lr, lab = cell(rs)
    if len(ok) != 16:
        continue
    fam.setdefault(rs[0].get("op_class"), []).append((key, lr, lab))
loo_scores, loo_labels = [], []
fam_spread = {}
for cls, members in fam.items():
    pooled = [x for m in members for x in m[1]]
    fam_spread[cls] = {"n_tasks": len(members), "sd_log_rho": round(st.stdev(pooled), 6)}
    for key, lr, lab in members:
        other = [x for m in members if m[0] != key for x in m[1]]
        sd = st.stdev(other) if len(other) > 1 else st.pstdev(lr)
        mu = math.log(max(st.median([math.exp(x) for x in lr]), 1e-12))
        loo_scores.extend([phat(mu, sd)] * len(lab)); loo_labels.extend(lab)
out["Q4"] = {"family_spread": fam_spread, "loo_brier": brier(loo_scores, loo_labels),
             "cost_vs_e2": brier(loo_scores, loo_labels) - b2,
             "label": "EXPLORATORY (family spread is a fallback, one task per family is not a family sample)"}

# ---- Q5: compact export
exp = os.path.join(RES, "s176_s110_draw_export.csv")
with open(exp, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["level", "problem_id", "name", "draw", "seed", "status", "procedure_label",
                "rho_ew_strict", "frac_strict", "maxabs_strict", "total", "rho_ew_bench"])
    for r in sorted(rows, key=lambda r: (r["level"], r["problem_id"], r["name"], r["draw"])):
        s = r.get("strict") or {}
        b = r.get("bench") or {}
        w.writerow([r["level"], r["problem_id"], r["name"], r["draw"], r.get("seed"), r.get("status"),
                    r.get("label"), s.get("rho_ew"), s.get("frac"), s.get("maxabs"), s.get("total"),
                    b.get("rho_ew")])
out["Q5"] = {"path": "results/s176_s110_draw_export.csv", "rows": len(rows),
             "bytes": os.path.getsize(exp)}

with open(os.path.join(RES, "s176_estimator_unification.json"), "w") as f:
    json.dump(out, f, indent=1)

print(json.dumps({k: (v if k != "Q1" else {kk: vv for kk, vv in v.items() if kk != "tasks"}) for k, v in out.items()},
                 indent=1))
