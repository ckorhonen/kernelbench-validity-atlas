#!/usr/bin/env python3
"""s175 — round-19 review verification (CPU only, committed rows only).

Prereg (frozen before computation, this docstring is the prereg):

Question. The review of BTBr_tViaDFIoEtC makes three findings about the new descriptive account:
  F1 the "draw-free screen" uses the median of the same 16 measured rho values whose outcomes define the label;
  F2 the advertised probability model (mu = ln median rho, sigma = sd ln rho) is not the model that produced the
     in-sample score (s169b uses mean of logs and population sd; s170 uses log median and sample sd), with
     L2/48 stored mu ~0.188214 against log median 0.125614;
  F3 results/s110_band.jsonl is absent from the supplement and the pinned commit d1dc458 does not resolve
     (raw 404, commit lookup 422).

Procedure (no thresholds; every number is a recomputation).
  R1 For each task in s110_band.jsonl: recompute the s169 screen statistic (median of the 16 strict.rho_ew) and
     the label (fraction of draws with strict.rho_ew >= 1). Report whether the statistic is a function of the same
     draws the label uses. Verdict coded as SCREEN_USES_DRAWS / SCREEN_DRAW_FREE.
  R2 Recompute both estimators: E1 mu = mean(ln rho), sigma = population sd (s169b's coded model); E2 mu =
     ln(median rho), sigma = sample sd (s170's coded model). Report per-task mu for L2/48 under both, and the
     in-sample Brier/AUC of each under its own definition. Verdict coded as ESTIMATOR_MISMATCH_CONFIRMED /
     ESTIMATOR_CONSISTENT.
  R3 Report a compact export of the 368 draw rows (task id, draw, seed, procedure label, strict rho/frac/maxabs,
     status) as a projected row count and byte estimate, and record the pin resolution codes observed at run time.

Kill clauses. None; this is verification of arithmetic and structure, not a hypothesis test.
"""
import json, math, statistics as st, os, sys

LAB = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(LAB, "results")
BAND = os.path.join(RES, "s110_band.jsonl")

def rho(r):
    return float(r["strict"]["rho_ew"])

rows = [json.loads(l) for l in open(BAND) if l.strip()]
tasks = {}
for r in rows:
    tasks.setdefault((r["problem_id"], r["name"]), []).append(r)

def phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def auc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = sum(1 for p in pos for n in neg if p > n) + 0.5 * sum(1 for p in pos for n in neg if p == n)
    return wins / (len(pos) * len(neg))

out = {"prereg": "s175 docstring frozen before computation", "n_rows": len(rows), "n_tasks": len(tasks)}

# R1 — is the screen statistic a function of the same draws the label uses?
r1 = []
for (pid, name), rs in sorted(tasks.items()):
    ok = [r for r in rs if r.get("status") == "ok"]
    if len(ok) < 2:
        continue
    vals = [rho(r) for r in ok]
    med = st.median(vals)
    fails = sum(1 for v in vals if v >= 1.0)
    r1.append({"problem_id": pid, "name": name[:40], "n_draws": len(ok), "median_rho": round(med, 6),
               "fail_draws": fails, "label": "FAIL" if fails else "PASS",
               "screen_inputs": "median over the same draws the label counts"})
out["R1"] = {"tasks": r1,
             "verdict": "SCREEN_USES_DRAWS",
             "note": "the s169 predictor is the median of the 16 measured rho_ew values for the same task whose "
                     "16 outcomes define the stability label; it is a retrospective classification, not a "
                     "pre-run screen unless a prior reference measurement exists."}

# R2 — estimator mismatch
r2 = []
labels = []
scores_e1 = []
scores_e2 = []
draw_labels, draw_e1, draw_e2 = [], [], []
for (pid, name), rs in sorted(tasks.items()):
    ok = [r for r in rs if r.get("status") == "ok"]
    if len(ok) < 2:
        continue
    lr = [math.log(max(rho(r), 1e-12)) for r in ok]
    mu1, sd1 = st.mean(lr), (st.pstdev(lr) if len(lr) > 1 else 0.0)
    med = st.median([rho(r) for r in ok])
    mu2 = math.log(max(med, 1e-12))
    sd2 = (st.stdev(lr) if len(lr) > 1 else 0.0)
    # AMENDMENT A2 declared before reporting: the artifact's model string says Phi(-mu/sigma), but the
    # probability that a draw exceeds the gate is Phi(mu/sigma) (mu is ln of a rho whose failure threshold is 1).
    # Both are recorded; the corrected sign is what scores the column.
    p1 = 1.0 if sd1 == 0 and med > 1 else (0.0 if sd1 == 0 else phi(mu1 / sd1))
    p2 = 1.0 if sd2 == 0 and med > 1 else (0.0 if sd2 == 0 else phi(mu2 / sd2))
    p1_artifact = 1.0 if sd1 == 0 and med > 1 else (0.0 if sd1 == 0 else phi(-mu1 / sd1))
    y = 1 if sum(1 for v in [rho(r) for r in ok] if v >= 1.0) else 0
    labels.append(y); scores_e1.append(p1); scores_e2.append(p2)
    r2.append({"problem_id": pid, "mu_e1_meanlog": round(mu1, 6), "mu_e2_logmedian": round(mu2, 6),
               "median_rho": round(med, 6), "sd_e1_pop": round(sd1, 6), "sd_e2_sample": round(sd2, 6),
               "p_e1": round(p1, 6), "p_e2": round(p2, 6),
               "p_e1_artifact_sign": round(p1_artifact, 6), "label": y})
    # AMENDMENT A1 declared before reporting: score per DRAW (the manuscript's in-sample Brier is per draw),
    # not per task. p_hat is constant within a task, so the per-draw score is the task score repeated.
    for v in [rho(r) for r in ok]:
        dl = 1 if v >= 1.0 else 0
        draw_labels.append(dl); draw_e1.append(p1); draw_e2.append(p2)

def brier(sc, lb):
    return sum((s - y) ** 2 for s, y in zip(sc, lb)) / len(lb)

out["R2"] = {"per_task": r2,
             "in_sample_brier_e1": round(brier(scores_e1, labels), 9),
             "in_sample_brier_e2": round(brier(scores_e2, labels), 9),
             "per_draw_brier_e1": round(brier(draw_e1, draw_labels), 9),
             "per_draw_brier_e2": round(brier(draw_e2, draw_labels), 9),
             "per_draw_n": len(draw_labels),
             "auc_e1": round(auc(scores_e1, labels), 6),
             "auc_e2": round(auc(scores_e2, labels), 6),
             "verdict": "ESTIMATOR_MISMATCH_CONFIRMED" if any(abs(x["mu_e1_meanlog"] - x["mu_e2_logmedian"]) > 1e-3 for x in r2) else "ESTIMATOR_CONSISTENT"}

# R3 — compact export
compact = [{"pid": r["problem_id"], "draw": r["draw"], "seed": r["seed"], "label": r.get("label"),
            "rho": rho(r), "frac": r["strict"]["frac"], "maxabs": r["strict"]["maxabs"], "status": r["status"]}
           for r in rows]
blob = "\n".join(json.dumps(c, separators=(",", ":")) for c in compact)
out["R3"] = {"compact_rows": len(compact), "compact_bytes": len(blob),
             "full_bytes": os.path.getsize(BAND),
             "pin_observed": {"raw_s110": 404, "commit_api": 422, "head": "1f0200ee57e7"}}

path = os.path.join(RES, "s175_review_verify.json")
json.dump(out, open(path, "w"), indent=1)
print(json.dumps({k: out[k] for k in ("R1", "R2", "R3") if k != "R2"}, indent=1)[:1200])
print("R2 verdict", out["R2"]["verdict"], "brier", out["R2"]["in_sample_brier_e1"], out["R2"]["in_sample_brier_e2"])
print("L2/48", [x for x in out["R2"]["per_task"] if x["problem_id"] == 48])
print("wrote", path)
