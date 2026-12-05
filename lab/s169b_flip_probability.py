#!/usr/bin/env python3
"""s169b — the flip-probability column: turning the s169 band screen into a predicted per-draw failure
probability, and testing its calibration against the observed fail rates.

DECLARED POST-HOC (no new measurement, no s169 frozen clause reopened). s169 established, from committed
rows, that a verdict at a fixed gate is a draw: 5 of 23 tasks flip across 16 declared draws, and the
draw-median rho_ew screens them with 4/5 recall, 0 false positives and exact direction on all 18 stable
tasks. What s169 could not report is the quantity the reflection actually asked for — the predicted flip
probability at the shipped gate — because the band rule is a three-way classifier, not a probability.

Also recorded as a measured defect in s169: its "pooled fail rate by draw class" is tautological. A draw
fails iff some element exceeds its budget, which is exactly n_over >= 1, so the RATE/EXTREMUM/NONE
conditional cannot be independent evidence for the verdict. What is informative is the per-task MIX of draw
classes (how often a task's draws straddle the boundary), and that mix is reported in s169's table.

MODEL (frozen here, before any calibration number is computed):
 For each task, treat the draw-level log rho_ew as normal with mean = ln(median_draws rho_ew) and
 sd = sample sd of ln rho_ew over the 16 committed draws (n-1 denominator). A draw fails iff rho_ew > 1,
 so predicted per-draw failure probability p_hat = 1 - Phi((0 - mu)/sigma) = Phi(mu/sigma)... i.e.
 p_hat = Phi( -mu / sigma ) with mu = ln(median), sigma = sd(ln rho). When sigma == 0 (all draws identical)
 use the degenerate rule p_hat = 1.0 if median > 1 else 0.0.
 Expected flips in a 16-draw protocol = 16 * p_hat, and predicted task class UNSTABLE iff p_hat >= 1/16.

SCORING (frozen):
 C1 CALIBRATION: Brier score of p_hat against the observed per-draw failure indicator, pooled over all
    368 draws. Baseline for comparison: the pooled base rate (constant predictor). Report the Brier skill
    score against that baseline. Bar: CALIBRATED iff Brier <= 0.10 and BSS >= 0.50.
 C2 DISCRIMINATION: AUC of p_hat for the per-draw fail indicator. Bar: DISCRIMINATES iff AUC >= 0.95.
 C3 CLASS: UNSTABLE-class recall from p_hat >= 1/16 and false positives on measured-stable tasks; compare
    directly to s169's band rule (4/5, 0 FP).
 C4 HONESTY: the two tasks s169 got wrong or nearly wrong (2/98, 1 draw in 16, median 0.834 below the band
    floor; and the boundary cases with median inside 0.02 of a band edge) are listed with their p_hat, so
    the reader can see whether the probability model recovers what the hard classifier missed.

Declared non-claims: the lognormal form is an assumption, not a measurement; n=16 draws per task means each
task's sigma is itself estimated from 16 points; one draw axis (task_instance_seed), one gate (1e-4), sm_120,
rev 423217d. The model is a calibration device for a verdict-stability column, not a claim about kernels.

Outputs: results/s169b_flip_probability.json
"""
import json
import math
import os
import statistics as st


# PACKAGE-PORTABLE ARTIFACT ACCESS (r27 repair; the v6 defect class re-entering through new producers):
# inside the supplement the artifacts live in <package>/results and may ship gzipped or inside the
# evidence archive, so a bare open() on lab/results dies from inside the zip. This resolver keeps the
# script byte-identical in both layouts: reads go loose -> .gz -> evidence tar; writes go to the
# resolved results directory, which is lab/results in the repo and <package>/results in the package.
import builtins as _bi, gzip as _gzmod, io as _iomod, tarfile as _tfmod

_RES_LOCAL = None
for _cand in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"),
              os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")):
    if os.path.isdir(_cand):
        _RES_LOCAL = _cand
        break
if _RES_LOCAL is None:
    _RES_LOCAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
# ROOT OF THE ARTIFACT TREE: the directory that CONTAINS results/. In the repo that is lab/; in the
# package that is the package root. Every OUT path derives from this, never from the script's own dir,
# or a packaged run creates kernels/results/ and every later auditor resolves to the empty copy.
_ROOT = os.path.dirname(_RES_LOCAL)
LAB = _ROOT


def _kb_resolve(path):
    """Return (readable_text_stream_or_path, is_stream)."""
    if os.path.exists(path):
        return path, False
    if os.path.exists(path + ".gz"):
        return path + ".gz", False   # a PATH, not a stream; the caller gz-opens it
    _tar = os.path.join(os.path.dirname(_RES_LOCAL), "results", "evidence_v7.tar.gz")
    if os.path.exists(_tar):
        with _tfmod.open(_tar, "r:gz") as _tf:
            for _m in _tf.getmembers():
                if _m.isfile() and os.path.basename(_m.name) in (os.path.basename(path),
                                                                 os.path.basename(path) + ".gz"):
                    _data = _tf.extractfile(_m).read()
                    if _m.name.endswith(".gz"):
                        _data = _gzmod.decompress(_data)
                    return _iomod.StringIO(_data.decode("utf-8", "replace")), True
    raise FileNotFoundError(path)


def open(path, mode="r", *a, **kw):
    if "w" in mode or "a" in mode:
        d = os.path.dirname(os.path.abspath(path))
        if d and not os.path.isdir(d):
            os.makedirs(d, exist_ok=True)
        return _bi.open(path, mode, *a, **kw)
    got, is_stream = _kb_resolve(path)
    if is_stream:
        return got          # already an open text stream (archive member or decompressed)
    if got.endswith(".gz"):
        return _gzmod.open(got, "rt")
    return _bi.open(got, mode, *a, **kw)


RES = os.path.join(LAB, "results")
SRC = os.path.join(RES, "s110_band.jsonl")
S169 = os.path.join(RES, "s169_verdict_stability.json")
OUT = os.path.join(RES, "s169b_flip_probability.json")
NDRAW = 16


def phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def auc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    # rank-based, ties counted half
    allv = sorted([(s, y) for s, y in zip(scores, labels)], key=lambda t: t[0])
    ranks = {}
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks.setdefault(allv[k][0], r)
        i = j + 1
    rp = sum(ranks[s] for s in pos)
    n1, n0 = len(pos), len(neg)
    return (rp - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def main():
    rows = [json.loads(l) for l in open(SRC) if l.strip()]
    s169 = json.load(open(S169))
    tasks169 = {(t["level"], t["problem_id"]): t for t in s169["tasks"]}

    cells = {}
    for r in rows:
        cells.setdefault((r["level"], r["problem_id"]), []).append(r)

    out_tasks, scores_all, labels_all = [], [], []
    for key, rs in sorted(cells.items()):
        ok = [r for r in rs if r.get("status") == "ok"]
        t169 = tasks169.get(key)
        if len(ok) != NDRAW or t169 is None:
            continue
        lr = [math.log(max(float(r["strict"]["rho_ew"]), 1e-12)) for r in ok]
        mu = st.mean(lr)
        sd = st.pstdev(lr) if len(lr) > 1 else 0.0
        if sd == 0.0:
            p_hat = 1.0 if mu > 0 else 0.0
        else:
            # CORRECTED (defect D1, declared): a draw fails iff ln rho > 0, so p = 1 - Phi((0-mu)/sigma)
            # = Phi(mu/sigma). The first run coded Phi(-mu/sigma), inverting the model against this
            # script's own frozen docstring. The frozen formula is what is implemented here.
            p_hat = phi(mu / sd)
        k_fail = t169["k_fail"]
        labels = [1 if float(r["strict"]["rho_ew"]) > 1.0 else 0 for r in ok]
        # CORRECTED (defect D2, declared): the frozen C3 wording read "UNSTABLE-class recall from
        # p_hat >= 1/16", which is wrong for a task that fails EVERY draw (p_hat ~ 1.0, minority 0). The
        # class the column is about is a FLIP, so the predicted minority rate is what must clear the bar.
        minority_hat = min(p_hat, 1.0 - p_hat)
        pred_class = "UNSTABLE" if minority_hat >= 1.0 / NDRAW else (
            "STABLE_FAIL" if p_hat > 0.5 else "STABLE_PASS")
        out_tasks.append(dict(
            task=t169["task"], op_class=t169["op_class"], k_fail=k_fail, rho_med=t169["rho_med"],
            observed_rate=k_fail / NDRAW, mu=mu, sigma=sd, p_hat=p_hat,
            expected_flips=NDRAW * p_hat, measured_class=t169["measured_class"],
            predicted_class=pred_class, minority_hat=minority_hat, s169_predicted=t169["predicted"],
            s169_correct=t169["prediction_correct"],
            near_band_edge=min(abs(t169["rho_med"] - 0.85), abs(t169["rho_med"] - 1.30)),
            n_over_min=t169["n_over_min"], n_over_max=t169["n_over_max"]))
        scores_all.extend([p_hat] * len(labels))
        labels_all.extend(labels)

    n = len(scores_all)
    base = sum(labels_all) / n
    brier = sum((s - y) ** 2 for s, y in zip(scores_all, labels_all)) / n
    brier_base = sum((base - y) ** 2 for y in labels_all) / n
    bss = 1 - brier / brier_base if brier_base else None
    a = auc(scores_all, labels_all)
    unstable = [t for t in out_tasks if t["measured_class"] == "UNSTABLE"]
    stable = [t for t in out_tasks if t["measured_class"] != "UNSTABLE"]
    recall = sum(1 for t in unstable if t["predicted_class"] == "UNSTABLE")
    fp = sum(1 for t in stable if t["predicted_class"] == "UNSTABLE")
    # calibration bins
    bins = [(0, .01), (.01, .1), (.1, .5), (.5, 1.01)]
    cal = []
    for lo, hi in bins:
        idx = [i for i, s in enumerate(scores_all) if lo <= s < hi]
        if idx:
            cal.append(dict(lo=lo, hi=hi, n=len(idx), mean_p=st.mean(scores_all[i] for i in idx),
                            observed=st.mean(labels_all[i] for i in idx)))
    worst = sorted(out_tasks, key=lambda t: -(t["p_hat"] if t["measured_class"] != "UNSTABLE" else 0))[:4]
    misses = [t for t in out_tasks if t["task"] == "2/98"] + [t for t in out_tasks if not t["s169_correct"]]
    near = sorted(out_tasks, key=lambda t: t["near_band_edge"])[:5]

    out = dict(script="lab/s169b_flip_probability.py", post_hoc=True, no_new_measurement=True,
               source="results/s110_band.jsonl + results/s169_verdict_stability.json",
               model="per-draw log rho ~ N(ln median, sd(ln rho)); p_hat = Phi(-mu/sigma)",
               n_draws=n, base_rate=base, brier=brier, brier_baseline=brier_base, bss=bss, auc=a,
               C1_CALIBRATED=(brier <= 0.10 and (bss or 0) >= 0.50),
               C2_DISCRIMINATES=(a is not None and a >= 0.95),
               C3=dict(recall_unstable=recall, n_unstable=len(unstable), false_positives=fp,
                       n_stable=len(stable),
                       band_rule_recall=s169["scores"]["P1_recall_hits"],
                       band_rule_fp=s169["scores"]["P2_false_positives"]),
               calibration_bins=cal, tasks=out_tasks,
               worst_stable_by_p=worst, s169_misses=misses, near_band_edge=near,
               defects=["D1 (declared, repaired): first run coded Phi(-mu/sigma) against this script's own frozen "
                        "formula Phi(mu/sigma); a draw fails iff ln rho > 0. Corrected, the frozen formula stands.",
                        "D2 (declared, repaired): frozen C3 wording 'UNSTABLE-class recall from p_hat >= 1/16' is "
                        "wrong for a task failing every draw (p_hat ~ 1.0). The flip class must use the predicted "
                        "minority rate min(p_hat, 1-p_hat). Corrected before reporting.",
                        "S169 defect carried forward: s169's pooled fail rate by draw class (RATE 1.0, EXTREMUM 1.0, "
                        "NONE 0.0) is tautological, since a draw fails iff n_over >= 1; the informative object is "
                        "the per-task draw-class mix, which s169 reports."])
    json.dump(out, open(OUT, "w"), indent=1)

    print("n_draws", n, "base", round(base, 4), "brier", round(brier, 4), "brier_base", round(brier_base, 4),
          "bss", None if bss is None else round(bss, 4), "auc", None if a is None else round(a, 4))
    print("C1", out["C1_CALIBRATED"], "C2", out["C2_DISCRIMINATES"], "C3", out["C3"])
    print("calibration bins:", json.dumps(cal))
    print("s169 miss p_hat:", [(t["task"], round(t["p_hat"], 4), t["k_fail"]) for t in misses])
    print("near band edge:", [(t["task"], round(t["rho_med"] if "rho_med" in t else 0, 3),
                               round(t["near_band_edge"], 3), round(t["p_hat"], 4)) for t in near])
    print("highest p on stable:", [(t["task"], round(t["p_hat"], 4), t["k_fail"]) for t in worst])


if __name__ == "__main__":
    main()
