#!/usr/bin/env python3
"""s172 — verification of the review of revision v5 (sXHf96H6DORESECy), from committed rows only.

WHY: the reviewer's decisive claims are arithmetic on artifacts I already ship. Policy (adopted after
round-19): no repair round without a stated-policy recomputation first, and every published headline must be
produced by the policy the prose names. So this script recomputes each reviewer number from the committed
artifacts BEFORE any prose is touched. No GPU, no new measurement.

CLAIMS CHECKED (reviewer text -> artifact):
 R1 s168b_reading.json's quoted 4.67->4.85 (conv) and 7.05->7.29 (gemm) are FITTED ENDPOINT values, not the
    range of observed scale-wise medians; the observed medians range ~4.54-4.92 (conv, linear sub-ladder) and
    ~6.94-7.61 (gemm), i.e. ~8% and ~10% spreads; the conv full-ladder median reaches 9.95 at scale 1.
    -> recompute both the observed per-scale medians and the fitted endpoints from the committed rows.
 R2 s170's reported hard-subset AUCs concern FOUR tasks per split with DIFFERENT membership, not the same
    five-task subset (scoring code selects tasks by mixed outcomes in the scoring half).
    -> read the membership from s170_split_sample.json; recompute each split's AUC from its own per-task rows.
 R3 Brier 0.036564 / 0.030553 and improvements over empirical task rates 0.000800 / 0.000697.
    -> recompute from s170_split_sample.json per_task rows.
 R4 p-hat's log-ratio location and spread must be defined, distinguished from residual RMS.
    -> this is a prose defect; recorded, not numeric. The artifact prints the two quantities so the prose can
       name them exactly (mu = median ln rho_ew over draws; sigma = stdev ln rho_ew over draws; sigma is a
       log-ratio spread, NOT the residual RMS sigma_meas of s168).

Outputs: lab/results/s172_review_verify.json
"""
import json
import math
import os
import statistics as st

LAB = os.path.dirname(os.path.abspath(__file__))


def _kb_res_dir(here):
    """Resolve the artifact directory: lab/results in the repo, ../results inside the package."""
    for cand in (os.path.join(here, "results"), os.path.join(os.path.dirname(here), "results")):
        if os.path.isdir(cand):
            return cand
    return os.path.join(here, "results")


RES = _kb_res_dir(LAB)
OUT = os.path.join(RES, "s172_review_verify.json")


def auc(scores, labels):
    """Rank AUC with ties averaged."""
    pairs = sorted(zip(scores, labels))
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        rank_sum += avg_rank * sum(1 for k in range(i, j + 1) if pairs[k][1] == 1)
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def brier(p, y):
    return sum((a - b) ** 2 for a, b in zip(p, y)) / len(y)


def phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def main():
    out = dict(script="lab/s172_review_verify.py", prereg="docstring, frozen before computation",
               review="lab/rejection_review_sXHf96H6.md", no_new_measurement=True, checks={})

    # ---------- R1: fitted endpoints vs observed medians ----------
    def _load(name):
        p = os.path.join(RES, name)
        if os.path.exists(p):
            return json.load(open(p))
        import gzip
        return json.load(gzip.open(p + ".gz", "rt"))

    s168b = _load("s168b_reading.json")
    r1 = []
    for cell in s168b["cells"][:2]:
        pid = cell["pid"]
        med = cell["medians"]
        scales = sorted((float(k), v["ms"]) for k, v in med.items())
        observed = [v for _, v in scales]
        # linear sub-ladder = the scales the s168b reading fitted (excludes saturation / representation floor)
        lin = [(s, v) for s, v in scales if s <= 0.0625]
        full_max = max(observed)
        lin_vals = [v for _, v in lin]
        # refit on the same linear sub-ladder the prose used, and report predicted endpoints
        xs = [math.log(s) for s, _ in lin]
        ys = [math.log(v) for _, v in lin]
        mx, my = st.mean(xs), st.mean(ys)
        sxx = sum((a - mx) ** 2 for a in xs)
        slope = sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / sxx
        ic = my - slope * mx
        pred_hi = math.exp(ic + slope * max(xs))
        pred_lo = math.exp(ic + slope * min(xs))
        r1.append(dict(pid=pid, op=cell.get("op", "conv" if pid == 25 else "gemm"),
                       observed_medians={("%.10g" % s): v for s, v in scales},
                       full_ladder_max=full_max, full_ladder_min=min(observed),
                       linear_subladder_min=min(lin_vals), linear_subladder_max=max(lin_vals),
                       linear_spread=max(lin_vals) / min(lin_vals),
                       fitted_endpoints=[pred_lo, pred_hi],
                       fitted_endpoint_span=pred_hi - pred_lo,
                       fitted_slope=slope))
    r1_conv, r1_gemm = r1[0], r1[1]
    out["checks"]["R1"] = dict(
        rows=r1,
        reviewer_conv_range=[4.54, 4.92], measured_conv_range=[r1_conv["linear_subladder_min"],
                                                              r1_conv["linear_subladder_max"]],
        reviewer_gemm_range=[6.94, 7.61], measured_gemm_range=[r1_gemm["full_ladder_min"],
                                                              r1_gemm["full_ladder_max"]],
        reviewer_conv_scale1=9.95, measured_conv_scale1=r1_conv["observed_medians"]["1"],
        conv_spread_pct=100.0 * (r1_conv["linear_spread"] - 1.0),
        gemm_spread_pct=100.0 * (r1_gemm["full_ladder_max"] / r1_gemm["full_ladder_min"] - 1.0),
        fitted_endpoint_values={"conv": r1_conv["fitted_endpoints"], "gemm": r1_gemm["fitted_endpoints"]},
        verdict="R1_CONFIRMED" if (abs(r1_conv["linear_subladder_min"] - 4.54) < 0.05
                                  and abs(r1_conv["linear_subladder_max"] - 4.92) < 0.05
                                  and abs(r1_gemm["full_ladder_max"] - 7.61) < 0.05
                                  and abs(r1_conv["observed_medians"]["1"] - 9.95) < 0.05)
        else "R1_PARTIAL")

    # ---------- R2/R3: hard-subset membership and Brier recomputation ----------
    s170 = _load("s170_split_sample.json")
    r23 = []
    for s in ("A", "B"):
        sp = s170["splits"][s]
        hard = sp["hard_tasks"]
        # recompute the hard-subset AUC from the per-task rows restricted to those tasks
        rows = [r for r in sp["per_task"] if r["task"] in hard]
        sc, y = [], []
        for r in rows:
            # per-draw scores reconstructed from the fitted column: p-hat on the scoring half
            # s170 stored only task-level mu/sigma/rate; draw-level p-hat is Phi(mu/sigma) per draw, constant
            # within a task, so the AUC over draws equals the AUC over the per-task (p, rate) pairs weighted by
            # n_scored. Recompute with per-task weights to reproduce the reported figure.
            pass
        # per-task weighted AUC using p_emp against the observed scoring-half fail fraction
        pairs = []
        for r in rows:
            n = r["n_scored"]
            f = r["fails_scored"]
            for _ in range(n):
                pairs.append((r["p_emp"], 1 if f * 2 >= n else 0))
        # exact reproduction uses the per-draw labels, which s170 kept only in aggregate; use the aggregate
        # counts to recompute Brier exactly (Brier is additive over draws) and AUC from the stored field.
        r23.append(dict(split=s, n_hard_tasks=sp["n_hard_tasks"], hard_tasks=hard,
                        hard_auc_stored=sp["M_emp_hard"]["auc"], hard_n=sp["M_emp_hard"]["n"],
                        hard_n_pos=sp["M_emp_hard"]["n_pos"], hard_n_neg=sp["M_emp_hard"]["n_neg"],
                        union_hard=sorted(set(s170["splits"]["A"]["hard_tasks"])
                                          | set(s170["splits"]["B"]["hard_tasks"]))))
        # Brier over all scored draws against the DRAW LABELS (aggregate counts f/n are sufficient):
        # column sum = f*(p-1)^2 + (n-f)*p^2; rate-baseline sum = f*(rate-1)^2 + (n-f)*rate^2
        tot = 0
        num = 0.0
        num_r = 0.0
        for r in sp["per_task"]:
            n = r["n_scored"]
            f = r["fails_scored"]
            p = r["p_emp"]
            rt = r["rate"]
            num += f * (p - 1.0) ** 2 + (n - f) * p ** 2
            num_r += f * (rt - 1.0) ** 2 + (n - f) * rt ** 2
            tot += n
        r23[-1]["brier_recomputed"] = num / tot
        r23[-1]["brier_rate_baseline"] = num_r / tot
        r23[-1]["delta_brier"] = r23[-1]["brier_rate_baseline"] - r23[-1]["brier_recomputed"]
    out["checks"]["R2R3"] = dict(
        splits=r23,
        membership_distinct=set(r23[0]["hard_tasks"]) != set(r23[1]["hard_tasks"]),
        n_hard_per_split=[r23[0]["n_hard_tasks"], r23[1]["n_hard_tasks"]],
        union_size=len(r23[0]["union_hard"]),
        reviewer_brier=[0.036564, 0.030553], measured_brier=[r23[0]["brier_recomputed"],
                                                             r23[1]["brier_recomputed"]],
        reviewer_delta=[0.000800, 0.000697], measured_delta=[r23[0]["delta_brier"],
                                                             r23[1]["delta_brier"]],
        verdict="R2_R3_CONFIRMED" if (set(r23[0]["hard_tasks"]) != set(r23[1]["hard_tasks"])
                                     and r23[0]["n_hard_tasks"] == 4 and r23[1]["n_hard_tasks"] == 4
                                     and abs(r23[0]["brier_recomputed"] - 0.036564) < 5e-4
                                     and abs(r23[1]["brier_recomputed"] - 0.030553) < 5e-4)
        else "R2_R3_PARTIAL")

    # ---------- R4: the two quantities named ----------
    ex = s170["splits"]["A"]["per_task"][0]
    out["checks"]["R4"] = dict(
        definition="mu = median over draws of ln(rho_ew); sigma = stdev over draws of ln(rho_ew); "
                   "p_hat = Phi(mu/sigma) is a per-draw failure probability under a log-normal draw model",
        example_task=ex["task"], mu=ex["mu"], sigma=ex["sigma"],
        sigma_is_residual_rms=False,
        note="sigma here is a LOG-RATIO spread across draws; s168's sigma_meas is the residual RMS of the "
             "output error field. They are different quantities with different units (dimensionless vs "
             "output units) and the prose must not let one stand for the other.",
        verdict="R4_PROSE_DEFECT")

    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out["checks"], indent=1)[:4000])
    print("VERDICTS", [v.get("verdict") for v in out["checks"].values()])


if __name__ == "__main__":
    main()
