#!/usr/bin/env python
"""s163 — order-budget surface, ATTEMPT 2 of 2 (FINAL). Changes the object: u enters as a measured
coordinate, not as a filter.

WHY. s162 (attempt 1) reported c = rho_vs_ref/u_1e-4 for the P64z arm with "u>10" as an inclusion
threshold and took the median over included rows, then fit log10 c = log10 alpha + p log10 K with p
pre-declared 1.0 and returned BUDGET_LAW_SURVIVES (LOO median 0.0598, rank 1.0). Attempt 2 is the last
granted attempt and by the reflection's rule it must EXTEND the object rather than re-fit it.

THE DEFECT THIS LEG TESTS. c is not constant inside a tuple: the committed rows show c falling
monotonically as the scale factor g (and therefore u) rises. Because each tuple's grid differs, the set of
rows passing "u>10" is a different u window per tuple (T2 g>=1, T1 g>=1, U1 g>=2, U2 g>=1), so the
attempt-1 medians may be comparing tuples at different positions along a shared u-dependence rather than
measuring a K-dependence. The size of that confound is the size of the within-tuple u-span, which the raw
rows put at roughly 3x -- comparable to the ~7x span attempt 1 attributed to K.

DECLARED PEEK (honesty clause). Before freezing this file I printed the per-row (g, u, c) table for the
four committed artifacts to confirm c varies within tuple. No threshold or branch below was set from that
print; every bar is inherited from the reflection grant (MAE>.15, rank<.8) or set from theory (1.5x, the
same factor s162 used for its pooling clause).

ESTIMAND. c(u, K) := rho_vs_ref/u_1e-4 for the P64z declared tree arm, measured at a matched u. Matched-u
values are obtained by a per-tuple log-log linear fit of log10 c on log10 u over that tuple's committed
rows with u_1e-4 >= 11 (the overlap region common to all four tuples), then evaluating the fit at the
matched grid. This is interpolation inside the measured range, not extrapolation: the grid is
u in {20, 50, 150, 400}, all inside every tuple's observed u range (min observed u >= 11.5, max observed
u >= 680 for T1 and >= 739 for U2).

MODELS (all fitted on the same matched-u table; 4 tuples x 4 u points = 16 cells):
 M0 (attempt-1 form): log10 c = a + p*log10 K, p fixed at 1.0. This is exactly attempt 1's law, evaluated
    on matched u so the comparison is like-for-like.
 M1 (u only):        log10 c = a + q*log10 u.
 M2 (u and K):       log10 c = a + q*log10 u + p*log10 K, both free.
 M3 (u and K, p=1):  log10 c = a + q*log10 u + 1.0*log10 K.

SCORING. Leave-one-tuple-out for each model: fit on three tuples, predict the held-out tuple's four u
points, report median |log10(pred/meas)| and Spearman between predicted and measured across the held-out
points. Report full-fit residuals for each model too.

FROZEN KILL / BRANCH CLAUSES (all evaluated mechanically, printed with the numbers):
 K1 U_DEPENDENCE_REAL: the within-tuple log-log slope q on u is negative with |q| >= 0.10 on >= 3 of 4
    tuples. If it fires, attempt 1's median-over-u-window estimand is confounded and the c(K) column must
    carry u.
 K2 K_SURVIVES_MATCHED_U: at the matched u grid, c is ordered by K with the pooled ratio between the
    K=1728 and K=192 levels >= 1.5x at every u point. If it fails, the K ordering was a u-window artifact
    and the law does not survive at matched u.
 K3 MODEL_SELECTION: M2/M3 beat M0 on held-out median error by >= 0.10 log10 units. If it fires, u is a
    required coordinate of the column. If M1 alone beats M0 by >= 0.10 and M2 adds < 0.05, the column is
    c(u) and K is not identified by these four tuples.
 K4 (reflection grant, verbatim): held-out median error > .15 log10 OR rank < .8 for the BEST model => the
    surface ships as a measured table, not a law.

INSTRUMENT DEBT DECLARED. s103/s103b record x_maxabs, but the recorded values track maxabs_out to 3
significant figures (U1 0.1707 vs 0.171, U2 0.3282 vs 0.328), so x_maxabs as shipped is the OUTPUT max,
not an operand max. It therefore does NOT separate K from operand scale; that separation remains s103's
U1-vs-T1 argument (same K=576, different C_in, c within 1.2x). This leg separates K from u instead, which
is a different confound and one the committed rows can actually support.

NON-CLAIMS. Four tuples, one seed family, sm_120, rev 423217d; c measured only on the P4z/P16z/P64z
declared trees; interpolation assumes log-log linearity inside each tuple's measured u range (checked by
the fit residuals, reported); K and u are collinear by construction inside a tuple (g moves both), which is
why the identification comes from the cross-tuple matched-u design and not from within-tuple regression.

Outputs: results/s163_order_budget_attempt2.json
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
HERE = _ROOT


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




def _kb_res_dir(here):
    for cand in (os.path.join(here, "results"), os.path.join(os.path.dirname(here), "results")):
        if os.path.isdir(cand):
            return cand
    return os.path.join(here, "results")


def _kb_open(path):
    if os.path.exists(path):
        return open(path)
    if os.path.exists(path + ".gz"):
        import gzip as _gz
        return _gz.open(path + ".gz", "rt")
    raise FileNotFoundError(path)


RES = _kb_res_dir(HERE)
OUT = os.path.join(RES, "s163_order_budget_attempt2.json")
U_FLOOR = 11.0
MATCH_GRID = [20.0, 50.0, 150.0, 400.0]
MAE_BAR = 0.15
RANK_BAR = 0.8
Q_BAR = 0.10
K_RATIO_BAR = 1.5
MODEL_GAIN_BAR = 0.10
TUPLES = [
    ("T2", 192, "s102_tree_perm_t2.jsonl"),
    ("T1", 576, "s101b_tree_perm_zeropad.jsonl"),
    ("U1", 576, "s103_order_depth.jsonl"),
    ("U2", 1728, "s103b_order_depth_u2.jsonl"),
]


def rank(a):
    order = sorted(range(len(a)), key=lambda i: a[i])
    r = [0.0] * len(a)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and a[order[j + 1]] == a[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(x, y):
    if len(x) < 3:
        return None
    rx, ry = rank(x), rank(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def ols(rows, cols):
    """rows: list of dicts with 'y' and the named cols. Returns coefficients via normal equations (small)."""
    n = len(rows)
    k = len(cols) + 1
    A = [[1.0] + [r[c] for c in cols] for r in rows]
    y = [r["y"] for r in rows]
    # normal equations
    AtA = [[sum(A[i][a] * A[i][b] for i in range(n)) for b in range(k)] for a in range(k)]
    Aty = [sum(A[i][a] * y[i] for i in range(n)) for a in range(k)]
    # gaussian elimination
    M = [row[:] + [Aty[i]] for i, row in enumerate(AtA)]
    for c in range(k):
        piv = max(range(c, k), key=lambda r_: abs(M[r_][c]))
        if abs(M[piv][c]) < 1e-12:
            return None
        M[c], M[piv] = M[piv], M[c]
        pv = M[c][c]
        M[c] = [v / pv for v in M[c]]
        for r_ in range(k):
            if r_ != c and M[r_][c] != 0.0:
                f = M[r_][c]
                M[r_] = [M[r_][b] - f * M[c][b] for b in range(k + 1)]
    return [M[i][k] for i in range(k)]


def predict(coef, cols, vals):
    return coef[0] + sum(coef[i + 1] * vals[c] for i, c in enumerate(cols))


def tuple_rows(path):
    rows = [json.loads(l) for l in _kb_open(os.path.join(RES, path)) if l.strip()]
    out = []
    for r in rows:
        if r.get("status") != "ok":
            continue
        u = r.get("u_1e-4")
        v = r.get("P64z_1e-4") or {}
        rho = v.get("rho_vs_ref")
        if not u or not rho or u <= 0:
            continue
        out.append(dict(g=r.get("g"), u=u, rho=rho, c=rho / u,
                        x_maxabs=r.get("x_maxabs"), maxabs_out=r.get("maxabs_out"),
                        n_elems=r.get("n_elems")))
    return out


def fit_u(rows, u_floor):
    """log10 c = a + q log10 u over rows with u >= u_floor."""
    pts = [dict(y=math.log10(r["c"]), lu=math.log10(r["u"])) for r in rows if r["u"] >= u_floor and r["c"] > 0]
    if len(pts) < 3:
        return None, pts
    coef = ols(pts, ["lu"])
    if coef is None:
        return None, pts
    resid = [abs(p["y"] - predict(coef, ["lu"], p)) for p in pts]
    return dict(a=coef[0], q=coef[1], n=len(pts), max_resid_log10=max(resid),
                resid_log10=resid), pts


def main():
    per = {}
    for name, K, f in TUPLES:
        per[name] = dict(K=K, file=f, rows=tuple_rows(f))
        per[name]["n_rows"] = len(per[name]["rows"])

    # per-tuple u fits
    fits_u = {}
    for name, d in per.items():
        fit, pts = fit_u(d["rows"], U_FLOOR)
        fits_u[name] = fit
        d["u_fit"] = fit
        d["u_observed"] = dict(min=min(r["u"] for r in d["rows"]), max=max(r["u"] for r in d["rows"]))
        d["c_observed"] = dict(min=min(r["c"] for r in d["rows"]), max=max(r["c"] for r in d["rows"]))
        d["x_maxabs_matches_out"] = all(
            (r["x_maxabs"] is None) or abs(r["x_maxabs"] - r["maxabs_out"]) / max(abs(r["maxabs_out"]), 1e-30) < 5e-3
            for r in d["rows"])

    # K1: within-tuple u dependence
    k1_rows = []
    for name, d in per.items():
        f = d["u_fit"]
        k1_rows.append(dict(tuple=name, K=d["K"], q=(f["q"] if f else None),
                            max_resid=(f["max_resid_log10"] if f else None),
                            n=(f["n"] if f else 0)))
    k1_neg = [x for x in k1_rows if x["q"] is not None and x["q"] <= -Q_BAR]
    k1_fired = len(k1_neg) >= 3

    # matched-u table by interpolation
    cells = []
    for name, d in per.items():
        f = d["u_fit"]
        if not f:
            continue
        for u in MATCH_GRID:
            if not (d["u_observed"]["min"] <= u <= d["u_observed"]["max"]):
                continue
            lu = math.log10(u)
            lc = f["a"] + f["q"] * lu
            cells.append(dict(tuple=name, K=d["K"], u=u, c_interp=10 ** lc,
                              in_range=True))
    extrapolated = []
    for name, d in per.items():
        f = d["u_fit"]
        if not f:
            continue
        for u in MATCH_GRID:
            if not (d["u_observed"]["min"] <= u <= d["u_observed"]["max"]):
                extrapolated.append(dict(tuple=name, K=d["K"], u=u,
                                         reason="outside [%.2f,%.2f]" % (d["u_observed"]["min"], d["u_observed"]["max"])))

    # attempt-1 estimand recomputed at matched u vs its own window median
    attempt1 = {}
    for name, d in per.items():
        win = [r for r in d["rows"] if r["u"] > 10.0]
        attempt1[name] = dict(K=d["K"], c_median_u_gt10=st.median([r["c"] for r in win]) if win else None,
                              n=len(win), u_min=min(r["u"] for r in win) if win else None,
                              u_max=max(r["u"] for r in win) if win else None,
                              c_at_matched_u={str(u): next((c["c_interp"] for c in cells
                                                            if c["tuple"] == name and c["u"] == u), None)
                                              for u in MATCH_GRID})

    # K2: K ordering at matched u
    k2 = []
    for u in MATCH_GRID:
        vals = {c["K"]: c["c_interp"] for c in cells if c["u"] == u}
        if 1728 in vals and 192 in vals:
            k2.append(dict(u=u, c_K1728=vals[1728], c_K192=vals[192],
                           ratio=vals[1728] / vals[192], ordered=vals[1728] > vals[192]))
        else:
            k2.append(dict(u=u, note="K level missing at this u", vals=vals))
    k2_valid = [x for x in k2 if "ratio" in x]
    k2_fired = bool(k2_valid) and all(x["ratio"] >= K_RATIO_BAR and x["ordered"] for x in k2_valid)

    # models on matched-u cells
    model_defs = {
        "M0_K_only_p1": dict(cols=["lK"], fixed_p=1.0),
        "M1_u_only": dict(cols=["lu"], fixed_p=None),
        "M2_u_and_K": dict(cols=["lu", "lK"], fixed_p=None),
        "M3_u_and_K_p1": dict(cols=["lu"], fixed_p=1.0),
    }

    def build(rows, cols, fixed_p):
        out = []
        for r in rows:
            y = math.log10(r["c_interp"])
            if fixed_p is not None:
                y -= fixed_p * math.log10(r["K"])
            out.append(dict(y=y, lu=math.log10(r["u"]), lK=math.log10(r["K"]),
                            tuple=r["tuple"], u=r["u"], K=r["K"], c=r["c_interp"]))
        return out

    results = {}
    for label, spec in model_defs.items():
        cols = spec["cols"]
        fixed_p = spec["fixed_p"]
        # full fit
        data = build(cells, cols, fixed_p)
        coef = ols(data, cols) if len(data) > len(cols) + 1 else None
        full = None
        if coef:
            resid = []
            for d in data:
                pred_y = predict(coef, cols, d)
                pred_c = 10 ** (pred_y + (fixed_p or 0.0) * math.log10(d["K"]))
                resid.append(abs(math.log10(pred_c / d["c"])))
            full = dict(coef=coef, max_resid_log10=max(resid), median_resid_log10=st.median(resid),
                        p_effective=fixed_p)
        # leave-one-tuple-out
        loo = []
        for hold in sorted({c["tuple"] for c in cells}):
            train = [c for c in cells if c["tuple"] != hold]
            test = [c for c in cells if c["tuple"] == hold]
            if not train or not test:
                continue
            dtr = build(train, cols, fixed_p)
            if len(dtr) <= len(cols) + 1:
                continue
            cf = ols(dtr, cols)
            if cf is None:
                continue
            errs, preds, meas = [], [], []
            for t in test:
                d = build([t], cols, fixed_p)[0]
                pred_y = predict(cf, cols, d)
                pred_c = 10 ** (pred_y + (fixed_p or 0.0) * math.log10(d["K"]))
                errs.append(abs(math.log10(pred_c / d["c"])))
                preds.append(pred_c)
                meas.append(d["c"])
            loo.append(dict(holdout=hold, K=test[0]["K"], errors_log10=errs,
                            median_error=st.median(errs), preds=preds, meas=meas,
                            spearman=spearman(preds, meas)))
        _ranks = [x["spearman"] for x in loo if x["spearman"] is not None]
        results[label] = dict(cols=cols, fixed_p=fixed_p, full=full, loo=loo,
                              loo_median_error=st.median([e for x in loo for e in x["errors_log10"]]) if loo else None,
                              loo_rank=st.median(_ranks) if _ranks else None,
                              rank_undefined_note=("rank undefined: within a held-out tuple this model predicts a "
                                                   "constant, so there is no ordering to score") if not _ranks else None)

    best = min((v["loo_median_error"], k) for k, v in results.items() if v["loo_median_error"] is not None)
    best_label, best_err = best[1], best[0]
    m0_err = results["M0_K_only_p1"]["loo_median_error"]
    k3_fired = m0_err is not None and (m0_err - best_err) >= MODEL_GAIN_BAR
    m1_err = results["M1_u_only"]["loo_median_error"]
    m2_err = results["M2_u_and_K"]["loo_median_error"]
    k3_sub = dict(m1_beats_m0=(m0_err - m1_err) if (m0_err is not None and m1_err is not None) else None,
                  m2_gain_over_m1=(m1_err - m2_err) if (m1_err is not None and m2_err is not None) else None)
    u_alone = (k3_sub["m1_beats_m0"] is not None and k3_sub["m1_beats_m0"] >= MODEL_GAIN_BAR
               and k3_sub["m2_gain_over_m1"] is not None and k3_sub["m2_gain_over_m1"] < 0.05)

    best_rank = results[best_label]["loo_rank"]
    k4_fired = (best_err > MAE_BAR) or (best_rank is not None and best_rank < RANK_BAR)

    verdict_bits = []
    verdict_bits.append("U_DEPENDENCE_REAL" if k1_fired else "U_DEPENDENCE_WEAK")
    verdict_bits.append("K_SURVIVES_MATCHED_U" if k2_fired else "K_NOT_IDENTIFIED_AT_MATCHED_U")
    if k3_fired:
        verdict_bits.append("U_REQUIRED_COORDINATE")
    if u_alone:
        verdict_bits.append("COLUMN_IS_C_U_ONLY")
    verdict_bits.append("TABLE_NOT_LAW" if k4_fired else "LAW_SURVIVES_FINAL")
    verdict = "+".join(verdict_bits)

    out = dict(
        script="lab/s163_order_budget_attempt2.py",
        prereg="docstring, frozen before computation (declared peek on the raw per-row c table before freezing; no bar set from it)",
        attempt="2 of 2 (final)",
        estimand="c(u,K) = rho_vs_ref/u_1e-4 for P64z at a matched u, interpolated inside each tuple's measured u range",
        u_floor=U_FLOOR, match_grid=MATCH_GRID,
        bars=dict(mae=MAE_BAR, rank=RANK_BAR, q=Q_BAR, k_ratio=K_RATIO_BAR, model_gain=MODEL_GAIN_BAR),
        tuples={k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in per.items()},
        k1=dict(fired=k1_fired, rows=k1_rows, n_negative=len(k1_neg)),
        matched_u_cells=cells, excluded_extrapolation=extrapolated,
        attempt1_recomputed=attempt1,
        k2=dict(fired=k2_fired, rows=k2),
        models=results, best_model=best_label, best_loo_median_error=best_err,
        k3=dict(fired=k3_fired, detail=k3_sub, u_alone_branch=u_alone),
        k4=dict(fired=k4_fired, best_err=best_err, best_rank=best_rank),
        verdict=verdict,
        instrument_debt="x_maxabs as recorded tracks maxabs_out to 3 s.f., so it is an output max, not an operand max; K is separated from u here, not from operand scale",
        non_claims=["four tuples", "one seed family", "sm_120", "rev 423217d",
                    "c measured only on P4z/P16z/P64z declared trees",
                    "log-log linearity inside each tuple's measured u range assumed for interpolation (fit residuals reported)",
                    "K and u are collinear within a tuple; identification comes from the cross-tuple matched-u design"],
    )
    json.dump(out, open(OUT, "w"), indent=1)

    print("per-tuple u fits (log10 c = a + q log10 u, u>=%.0f):" % U_FLOOR)
    for x in k1_rows:
        print("  %-3s K=%-5d n=%-2d q=%s max_resid=%s" % (
            x["tuple"], x["K"], x["n"],
            ("%.3f" % x["q"]) if x["q"] is not None else "-",
            ("%.4f" % x["max_resid"]) if x["max_resid"] is not None else "-"))
    print("K1 fired:", k1_fired, "| negative tuples:", len(k1_neg), "bar q<=%.2f on >=3" % Q_BAR)
    print("\nattempt-1 estimand (median c over u>10) vs interpolated at matched u:")
    for name in ("T2", "T1", "U1", "U2"):
        a = attempt1[name]
        print("  %-3s K=%-5d c_med(u>10)=%-9s n=%-2d window=[%.1f,%.0f]  at u=20/50/150/400: %s" % (
            name, a["K"], ("%.5f" % a["c_median_u_gt10"]) if a["c_median_u_gt10"] else "-", a["n"],
            a["u_min"] or 0, a["u_max"] or 0,
            "/".join(("%.5f" % a["c_at_matched_u"][str(u)]) if a["c_at_matched_u"][str(u)] else "-" for u in MATCH_GRID)))
    print("\nK2 (K ordering at matched u):")
    for x in k2:
        if "ratio" in x:
            print("  u=%-5.0f c_K1728=%.5f c_K192=%.5f ratio=%.2f ordered=%s" % (x["u"], x["c_K1728"], x["c_K192"], x["ratio"], x["ordered"]))
        else:
            print("  u=%-5.0f %s" % (x["u"], x["note"]))
    print("K2 fired:", k2_fired)
    print("\nmodels (leave-one-tuple-out):")
    for label, v in results.items():
        print("  %-14s loo_median_err=%s loo_rank=%s full_max_resid=%s" % (
            label,
            ("%.4f" % v["loo_median_error"]) if v["loo_median_error"] is not None else "-",
            ("%.3f" % v["loo_rank"]) if v["loo_rank"] is not None else "-",
            ("%.4f" % v["full"]["max_resid_log10"]) if v["full"] else "-"))
    print("best:", best_label, "err", best_err, "| M0 err", m0_err)
    print("K3 fired:", k3_fired, k3_sub, "u_alone:", u_alone)
    print("K4 fired:", k4_fired)
    print("VERDICT", verdict)


if __name__ == "__main__":
    main()
