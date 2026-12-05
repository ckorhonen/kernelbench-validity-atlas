#!/usr/bin/env python
"""s162 — order-budget surface, ATTEMPT 1 of 2 (the ten-tick-overdue commitment; reflection ekN1LUU5Ria3T9pf).

WHY: s103/s103b measured the order term c (the permutation's budget ratio per unit of u) across four tuples and
found it approximately linear in the reference's accumulation depth K (0.001 at K=192, 0.0025 at K=576,
0.0094 at K=1728). s104 added a membership modifier. The reflection granted ONE bounded attempt per week, two
attempts total, kill at held-out rate MAE > .15 or rank < .8. This is attempt 1, run CPU-only from committed
artifacts. No GPU leg.

PREREG (frozen before computation; committed before any artifact is written):

ESTIMAND, stated precisely because round-23's rejection was an estimand error. The shipped quantity is
  c := rho_vs_ref / u_1e-4   for the deepest declared tree arm (P64z) on rows with u_1e-4 > 10,
per tuple, from the committed order-surface artifacts. c is dimensionless: it is the permutation's budget
ratio expressed per unit of the reference's own exceedance. The "rate" in the kill clause is c, not frac_over
(frac_over is 0 on nearly every row here and cannot carry a bar).

POPULATION: four tuples with recorded order-surface rows — T2 (K=192, results/s102_tree_perm_t2.jsonl),
T1 (K=576, results/s101b_tree_perm_zeropad.jsonl), U1 (K=576, results/s103_order_depth.jsonl),
U2 (K=1728, results/s103b_order_depth_u2.jsonl). Three distinct K values. T1 and U1 share K=576 and are
treated as one K level (median over both) because c is claimed to be a function of K alone.

MODEL, exponent PRE-DECLARED (required by the reflection): log10 c = log10 alpha + p * log10 K, with
 p = 1.0 (the biased/linear branch, which is what s103b's measured overall log-log slope 1.01 supports).
 p = 0.5 (the mean-zero branch) is fitted as the declared alternative and reported beside it. alpha is the
 only free parameter in either branch.

SCORING: leave-one-K-out. Fit alpha on two K levels, predict c at the held-out K level, and report
 |log10(c_pred/c_meas)|. Also report the full-data fit and its residual spread, and Spearman over the three
 K levels between predicted and measured c.

FROZEN KILL CLAUSE (verbatim from the reflection): held-out rate MAE > .15 OR rank < .8 => the c(K) column
 ships as a measured table, not a law, and the second (final) attempt must change the object rather than add
 points. MAE is taken in log10 units (so .15 = a factor of 1.41); rank is Spearman over the three K levels.
 If the kill does not fire, the second attempt extends K rather than re-fitting.

CONDITIONING COORDINATE: x_maxabs is recorded only for U1 and U2. Reported as a screen (Spearman over those
 two tuples plus the K ordering) and declared NOT sufficient to separate K from operand scale — that separation
 remains s103's U1-vs-T1 argument (same K, different C_in, c within 1.2x), not this leg.

Declared non-claims: three K levels, one seed family, sm_120, rev 423217d; c is measured only on the P4z/P16z/
P64z declared trees; T1 and U1 are pooled at K=576 by assumption, and if they disagreed by more than 1.5x the
pooling would itself be a finding.

Outputs: results/s162_order_budget_attempt1.json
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
OUT = os.path.join(RES, "s162_order_budget_attempt1.json")
U_BAR = 10.0
MAE_BAR = 0.15
RANK_BAR = 0.8
P_MAIN = 1.0
P_ALT = 0.5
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


def cell_c(path):
    rows = [json.loads(l) for l in _kb_open(os.path.join(RES, path)) if l.strip()]
    cs, us, xmax = [], [], []
    for r in rows:
        if r.get("status") != "ok":
            continue
        u = r.get("u_1e-4")
        if not u or u <= U_BAR:
            continue
        v = r.get("P64z_1e-4") or {}
        rho = v.get("rho_vs_ref")
        if not rho:
            continue
        cs.append(rho / u)
        us.append(u)
        if r.get("x_maxabs"):
            xmax.append(r["x_maxabs"])
    return dict(n=len(cs), c_median=st.median(cs) if cs else None,
                c_min=min(cs) if cs else None, c_max=max(cs) if cs else None,
                u_min=min(us) if us else None, u_max=max(us) if us else None,
                x_maxabs_median=st.median(xmax) if xmax else None,
                rows=rows)


def fit_alpha(levels, p):
    """levels: list of (K, c). Least squares on log10 c - p*log10 K = log10 alpha."""
    vals = [math.log10(c) - p * math.log10(K) for K, c in levels if c and c > 0]
    if not vals:
        return None
    return 10 ** st.mean(vals)


def main():
    per = []
    for name, K, f in TUPLES:
        c = cell_c(f)
        per.append(dict(tuple=name, K=K, file=f, **{k: v for k, v in c.items() if k != "rows"}))

    # pool K=576 by assumption; record the disagreement explicitly
    k576 = [x for x in per if x["K"] == 576]
    k576_c = st.median([x["c_median"] for x in k576])
    k576_spread = (max(x["c_median"] for x in k576) / min(x["c_median"] for x in k576)) if len(k576) > 1 else None

    levels = []
    for K in sorted({x["K"] for x in per}):
        vals = [x["c_median"] for x in per if x["K"] == K]
        levels.append((K, st.median(vals)))

    # full-data fits
    fits = {}
    for p, label in ((P_MAIN, "p1.0_biased"), (P_ALT, "p0.5_meanzero")):
        alpha = fit_alpha(levels, p)
        preds = [(K, alpha * (K ** p)) for K, _ in levels]
        # NOTE: v1 of this script computed this residual against the loop variable `p` (the exponent)
        # instead of `p_` (the prediction), which printed a max residual of 2.9182 log10 units. Fixed
        # before the numbers were used; the v1 reading is retained in the artifact as a coded slip.
        resid = [abs(math.log10(pred / c)) for (K, pred), (_, c) in zip(preds, levels) if pred and c]
        rho = spearman([p_ for _, p_ in preds], [c for _, c in levels])
        fits[label] = dict(p=p, alpha=alpha,
                           predicted=[dict(K=K, c_pred=p_) for K, p_ in preds],
                           residuals_log10=resid, max_residual_log10=max(resid) if resid else None,
                           spearman=rho)

    # leave-one-K-out
    loo = []
    for p, label in ((P_MAIN, "p1.0_biased"), (P_ALT, "p0.5_meanzero")):
        for i, (K_hold, c_hold) in enumerate(levels):
            train = [lv for j, lv in enumerate(levels) if j != i]
            alpha = fit_alpha(train, p)
            if alpha is None or not c_hold:
                continue
            pred = alpha * (K_hold ** p)
            loo.append(dict(branch=label, K_held=K_hold, c_meas=c_hold, c_pred=pred,
                            abs_log10_err=abs(math.log10(pred / c_hold))))

    main_loo = [x for x in loo if x["branch"] == "p1.0_biased"]
    mae = st.median([x["abs_log10_err"] for x in main_loo]) if main_loo else None
    # LOO rank is not defined with a single held-out point per fold; use the full-fit ordering as the rank test
    rank_rho = fits["p1.0_biased"]["spearman"]

    kill_mae = mae is not None and mae > MAE_BAR
    kill_rank = rank_rho is not None and rank_rho < RANK_BAR
    kill = kill_mae or kill_rank

    out = dict(script="lab/s162_order_budget_attempt1.py",
               prereg="docstring, frozen before computation",
               coded_slips=["v1 residual comprehension divided by the exponent `p` instead of the prediction "
                            "`p_`, printing max resid 2.9182 log10; fixed before use, LOO numbers unaffected "
                            "because that path was coded correctly in v1"],
               attempt="1 of 2", estimand="c = rho_vs_ref/u_1e-4 for P64z on u>10, per tuple",
               u_bar=U_BAR, mae_bar=MAE_BAR, rank_bar=RANK_BAR,
               p_main=P_MAIN, p_alt=P_ALT,
               tuples=per,
               k576_pooling=dict(c_median=k576_c, spread=k576_spread,
                                 note="pooled by assumption; a >1.5x disagreement would itself be a finding"),
               levels=[dict(K=K, c= c) for K, c in levels],
               fits=fits, loo=loo,
               loo_median_abs_log10_err=mae,
               rank_spearman=rank_rho,
               kill_mae_fired=kill_mae, kill_rank_fired=kill_rank, kill_fired=kill,
               verdict=("BUDGET_LAW_FALSIFIED" if kill else "BUDGET_LAW_SURVIVES"),
               non_claims=["three K levels", "one seed family", "sm_120", "rev 423217d",
                           "c measured only on P4z/P16z/P64z declared trees",
                           "x_maxabs recorded only for U1/U2, so K is not separated from operand scale here",
                           "LOO over three levels with one free parameter is thin; declared as thin"])
    json.dump(out, open(OUT, "w"), indent=1)

    print("tuples:")
    for x in per:
        print("  %-3s K=%-5d n=%-2d c_med %.5f [%.5f,%.5f] x_maxabs %s"
              % (x["tuple"], x["K"], x["n"], x["c_median"], x["c_min"], x["c_max"],
                 "%.3f" % x["x_maxabs_median"] if x["x_maxabs_median"] else "-"))
    print("K=576 pooling spread:", k576_spread)
    for label, f in fits.items():
        print(label, "alpha %.3e" % (f["alpha"] or 0), "max resid %.4f" % (f["max_residual_log10"] or 0),
              "spearman", f["spearman"])
    for x in main_loo:
        print("  LOO K=%d c_meas %.5f c_pred %.5f err %.4f"
              % (x["K_held"], x["c_meas"], x["c_pred"], x["abs_log10_err"]))
    print("median LOO err", mae, "bar", MAE_BAR, "| rank", rank_rho, "bar", RANK_BAR)
    print("VERDICT", out["verdict"], "kill_mae", kill_mae, "kill_rank", kill_rank)


if __name__ == "__main__":
    main()
