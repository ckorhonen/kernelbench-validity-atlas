#!/usr/bin/env python
"""s163b — DECLARED POST-HOC leg of s163 (same committed rows, no new measurement, no threshold changed).

WHY. s163's frozen clauses returned U_DEPENDENCE_WEAK + K_SURVIVES_MATCHED_U + LAW_SURVIVES_FINAL, and two
numbers in that output are worth stating explicitly rather than leaving inside a model coefficient table:
(1) the matched-u K=1728/K=192 ratio is 6.0 with a 1.7% spread across a 20x u range, which implies an
effective exponent log(6.0)/log(9.0) = 0.815 rather than the pre-declared p=1.0; (2) the within-window u
modifier is ~1.3x over u 20..400, far smaller than the ~3x this prereg's prose predicted, and the reason is
that the 3x figure came from rows with u<11 where c is higher.

s163's prereg also asserted that attempt 1's medians compared tuples at different positions along a shared
u-dependence. That claim is testable from the same table and is tested here: if the u-position of each
tuple's window median explains the attempt-1 ordering, then the attempt-1 K ratios should differ from the
matched-u ratios by the u-modifier. They do not — the matched-u ratio is 6.0 and the attempt-1 pooled ratio
(U2 .00849 / T2 .00121) is 7.0, i.e. attempt 1 over-stated the K span by 17%, not by a factor of 3.

DECLARED POST-HOC: this leg is declared after s163's numbers were read and before this file's artifact is
written. It adds no row, no threshold and no new GPU call. Every quantity below is arithmetic on
results/s163_order_budget_attempt2.json.

Outputs: results/s163b_attempt2_reading.json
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


RES = _kb_res_dir(HERE)
SRC = os.path.join(RES, "s163_order_budget_attempt2.json")
OUT = os.path.join(RES, "s163b_attempt2_reading.json")

K_HI, K_LO = 1728, 192


def main():
    d = json.load(open(SRC))
    cells = d["matched_u_cells"]
    k2 = [x for x in d["k2"]["rows"] if "ratio" in x]

    ratios = [x["ratio"] for x in k2]
    implied_p = [math.log10(r) / math.log10(K_HI / K_LO) for r in ratios]

    # within-window u modifier per tuple, from the interpolated matched-u table
    mod = {}
    for name in sorted({c["tuple"] for c in cells}):
        cs = sorted([c for c in cells if c["tuple"] == name], key=lambda x: x["u"])
        if len(cs) >= 2:
            mod[name] = dict(u_lo=cs[0]["u"], u_hi=cs[-1]["u"],
                             c_lo=cs[0]["c_interp"], c_hi=cs[-1]["c_interp"],
                             decline=cs[0]["c_interp"] / cs[-1]["c_interp"])

    # same-K cross-tuple agreement (T1 vs U1 at K=576), the s103 claim that C_in does not carry
    same_k = {}
    for u in sorted({c["u"] for c in cells}):
        t1 = next((c["c_interp"] for c in cells if c["tuple"] == "T1" and c["u"] == u), None)
        u1 = next((c["c_interp"] for c in cells if c["tuple"] == "U1" and c["u"] == u), None)
        if t1 and u1:
            same_k[str(u)] = dict(T1=t1, U1=u1, ratio=t1 / u1)

    # attempt-1 pooled ratio vs matched-u ratio
    a1 = d["attempt1_recomputed"]
    a1_ratio = a1["U2"]["c_median_u_gt10"] / a1["T2"]["c_median_u_gt10"]
    matched_ratio_median = st.median(ratios)

    # full-population log-log slope of c on K at each u, as a cross-check on the implied exponent
    per_u_slope = {}
    for u in sorted({c["u"] for c in cells}):
        pts = [(math.log10(c["K"]), math.log10(c["c_interp"])) for c in cells if c["u"] == u]
        if len(pts) >= 3:
            mx = st.mean([p[0] for p in pts])
            my = st.mean([p[1] for p in pts])
            num = sum((a - mx) * (b - my) for a, b in pts)
            den = sum((a - mx) ** 2 for a, _ in pts)
            per_u_slope[str(u)] = num / den if den else None

    out = dict(
        script="lab/s163b_attempt2_reading.py",
        source="results/s163_order_budget_attempt2.json",
        declared_post_hoc=True,
        new_measurement=False,
        matched_u_k_ratios=dict(ratios=ratios, spread=max(ratios) / min(ratios),
                                median=matched_ratio_median,
                                implied_exponent=implied_p, implied_exponent_median=st.median(implied_p)),
        within_window_u_modifier=mod,
        same_k_cross_tuple=same_k,
        attempt1_ratio_vs_matched=dict(attempt1_pooled_ratio=a1_ratio,
                                       matched_u_ratio_median=matched_ratio_median,
                                       overstatement_factor=a1_ratio / matched_ratio_median),
        per_u_loglog_slope_on_K=per_u_slope,
        prereg_overestimate=("s163's prose predicted a ~3x within-tuple c decline and therefore a large u-window "
                            "confound. Measured decline over the u 20..400 window is %s (median %.2fx), and the "
                            "attempt-1 pooled ratio is only %.2fx above the matched-u ratio, so the confound is real "
                            "in direction (4/4 negative q) but subdominant in magnitude."
                            % ("/".join("%.2f" % v["decline"] for v in mod.values()),
                               st.median([v["decline"] for v in mod.values()]), a1_ratio / matched_ratio_median)),
        ship_statement=("c(K) scales with K^%.2f (implied from the matched-u ratio %.2f, spread %.3f across four u "
                        "points); the pre-declared p=1.0 remains the admissible branch because the [0.5,1.0] bracket "
                        "is not separated by four tuples, but the point estimate is %.2f and a p=1.0 prediction "
                        "over-states the K span by %.0f%%. A u-modifier of ~%.2fx over a 20x u range is measured "
                        "and subdominant; the column ships c(K) with that modifier and the exponent bracket."
                        % (st.median(implied_p), matched_ratio_median, max(ratios) / min(ratios),
                           st.median(implied_p), (10 ** (1.0 - st.median(implied_p)) - 1) * 100,
                           st.median([v["decline"] for v in mod.values()]))),
        non_claims=["arithmetic on s163 rows only", "four tuples", "one seed family", "sm_120", "rev 423217d",
                    "the implied exponent is a point estimate inside an unseparated bracket, not an identified exponent"],
    )
    json.dump(out, open(OUT, "w"), indent=1)

    print("matched-u K ratios:", ["%.2f" % r for r in ratios], "spread %.3f" % (max(ratios) / min(ratios)))
    print("implied exponent per u:", ["%.3f" % p for p in implied_p], "median %.3f" % st.median(implied_p))
    print("per-u loglog slope on K:", {k: round(v, 3) if v else None for k, v in per_u_slope.items()})
    print("within-window u decline:", {k: round(v["decline"], 2) for k, v in mod.items()})
    print("same-K T1/U1 ratios:", {k: round(v["ratio"], 2) for k, v in same_k.items()})
    print("attempt-1 pooled ratio %.2f vs matched %.2f => overstatement %.2fx"
          % (a1_ratio, matched_ratio_median, a1_ratio / matched_ratio_median))
    print("\nSHIP:", out["ship_statement"])


if __name__ == "__main__":
    main()
