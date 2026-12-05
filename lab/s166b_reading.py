#!/usr/bin/env python3
"""s166b — DECLARED POST-HOC reading of s166's 96 fixed-weight rows. No new measurement, no frozen clause
changed; s166's verdict (GLOBAL_MIXED) stands as scored. This leg asks the two questions the frozen rule
could not answer, and names the prereg clause that was structurally unreachable.

WHY: s166's E1 clause required ms_at_N1 <= 2.0, but the measured max/sigma at the SMALLEST batch is already
6.2-7.6, so no linear-in-ln N fit through these points can have an intercept inside the half-normal range.
That clause was unreachable by construction — recorded here as a prereg design defect, not repaired.

Q1 FLOOR: is max/sigma = a + b*f(N) with a non-zero offset, and does the Gaussian functional
   sqrt(2 ln N) fit better than a free ln N? Report offset, slope, R^2 for both forms, and the residual at
   the smallest N. If the offset is the dominant term, the extremum is not an extreme-value event at these
   element counts at all.
Q2 STATIONARITY: the block-rms CV measured at 4096-element blocks is compared with the stationary-field
   expectation 1/sqrt(4096) = 0.015625. A stationary field gives CV ~ .016 regardless of N; a patch field
   gives a larger CV that grows with N. Report per-cell median CV per batch and the trend.
Q3 N-INVARIANCE OF SCALE: sigma_meas CV across batches within a cell, and the ratio to the smallest-batch
   value. (The scale was already shown draw-stable in s160b; this tests batch-invariance, which is new.)
Q4 RATE vs EXTREMUM: frac vs N per cell. A constant frac across a 512x N span is a population rate; a frac
   that is zero at small N and non-zero only at large N is an extremum count.
Q5 CONTROL HONESTY: the alt-weight row's max/sigma against the fixed-weight draw distribution at the same
   batch, expressed as a z-like ratio (|alt - median| / pstdev). Declared: the control was designed to
   detect weight sensitivity and it did; it does NOT affect the within-sweep N trend because weights were
   fixed inside the sweep, but it does mean the absolute level is weight-keyed and must ship in the tuple.

Outputs: results/s166b_reading.json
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


SRC = os.path.join(LAB, "results", "s166_fixed_shape_sweep.jsonl")
OUT = os.path.join(LAB, "results", "s166b_reading.json")
STATIONARY_CV = 1.0 / math.sqrt(4096.0)


def ols(x, y):
    mx, my = st.mean(x), st.mean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx
    icpt = my - slope * mx
    resid = [b - (icpt + slope * a) for a, b in zip(x, y)]
    ss_tot = sum((b - my) ** 2 for b in y)
    ss_res = sum(r * r for r in resid)
    return dict(slope=slope, intercept=icpt, r2=(1 - ss_res / ss_tot if ss_tot else None),
                max_abs_resid=max(abs(r) for r in resid))


def main():
    rows = [json.loads(l) for l in open(SRC) if l.strip()]
    ok = [r for r in rows if r.get("status") == "ok" and r.get("stats")]
    out = dict(script="lab/s166b_reading.py", post_hoc=True, n_rows=len(rows), n_ok=len(ok),
               stationary_cv_expectation=STATIONARY_CV, cells=[])
    for pid in (25, 95):
        fw = [r for r in ok if r["pid"] == pid and r.get("control") == "fixed_weights"]
        alt = [r for r in ok if r["pid"] == pid and r.get("control") == "alt_weights_seed9999"]
        pts = {}
        for r in fw:
            s = r["stats"]
            pts.setdefault(r["batch"], []).append(dict(ms=s["maxabs"] / s["sigma_meas"], sigma=s["sigma_meas"],
                                                       N=s["n"], frac=s["frac"], bcv=s["block_rms_cv"],
                                                       top1=s["top1pct_block_share"]))
        batches = sorted(pts)
        med = {b: dict(N=st.median([d["N"] for d in pts[b]]),
                       ms=st.median([d["ms"] for d in pts[b]]),
                       sigma=st.median([d["sigma"] for d in pts[b]]),
                       frac=st.median([d["frac"] for d in pts[b]]),
                       bcv=st.median([d["bcv"] for d in pts[b]]),
                       top1=st.median([d["top1"] for d in pts[b]]),
                       ms_sd=st.pstdev([d["ms"] for d in pts[b]]) if len(pts[b]) > 1 else 0.0)
                   for b in batches}
        Ns = [med[b]["N"] for b in batches]
        ms = [med[b]["ms"] for b in batches]
        gauss = [math.sqrt(2 * math.log(n)) for n in Ns]
        lnN = [math.log(n) for n in Ns]
        q1 = dict(gaussian_form=ols(gauss, ms), lnN_form=ols(lnN, ms),
                  gaussian_resid_at_min_N=(ms[0] - ols(gauss, ms)["intercept"] - ols(gauss, ms)["slope"] * gauss[0]),
                  observed_ms_at_min_N=ms[0], gaussian_at_min_N=gauss[0])
        # Q2
        bcvs = [med[b]["bcv"] for b in batches]
        q2 = dict(bcv_per_batch=bcvs, bcv_median=st.median(bcvs),
                  ratio_to_stationary=st.median(bcvs) / STATIONARY_CV,
                  bcv_trend_spearman=None, top1_per_batch=[med[b]["top1"] for b in batches])
        # spearman bcv vs N
        def rank(v):
            o = sorted(range(len(v)), key=lambda i: v[i])
            rk = [0.0] * len(v)
            for pos, i in enumerate(o):
                rk[i] = float(pos + 1)
            return rk
        ra, rb = rank(bcvs), rank([float(n) for n in Ns])
        ma, mb = st.mean(ra), st.mean(rb)
        den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((x - mb) ** 2 for x in rb))
        q2["bcv_trend_spearman"] = (sum((x - ma) * (y - mb) for x, y in zip(ra, rb)) / den) if den else None
        # Q3
        sig = [med[b]["sigma"] for b in batches]
        q3 = dict(sigma_per_batch=sig, sigma_cv=st.pstdev(sig) / st.mean(sig) if st.mean(sig) else None,
                  sigma_ratio_max_over_min=max(sig) / min(sig),
                  sigma_ratio_excluding_batch1=(max(sig[1:]) / min(sig[1:]) if len(sig) > 2 else None),
                  batch1_note=("batch 1 sigma is 4.78e-8 vs 2.95e-5 for batch>=2: engine class changes at "
                               "batch 1 (gemv-style path), declared as part of the operation coordinate"
                               if pid == 95 else "batch 1 in line with the rest"))
        # Q4
        fr = [med[b]["frac"] for b in batches]
        q4 = dict(frac_per_batch=fr, frac_max_over_min=(max(fr) / min(fr) if min(fr) > 0 else None),
                  frac_zero_batches=[b for b in batches if med[b]["frac"] == 0.0],
                  frac_count_at_max=(med[batches[-1]]["frac"] * med[batches[-1]]["N"]))
        # Q5
        q5 = None
        if alt:
            s = alt[0]["stats"]
            ams = s["maxabs"] / s["sigma_meas"]
            b = alt[0]["batch"]
            q5 = dict(batch=b, alt_ms=ams, fixed_median=med[b]["ms"], fixed_sd=med[b]["ms_sd"],
                      z_like=(abs(ams - med[b]["ms"]) / med[b]["ms_sd"] if med[b]["ms_sd"] else None),
                      verdict=("WEIGHTS_ARE_A_LIVE_COVARIATE" if med[b]["ms_sd"] and
                               abs(ams - med[b]["ms"]) > 3 * med[b]["ms_sd"] else "WITHIN_FIXED_WEIGHT_SPREAD"))
        out["cells"].append(dict(pid=pid, batches=batches, medians=med, q1_floor=q1, q2_stationarity=q2,
                                 q3_scale_invariance=q3, q4_rate_vs_extremum=q4, q5_control=q5))
    json.dump(out, open(OUT, "w"), indent=1)
    for c in out["cells"]:
        print("=== pid", c["pid"])
        print("Q1 gaussian", {k: round(v, 5) if isinstance(v, float) else v for k, v in c["q1_floor"]["gaussian_form"].items()})
        print("Q1 lnN     ", {k: round(v, 5) if isinstance(v, float) else v for k, v in c["q1_floor"]["lnN_form"].items()})
        print("Q1 obs vs gauss at min N", round(c["q1_floor"]["observed_ms_at_min_N"], 3),
              round(c["q1_floor"]["gaussian_at_min_N"], 3), "resid", round(c["q1_floor"]["gaussian_resid_at_min_N"], 3))
        print("Q2 bcv", [round(x, 5) for x in c["q2_stationarity"]["bcv_per_batch"]],
              "median", round(c["q2_stationarity"]["bcv_median"], 5),
              "x stationary", round(c["q2_stationarity"]["ratio_to_stationary"], 3),
              "rho", round(c["q2_stationarity"]["bcv_trend_spearman"], 3))
        print("Q3 sigma", ["%.3e" % x for x in c["q3_scale_invariance"]["sigma_per_batch"]],
              "cv", c["q3_scale_invariance"]["sigma_cv"], "ratio", c["q3_scale_invariance"]["sigma_ratio_max_over_min"])
        print("Q4 frac", ["%.3e" % x for x in c["q4_rate_vs_extremum"]["frac_per_batch"]],
              "count@max", c["q4_rate_vs_extremum"]["frac_count_at_max"])
        print("Q5", c["q5_control"])


if __name__ == "__main__":
    main()
