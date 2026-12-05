#!/usr/bin/env python3
"""s166c — DECLARED POST-HOC arithmetic on s166's 96 rows. No new measurement. Tests the two readings s166b
left open and produces the regime coordinate that decides whether the exceedance fraction is an extremum
count or a population rate.

WHY: s166b found the residual field spatially stationary at 4096-element blocks (CV 1.008x/1.167x the
stationary expectation) while max/sigma rises far faster than the Gaussian functional (slope 4.17x/1.93x
the Gaussian slope) and sits above it everywhere in the span. Stationary + steep = heavy-tailed marginal,
not patch structure and not Gumbel exchangeability. This leg measures the implied tail index and the
sigma/threshold ratio, and checks the internal consistency: for a stationary heavy-tailed field, frac at a
fixed threshold must be N-invariant, which s166b already observed on the gemm cell (2.182-2.232e-3 over a
512x N span) and NOT on the conv cell (0 -> 3-4 elements).

Q1 TAIL INDEX: if max/sigma ~ N^(1/alpha), then ln(max/sigma) vs ln N has slope 1/alpha. Report alpha per
   cell with the fit R^2 from s166b's ln N fit. Declared: alpha is a shape descriptor of the residual
   marginal, not an identified extreme-value index (5-7 points, one weight set).
Q2 REGIME COORDINATE: sigma_thr_ratio := sigma_meas / (g*(1+rms|C|)) per (cell,batch). Report it and the
   observed frac. The claim to be checked: frac is a population rate when sigma_thr_ratio is O(1) (threshold
   sits in the bulk of the residual distribution) and an extremum count when sigma_thr_ratio << 1 (threshold
   sits in the far tail).
Q3 CONSISTENCY: for each cell, is frac N-invariant (population rate) or N-growing (extremum count)? Report
   frac*N and frac per batch, and the ratio frac(max N)/frac(min nonzero N).
Q4 GAUSSIAN UNDER-PREDICTION: the factor by which the Gaussian quantile bound sigma*sqrt(2 ln N)
   under-predicts the observed max, per batch. If that factor is roughly constant across N, the bound is
   wrong by a shape factor, not by an N_eff error.

Outputs: results/s166c_tail_regime.json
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
OUT = os.path.join(LAB, "results", "s166c_tail_regime.json")
GATE = 1e-4


def main():
    rows = [json.loads(l) for l in open(SRC) if l.strip()]
    ok = [r for r in rows if r.get("status") == "ok" and r.get("stats")
          and r.get("control") == "fixed_weights"]
    out = dict(script="lab/s166c_tail_regime.py", post_hoc=True, n_rows=len(rows), n_ok=len(ok), cells=[])
    for pid in (25, 95):
        fw = [r for r in ok if r["pid"] == pid]
        pts = {}
        for r in fw:
            s = r["stats"]
            rms_out = r["ref_out"]["rms"]
            thr = GATE * (1.0 + rms_out)
            pts.setdefault(r["batch"], []).append(dict(
                N=s["n"], ms=s["maxabs"] / s["sigma_meas"], sigma=s["sigma_meas"], frac=s["frac"],
                rms_out=rms_out, thr=thr, sig_thr=s["sigma_meas"] / thr,
                gauss_under=(s["maxabs"] / s["sigma_meas"]) / math.sqrt(2 * math.log(s["n"])),
                over_count=s["frac"] * s["n"]))
        batches = sorted(pts)
        med = {b: dict(N=st.median([d["N"] for d in pts[b]]),
                       ms=st.median([d["ms"] for d in pts[b]]),
                       sigma=st.median([d["sigma"] for d in pts[b]]),
                       frac=st.median([d["frac"] for d in pts[b]]),
                       sig_thr=st.median([d["sig_thr"] for d in pts[b]]),
                       gauss_under=st.median([d["gauss_under"] for d in pts[b]]),
                       over_count=st.median([d["over_count"] for d in pts[b]]))
                   for b in batches}
        lnN = [math.log(med[b]["N"]) for b in batches]
        lms = [math.log(med[b]["ms"]) for b in batches]
        mx, my = st.mean(lnN), st.mean(lms)
        sxx = sum((a - mx) ** 2 for a in lnN)
        slope = sum((a - mx) * (b - my) for a, b in zip(lnN, lms)) / sxx
        icpt = my - slope * mx
        resid = [b - (icpt + slope * a) for a, b in zip(lnN, lms)]
        ss_tot = sum((b - my) ** 2 for b in lms)
        r2 = 1 - sum(r * r for r in resid) / ss_tot
        alpha = 1.0 / slope if slope else None
        q1 = dict(slope_lnN=slope, implied_alpha=alpha, r2=r2,
                  max_abs_log_resid=max(abs(r) for r in resid))
        q2 = dict(per_batch=[dict(batch=b, N=med[b]["N"], sig_thr=med[b]["sig_thr"],
                                  frac=med[b]["frac"], over_count=med[b]["over_count"]) for b in batches],
                  sig_thr_min=min(med[b]["sig_thr"] for b in batches),
                  sig_thr_max=max(med[b]["sig_thr"] for b in batches))
        fr = [med[b]["frac"] for b in batches]
        nz = [f for f in fr if f > 0]
        q3 = dict(frac_per_batch=fr, frac_ratio_max_over_min_nonzero=(max(nz) / min(nz) if nz else None),
                  over_count_per_batch=[med[b]["over_count"] for b in batches],
                  regime=("POPULATION_RATE" if nz and max(nz) / min(nz) < 2.0 else
                          "EXTREMUM_COUNT" if nz else "NO_EXCEEDANCE"))
        gu = [med[b]["gauss_under"] for b in batches]
        q4 = dict(per_batch=gu, median=st.median(gu), spread=max(gu) / min(gu))
        out["cells"].append(dict(pid=pid, batches=batches, medians=med, q1_tail=q1, q2_regime=q2,
                                 q3_consistency=q3, q4_gaussian_underprediction=q4))
    json.dump(out, open(OUT, "w"), indent=1)
    for c in out["cells"]:
        print("=== pid", c["pid"])
        print("Q1 alpha", round(c["q1_tail"]["implied_alpha"], 3), "r2", round(c["q1_tail"]["r2"], 4),
              "maxlogresid", round(c["q1_tail"]["max_abs_log_resid"], 4))
        for p in c["q2_regime"]["per_batch"]:
            print("   b=%-5d N=%-9d sig/thr=%.4f frac=%.3e over=%.1f" % (
                p["batch"], p["N"], p["sig_thr"], p["frac"], p["over_count"]))
        print("Q3 regime", c["q3_consistency"]["regime"], "frac ratio",
              c["q3_consistency"]["frac_ratio_max_over_min_nonzero"])
        print("Q4 gauss under", [round(x, 3) for x in c["q4_gaussian_underprediction"]["per_batch"]],
              "median", round(c["q4_gaussian_underprediction"]["median"], 3),
              "spread", round(c["q4_gaussian_underprediction"]["spread"], 3))


if __name__ == "__main__":
    main()
