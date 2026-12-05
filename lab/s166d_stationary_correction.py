#!/usr/bin/env python3
"""s166d — DECLARED POST-HOC correction of s166's stationary reference. No new measurement, no frozen clause
reopened; s166's verdict GLOBAL_MIXED stands.

CODED SLIP, RECORDED NOT REPAIRED: s166's docstring declared the stationary-field expectation for the CV of
4096-element block rms as 1/sqrt(4096) = 0.015625. That is the CV of the SUM of squares, not of the rms.
For a Gaussian field, rms = sqrt(chi2_B/B) has CV ~ 1/sqrt(2B) = 0.01105 at B=4096. The declared bar was
therefore 1.41x too high, and s166b's "1.008x stationary" for the conv cell is really 1.42x the Gaussian
expectation — i.e. the field is mildly heavier-tailed than Gaussian at block scale, which the corrected
arithmetic quantifies instead of hiding.

Q1 corrected stationary reference and the implied per-element kurtosis kappa from CV_block = 0.5*sqrt((kappa-1)/B),
   the small-CV expansion. Report kappa per cell and its N trend (a stationary heavy-tailed marginal has
   N-invariant CV; a patch field grows).
Q2 does the corrected reading change any s166 verdict? Report the ratio and state it explicitly: the frozen
   clauses did not use this number, so no verdict moves; only the mechanism sentence changes.

Outputs: results/s166d_stationary_correction.json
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
OUT = os.path.join(LAB, "results", "s166d_stationary_correction.json")
B = 4096


def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    rk = [0.0] * len(v)
    for pos, i in enumerate(o):
        rk[i] = float(pos + 1)
    return rk


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    ma, mb = st.mean(ra), st.mean(rb)
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((x - mb) ** 2 for x in rb))
    return sum((x - ma) * (y - mb) for x, y in zip(ra, rb)) / den if den else None


def main():
    rows = [json.loads(l) for l in open(SRC) if l.strip()]
    ok = [r for r in rows if r.get("status") == "ok" and r.get("stats")
          and r.get("control") == "fixed_weights" and r["stats"].get("block_rms_cv")]
    out = dict(script="lab/s166d_stationary_correction.py", post_hoc=True,
               coded_slip="s166 declared stationary CV = 1/sqrt(B); correct Gaussian value is 1/sqrt(2B)",
               declared_cv=1.0 / math.sqrt(B), corrected_gaussian_cv=1.0 / math.sqrt(2 * B), cells=[])
    for pid in (25, 95):
        fw = [r for r in ok if r["pid"] == pid]
        pts = {}
        for r in fw:
            pts.setdefault(r["batch"], []).append(r["stats"]["block_rms_cv"])
        per = []
        for b in sorted(pts):
            cv = st.median(pts[b])
            kappa = 1.0 + 4.0 * B * cv * cv
            per.append(dict(batch=b, bcv=cv, implied_kappa=kappa,
                            ratio_to_gaussian=cv / (1.0 / math.sqrt(2 * B)),
                            ratio_to_declared=cv / (1.0 / math.sqrt(B))))
        cvs = [p["bcv"] for p in per]
        kap = [p["implied_kappa"] for p in per]
        q1 = dict(per_batch=per, bcv_median=st.median(cvs), kappa_median=st.median(kap),
                  kappa_min=min(kap), kappa_max=max(kap),
                  ratio_to_corrected_gaussian=st.median(cvs) / (1.0 / math.sqrt(2 * B)),
                  spearman_bcv_vs_batch=spearman(cvs, [float(p["batch"]) for p in per]))
        q2 = dict(verdicts_unaffected=True,
                  reason=("s166's frozen clauses used max/sigma vs ln N and block CV only descriptively; "
                          "no bar consumed the stationary constant, so GLOBAL_MIXED is unchanged. The "
                          "mechanism sentence changes from 'spatially stationary' to 'spatially stationary "
                          "with per-element kurtosis ~5 at block scale'."))
        out["cells"].append(dict(pid=pid, q1_kurtosis=q1, q2_verdict_impact=q2))
    json.dump(out, open(OUT, "w"), indent=1)
    for c in out["cells"]:
        q = c["q1_kurtosis"]
        print("pid", c["pid"], "kappa_med %.2f" % q["kappa_median"], "range %.2f-%.2f" % (q["kappa_min"], q["kappa_max"]),
              "x corrected gaussian %.2f" % q["ratio_to_corrected_gaussian"],
              "rho(bcv,batch) %.3f" % (q["spearman_bcv_vs_batch"] or 0))
        for p in q["per_batch"]:
            print("   b=%-5d bcv=%.5f kappa=%.2f" % (p["batch"], p["bcv"], p["implied_kappa"]))


if __name__ == "__main__":
    main()
