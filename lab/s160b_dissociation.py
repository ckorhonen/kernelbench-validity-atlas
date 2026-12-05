#!/usr/bin/env python
"""s160b — declared POST-HOC analysis of s160 (no new measurement; recomputation of committed rows).

WHY: s160's frozen clauses all fired (SIGMA_PREDICTOR_FAILS span 73.9 CV 1.727; RATE_ORDERING_NOT_TRANSFERRED
rho .4286; RATE_PREDICTION_FALSIFIED 6/8 cells off by >100x). Those verdicts score the PREDICTOR, not the
school's dissociation claim. The reflection PJ1-oU78scbXNgqz named the decisive asymmetric test: does a
predicted sigma reproduce the STABLE normalised maximum while failing the UNSTABLE fraction? This script
answers the narrower, measurable question the s160 rows can support, and nothing more.

DECLARED POST-HOC (written after s160 ran; labelled as such, not folded into the frozen verdict):
 D1 DISSOCIATION: for each cell with >=8 draws, the within-cell CV of sigma_meas (residual scale against the
    fp64 anchor) vs the within-cell CV of frac. Claim tested: the scale is draw-stable and the fraction is
    not. Fires DISSOCIATION_CONFIRMED if frac_cv > sigma_cv on every cell with a defined frac (mean>0),
    DISSOCIATION_PARTIAL if on a majority but not all, DISSOCIATION_ABSENT otherwise.
 D2 PER-CELL CONSTANT: is sigma_meas/rms|C| a stable per-cell constant (CV < .25 within cell) even though it
    spans >10x across cells? If yes the residual scale is a per-(task) property, and the failure of s160's A1
    is a statement about the universal constant u=2^-11, not about predictability.
 D3 FAMILY: does the per-cell constant separate by op_class (conv/convT/gemm/elementwise)? Report only; the
    cell count (8) is too small to carry a claim.
 D4 CANCELLATION PROBE: the cell whose rms|C| is orders below its operand scale (2/93) is the one where the
    u*rms|C| denominator is structurally wrong; report the operand rms beside rms|C| per cell.

Outputs: results/s160b_dissociation.json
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


SRC = os.path.join(_kb_res_dir(HERE), "s160_operand_scale.jsonl")
OUT = os.path.join(_kb_res_dir(HERE), "s160b_dissociation.json")
U = 2.0 ** -11


def cv(v):
    if len(v) < 2 or st.mean(v) == 0:
        return None
    return st.pstdev(v) / st.mean(v)


def main():
    rows = [json.loads(l) for l in _kb_open(SRC) if l.strip()]
    ok = [r for r in rows if r.get("status") == "ok" and r.get("strict") and r.get("ref_out")]
    per = {}
    for r in ok:
        k = "%d/%d" % (r["level"], r["problem_id"])
        e = per.setdefault(k, dict(name=r["name"], op_class=r["op_class"], d=[]))
        e["d"].append(r)

    cells = []
    for k, v in sorted(per.items()):
        d = v["d"]
        sig = [x["strict"]["sigma_meas"] for x in d]
        frac = [x["strict"]["frac"] for x in d]
        rho = [x["strict"]["rho_ew"] for x in d]
        rmsC = [x["ref_out"]["rms"] for x in d]
        op_rms = [max([o["rms"] or 0.0 for o in x["operands"]]) for x in d]
        const = [s / r for s, r in zip(sig, rmsC) if r]
        cells.append(dict(
            key=k, name=v["name"], op_class=v["op_class"], n_draws=len(d),
            sigma_cv=cv(sig), frac_cv=cv(frac) if st.mean(frac) > 0 else None,
            frac_mean=st.mean(frac), rho_median=st.median(rho),
            const_median=st.median(const) if const else None,
            const_cv=cv(const),
            const_over_u=(st.median(const) / U) if const else None,
            rmsC_median=st.median(rmsC), op_rms_median=st.median(op_rms),
            cancel_ratio=(st.median(rmsC) / st.median(op_rms)) if st.median(op_rms) else None,
            total=d[0]["strict"]["total"]))

    # D1
    defd = [c for c in cells if c["frac_cv"] is not None and c["sigma_cv"] is not None]
    hits = [c for c in defd if c["frac_cv"] > c["sigma_cv"]]
    if len(defd) and len(hits) == len(defd):
        d1 = "DISSOCIATION_CONFIRMED"
    elif len(hits) > len(defd) / 2.0:
        d1 = "DISSOCIATION_PARTIAL"
    else:
        d1 = "DISSOCIATION_ABSENT"

    # D2
    stable = [c for c in cells if c["const_cv"] is not None and c["const_cv"] < 0.25]
    consts = [c["const_median"] for c in cells if c["const_median"]]
    span = (max(consts) / min(consts)) if len(consts) > 1 and min(consts) > 0 else None
    d2 = ("PER_CELL_CONSTANT_STABLE" if len(stable) == len(cells) and span and span > 10.0
          else "PER_CELL_CONSTANT_MIXED")

    # D3
    fam = {}
    for c in cells:
        fam.setdefault(c["op_class"], []).append(c["const_median"])
    fam_out = {k: dict(n=len(v), median_const=st.median(v)) for k, v in fam.items() if all(x for x in v)}

    # D4
    canc = [dict(key=c["key"], op_class=c["op_class"], rmsC=c["rmsC_median"],
                 op_rms=c["op_rms_median"], cancel_ratio=c["cancel_ratio"],
                 const_over_u=c["const_over_u"]) for c in cells]

    out = dict(script="lab/s160b_dissociation.py", declared="POST-HOC, written after s160 ran",
               source=SRC, n_ok_rows=len(ok), n_cells=len(cells),
               d1_verdict=d1, d1_cells_defined=len(defd), d1_cells_frac_gt_sigma=len(hits),
               d2_verdict=d2, d2_stable_cells=len(stable), d2_const_span_across_cells=span,
               d3_family=fam_out, d4_cancellation=canc,
               non_claims=["one seed family", "sm_120", "rev 423217d",
                           "harness-default reference, not the producer procedure",
                           "fp64 anchor is a chunked approximation",
                           "8 cells, so D3 is descriptive only"])
    json.dump(out, open(OUT, "w"), indent=1)

    print("D1", d1, "%d/%d cells frac_cv>sigma_cv" % (len(hits), len(defd)))
    print("D2", d2, "stable %d/%d span %.1f" % (len(stable), len(cells), span or 0))
    print("D3", fam_out)
    print("D4")
    for c in canc:
        print("  %-7s %-14s rmsC %.3e op_rms %.3e cancel %.2e const/u %.3f"
              % (c["key"], c["op_class"], c["rmsC"], c["op_rms"], c["cancel_ratio"] or 0,
                 c["const_over_u"] or 0))
    print()
    print("%-7s %-14s %6s %7s %9s %7s %6s %9s"
          % ("cell", "class", "sigCV", "fracCV", "const/u", "constCV", "rho", "frac_mean"))
    for c in cells:
        print("%-7s %-14s %6s %7s %9.3f %7s %6.3f %9.3e"
              % (c["key"], c["op_class"],
                 "%.3f" % c["sigma_cv"] if c["sigma_cv"] is not None else "-",
                 "%.3f" % c["frac_cv"] if c["frac_cv"] is not None else "-",
                 c["const_over_u"] or 0,
                 "%.3f" % c["const_cv"] if c["const_cv"] is not None else "-",
                 c["rho_median"], c["frac_mean"]))


if __name__ == "__main__":
    main()
