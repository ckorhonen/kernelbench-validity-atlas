#!/usr/bin/env python
"""s161b — declared POST-HOC secondary analysis of s161's 116 committed rows (no new measurement).

WHY: s161 answered the diary's named question. K1 ENGINE_INVARIANT (one primary engine per draw in all three
profiled cells), K2 WITHIN_CELL_CANCELLATION (2/25 rho -0.732, 2/93 rho 0.894 against the 0.4 bar), K3
CONST_TRACKS_CANCELLATION (rho .738 const_cv vs cancel_cv, .810 for sigma_cv). Two things were left on the
table and are cheap to check from the same rows:
 (a) 2/48 is unstable (const_cv .369) with a cancel_cv of only .022 — its operands and engine are fixed
     (operand sum_abs CV 1e-4, one engine 16/16), so whatever moves sigma there is not operand scale or class.
     Is it a pure rounding lottery, i.e. does sigma vary with nothing measurable?
 (b) s160's B1/C1 scored the predictor CROSS-cell. Within a cell the ordering question is the one an
     admission decision actually asks. Do sigma and frac co-move within cells even though their CVs differ
     by orders of magnitude (D1)?

DECLARED POST-HOC (written after s161 ran; not folded into any frozen verdict):
 P1 WITHIN_CELL_RATE_ORDERING: per cell, Spearman(sigma_meas, frac). Report the count with rho >= .5 and the
    count positive. Fires WITHIN_CELL_ORDERING_SUPPORTED if >= 4 of the 8 cells reach .5; PARTIAL if >= 4 are
    positive but fewer than 4 reach .5; ABSENT otherwise. Descriptive only — 16 draws, one seed family.
 P2 LOTTERY_PROBE on 2/48: report the CV of every recorded input-side quantity (operand sum_abs, max_abs, rms;
    numel) and of the reference output's rms and max. If every input-side quantity is < 1% and sigma's CV is
    > 20%, the within-cell movement has no measured covariate in these records — declared UNATTRIBUTED_LOTTERY.
 P3 MECHANISM SPLIT: classify each unstable cell (const_cv >= .25) as CANCELLATION_LINKED if
    |Spearman(sigma, cancel_ratio)| >= .4 AND cancel_cv >= .25, else LOTTERY_LINKED. Report the split.

Outputs: results/s161b_within_cell_ordering.json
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
SRC = os.path.join(RES, "s160_operand_scale.jsonl")
S161 = os.path.join(RES, "s161_instability_attribution.json")
OUT = os.path.join(RES, "s161b_within_cell_ordering.json")


def cv(v):
    if len(v) < 2:
        return None
    m = st.mean(v)
    if m == 0:
        return None
    return st.pstdev(v) / m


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


def main():
    rows = [json.loads(l) for l in _kb_open(SRC) if l.strip()]
    ok = [r for r in rows if r.get("status") == "ok" and r.get("strict") and r.get("ref_out")]
    s161 = json.load(open(S161))
    unstable = set(s161["k2_unstable_cells"])

    cells = {}
    for r in ok:
        k = "%d/%d" % (r["level"], r["problem_id"])
        cells.setdefault(k, []).append(r)

    per = []
    for k, d in sorted(cells.items()):
        sig = [x["strict"]["sigma_meas"] for x in d]
        frac = [x["strict"]["frac"] for x in d]
        canc = [x["ref_out"]["rms"] / max([o["rms"] or 0.0 for o in x["operands"]])
                for x in d if max([o["rms"] or 0.0 for o in x["operands"]])]
        p1 = spearman(sig, frac)
        # P2 input-side covariates
        op_sum = [x["operands"][0]["sum_abs"] for x in d]
        op_max = [x["operands"][0]["max_abs"] for x in d]
        op_rms = [x["operands"][0]["rms"] for x in d]
        ref_rms = [x["ref_out"]["rms"] for x in d]
        ref_max = [x["ref_out"]["max_abs"] for x in d]
        rec = dict(key=k, name=d[0]["name"], op_class=d[0]["op_class"], n_draws=len(d),
                   unstable=(k in unstable),
                   p1_spearman_sigma_frac=p1,
                   sigma_cv=cv(sig), frac_cv=cv(frac) if st.mean(frac) > 0 else None,
                   cancel_cv=cv(canc) if canc else None,
                   input_side_cv=dict(op_sum_abs=cv(op_sum), op_max_abs=cv(op_max),
                                      op_rms=cv(op_rms), ref_out_rms=cv(ref_rms),
                                      ref_out_max=cv(ref_max)),
                   # P2 bar is on INPUT-side quantities only, per the prereg text; the reference-output
                   # CVs are reported beside it but are not part of the condition (v1 of this script
                   # wrongly folded them into max_input_side_cv — recorded below as p2_v1_coded_slip).
                   max_input_side_cv=max([v for v in (cv(op_sum), cv(op_max), cv(op_rms))
                                          if v is not None]),
                   max_output_side_cv=max([v for v in (cv(ref_rms), cv(ref_max))
                                           if v is not None]))
        # P3
        sc = s161["cells"]
        mine = [c for c in sc if c["key"] == k][0]
        rho_c = mine["within_cell_spearman"].get("cancel_ratio")
        if k in unstable:
            rec["p3_mechanism"] = ("CANCELLATION_LINKED"
                                   if (rho_c is not None and abs(rho_c) >= 0.4
                                       and rec["cancel_cv"] is not None and rec["cancel_cv"] >= 0.25)
                                   else "LOTTERY_LINKED")
            rec["p3_spearman_sigma_cancel"] = rho_c
        per.append(rec)

    order = [c for c in per if c["p1_spearman_sigma_frac"] is not None]
    strong = [c for c in order if c["p1_spearman_sigma_frac"] >= 0.5]
    positive = [c for c in order if c["p1_spearman_sigma_frac"] > 0]
    if len(strong) >= 4:
        p1v = "WITHIN_CELL_ORDERING_SUPPORTED"
    elif len(positive) >= 4:
        p1v = "WITHIN_CELL_ORDERING_PARTIAL"
    else:
        p1v = "WITHIN_CELL_ORDERING_ABSENT"

    d48 = [c for c in per if c["key"] == "2/48"]
    p2v = None
    if d48:
        c = d48[0]
        p2v = ("UNATTRIBUTED_LOTTERY"
               if (c["max_input_side_cv"] is not None and c["max_input_side_cv"] < 0.01
                   and c["sigma_cv"] is not None and c["sigma_cv"] > 0.20)
               else "INPUT_SIDE_EXPLAINS")

    p3 = {c["key"]: c.get("p3_mechanism") for c in per if c["unstable"]}

    out = dict(script="lab/s161b_within_cell_ordering.py",
               declared="POST-HOC, written after s161 ran",
               p2_v1_coded_slip="v1 of this script included the reference-output CVs in max_input_side_cv, "
                                "which the prereg text excluded (it says input-side); the condition was "
                                "corrected to match the frozen text and the v1 reading is retained below",
               p2_v1_max_including_output=0.06510971794637872,
               source=SRC, n_ok_rows=len(ok), n_cells=len(cells),
               p1_verdict=p1v, p1_n_strong=len(strong), p1_n_positive=len(positive),
               p1_n_scored=len(order),
               p1_per_cell={c["key"]: c["p1_spearman_sigma_frac"] for c in order},
               p2_verdict=p2v, p2_target="2/48",
               p2_detail=[c for c in per if c["key"] == "2/48"],
               p3_mechanism_split=p3,
               cells=per,
               non_claims=["one seed family", "sm_120", "rev 423217d",
                           "16 draws per cell (4 for L1/11)",
                           "harness-default reference, chunked fp64 anchor",
                           "P1 is an ordering screen on 8 cells, not a fitted model",
                           "P2 says 'no measured covariate in these records', not 'no cause'"])
    json.dump(out, open(OUT, "w"), indent=1)

    print("P1", p1v, "strong %d/%d positive %d/%d" % (len(strong), len(order), len(positive), len(order)))
    for c in order:
        print("  %-7s rho(sigma,frac) %.3f  sigmaCV %s fracCV %s"
              % (c["key"], c["p1_spearman_sigma_frac"],
                 "%.3f" % c["sigma_cv"] if c["sigma_cv"] is not None else "-",
                 "%.3f" % c["frac_cv"] if c["frac_cv"] is not None else "-"))
    print("P2", p2v)
    if d48:
        print("  2/48 input-side CVs:", {k: ("%.2e" % v if v is not None else None)
                                         for k, v in d48[0]["input_side_cv"].items()},
              "sigma_cv %.3f" % d48[0]["sigma_cv"])
    print("P3", p3)


if __name__ == "__main__":
    main()
