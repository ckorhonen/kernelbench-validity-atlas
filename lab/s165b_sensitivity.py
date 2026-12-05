#!/usr/bin/env python3
"""s165b — POST-HOC sensitivity of s165: the L2/93 cell carries a structurally invalid max/sigma denominator.

WHY: s165 returned MIXED, but one cell (L2/93) has sigma_meas 5.08e-8 against rms|C| 3.72e-5 — a 4.6e-5
cancellation ratio, already declared in s160 as the cell where the u*rms|C| denominator is structurally wrong.
Its max/sigma is 2324 while every other cell sits between 2.9 and 12.2, so it dominates the conv_transpose
spread (801x) and blocks both frozen branches. This file recomputes s165's frozen rule with that cell excluded
and reports BOTH numbers side by side; no threshold changed, no measurement added.

Declared post-hoc: exclusion criterion is the measured cancellation ratio rms|C|/rms|X| < 1e-3, which is a
property recorded in s160 rows, not a preference about the answer. Cells excluded: whichever satisfy it.
"""
import json, math, os, statistics as st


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


SRC = os.path.join(LAB, "results", "s165_scaling.json")
OUT = os.path.join(LAB, "results", "s165b_sensitivity.json")
S160 = os.path.join(LAB, "results", "s160_operand_scale.jsonl")


def ols(x, y):
    n = len(x)
    mx, my = st.mean(x), st.mean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx
    icpt = my - slope * mx
    ss_res = sum((b - (icpt + slope * a)) ** 2 for a, b in zip(x, y))
    ss_tot = sum((b - my) ** 2 for b in y)
    return slope, icpt, (1 - ss_res / ss_tot if ss_tot else None)


rows = [json.loads(l) for l in open(S160) if l.strip()]
ok = [r for r in rows if r.get("status") == "ok" and r.get("strict") and r.get("ref_out")]
cancel = {}
for r in ok:
    k = f"{r['level']}/{r['problem_id']}"
    ops = r.get("operands") or []
    xr = ops[0].get("rms") if ops else None
    ro = r["ref_out"]["rms"]
    if xr:
        cancel[k] = ro / xr

d = json.load(open(SRC))
excluded = [k for k, v in cancel.items() if v < 1e-3]
kept = [c for c in d["cells"] if c["key"] not in excluded]

fam = {}
for c in kept:
    fam.setdefault(c["family"], []).append(c)

fams = {}
for f, cs in fam.items():
    ns = [c["N"] for c in cs]
    span = max(ns) / min(ns) if len(ns) > 1 else 1.0
    if len(cs) >= 2:
        slope, _, r2 = ols([math.log10(c["N"]) for c in cs], [math.log10(c["ms_median"]) for c in cs])
        implied = 10 ** (slope * math.log10(span))
        spread = max(c["ms_median"] for c in cs) / min(c["ms_median"] for c in cs)
        gauss = math.sqrt(2 * math.log(max(ns))) / math.sqrt(2 * math.log(min(ns)))
    else:
        slope = r2 = implied = spread = gauss = None
    fams[f] = dict(n_cells=len(cs), n_span=span, slope=slope, r2=r2, implied_ratio=implied,
                   spread=spread, gaussian_ratio=gauss)

eligible = [f for f, r in fams.items() if r["n_cells"] >= 2 and r["n_span"] >= 5.0]
conv_fams = [f for f in eligible if fams[f]["implied_ratio"] and fams[f]["implied_ratio"] >= 1.2
             and fams[f]["spread"] and fams[f]["spread"] < 1.3]
patch_fams = [f for f in eligible if fams[f]["implied_ratio"] and fams[f]["implied_ratio"] < 1.2
              and fams[f]["spread"] and fams[f]["spread"] >= 1.5]
verdict = ("INSUFFICIENT" if not eligible else
           "EXCHANGEABLE" if conv_fams and not patch_fams else
           "PATCH_STRUCTURED" if patch_fams and not conv_fams else "MIXED")

cvk = [c["ms_cv"] for c in kept if c["ms_cv"] is not None]
out = dict(script="lab/s165b_sensitivity.py",
           declared="POST-HOC; s165's frozen rule recomputed with the structurally-invalid denominator cell "
                    "excluded; both numbers reported",
           excluded_cells=excluded, exclusion_criterion="rms|C|/rms|X| < 1e-3 (measured, recorded in s160)",
           cancel_ratios=cancel,
           n_cells_kept=len(kept), families=fams, eligible=eligible, verdict=verdict,
           s165_verdict=d["verdict"],
           ms_cv_median_kept=st.median(cvk) if cvk else None,
           ms_cv_max_kept=max(cvk) if cvk else None,
           ms_cv_by_cell={c["key"]: c["ms_cv"] for c in kept},
           cells_kept=[dict(key=c["key"], family=c["family"], N=c["N"], ms_median=c["ms_median"],
                            ms_cv=c["ms_cv"], cancel=cancel.get(c["key"])) for c in kept])
json.dump(out, open(OUT, "w"), indent=1)
print("excluded", excluded, "kept", len(kept), "VERDICT", verdict, "vs s165", d["verdict"])
print("ms_cv median kept", out["ms_cv_median_kept"], "max", out["ms_cv_max_kept"])
for f, r in fams.items():
    print(f, r)
