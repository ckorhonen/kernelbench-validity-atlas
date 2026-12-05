#!/usr/bin/env python3
"""s168b — DECLARED POST-HOC arithmetic on s168's committed rows. No new measurement, no frozen clause reopened.

WHY: s168 was prereg'd to fit log(max/sigma) against log(sigma/threshold) and to fire K2 ARITHMETIC_IDENTITY at
slope -1 (the "constant max/threshold" identity). The implementation coded the fitted y as rho_ew, which is
max|d|/(g(1+|R64|)) — i.e. max/threshold, not max/sigma. So the predeclared identity could not fire at -1: in
rho_ew units, a CONSTANT max/sigma gives log(rho_ew) = log(max/sigma) + log(sigma/threshold), slope exactly +1.
The frozen verdict therefore reported G_PRESENT false and K2 false, and the substantive question — is max/sigma
invariant under operand scaling at fixed N? — was never computed. It is computed here from the same rows.

This is the eighth prereg coding slip of the program. Recorded, not repaired: s168's artifact and its frozen
verdict stand as written; s168b is the reading, and its numbers are the ones that go into prose.

D1 unit slip: fitted y is rho_ew (max/threshold) in results/s168_scaled_sweep.jsonl and results/s168_summary.json
   under the key "ms". Every downstream statement must say which quantity it means.
D2 ops defect: the engine rows were written to the jsonl but never appended to the in-process `rows` list, so the
   scoring block's per-scale `engine` field is None and K1's "constant" test was vacuously true. Checked against
   the committed jsonl instead (below): the primary engine is invariant in both cells, so K1's conclusion holds,
   but the coded test was empty and that is stated rather than hidden.
D3 the S1 precondition genuinely failed, and the failures are measurements, not bugs: conv sigma is IDENTICAL at
   c=1 and c=0.25 (1.531e-05 both) because the task's tanh saturates the output there, and gemm sigma floors at
   2.3-3.6e-08 for c<=2^-10, which is the fp32 representation floor for outputs of order 1e-4. The linear region
   is therefore c in [2^-4, 2^-12] for conv and c in [2^0, 2^-8] for gemm, and the fit is reported both on the
   full ladder (as s168 froze it) and on the linear sub-ladder (declared post-hoc restriction).

COMPUTED HERE, from the committed rows only:
 A1 engine constancy from the jsonl's engine records (K1's real test).
 A2 max/sigma per (cell,scale): maxabs / sigma_meas, median over draws. This is the quantity s166/s167 fitted.
 A3 the invariance test the design was built for: OLS of log(max/sigma) on log(sigma/threshold) over the linear
    sub-ladder, per cell. A constant shape factor gives slope 0; the predeclared G gives a negative slope.
 A4 the rho_ew identity check: slope of log(rho_ew) on log(sigma/threshold) must be +1 if A3's slope is 0.
 A5 the regime ladder: n_over and the predicted/measured class per scale, already in s168's R1 block, re-read
    with the linear-sub-ladder restriction.
 A6 cross-family comparison of the shape factor at matched sigma/threshold, where the two cells overlap.

Outputs: results/s168b_reading.json
"""
import json
import math
import os
import re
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


SRC = os.path.join(LAB, "results", "s168_scaled_sweep.jsonl")
OUT = os.path.join(LAB, "results", "s168b_reading.json")
GATE = 1e-4
LINEAR = {25: [0.0625, 0.015625, 0.00390625, 0.0009765625, 0.000244140625],
          95: [1.0, 0.25, 0.0625, 0.015625, 0.00390625],
          32: [1.0, 0.5]}


def ols(x, y):
    n = len(x)
    mx, my = st.mean(x), st.mean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    if sxx == 0:
        return None, None, None
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx
    icpt = my - slope * mx
    resid = [b - (icpt + slope * a) for a, b in zip(x, y)]
    ss_tot = sum((b - my) ** 2 for b in y)
    ss_res = sum(r * r for r in resid)
    return slope, icpt, (1 - ss_res / ss_tot if ss_tot else None)


def main():
    rows = [json.loads(l) for l in open(SRC) if l.strip()]
    out = dict(script="lab/s168b_reading.py", post_hoc=True, no_new_measurement=True, gate=GATE,
               defects=["D1 fitted y was rho_ew (max/threshold) not max/sigma; predeclared K2 at slope -1 "
                        "could not fire, correct identity in those units is +1",
                        "D2 engine rows written to jsonl but not appended to scoring list; K1 test was "
                        "vacuously true, re-tested from the jsonl here",
                        "D3 S1 linearity failed at the ladder ends for measured reasons (tanh saturation at "
                        "conv c>=0.25; fp32 representation floor at gemm c<=2^-10), linear sub-ladder declared"],
               cells=[])
    # A1 engine constancy, from the jsonl
    a1 = {}
    for r in rows:
        if r.get("kind") == "engine" and r.get("status") == "ok":
            a1.setdefault(r["pid"], []).append((r["scale"], r.get("engine_class"), r.get("primary_engine")))
    a1_out = {}
    LAYOUT = re.compile(r"nchwToNhwc|nhwcToNchw|elementwise|reduce_kernel|copy_", re.I)
    COMPUTE = re.compile(r"implicit_gemm|winograd|dgrad|fprop|wgrad|gemm", re.I)
    for pid, lst in a1.items():
        lst.sort()
        classes = [x[1] for x in lst]
        # D4: s168's primary_engine() took the first conv-matching name, which for L2/25 is the layout
        # transform (nchwToNhwcKernel), not the convolution engine. Re-extract the compute engine here.
        comp = []
        for scale, _, _ in lst:
            names = next((r["engine_names"] for r in rows
                          if r.get("kind") == "engine" and r.get("pid") == pid and r.get("scale") == scale), [])
            cand = [n for n in names if COMPUTE.search(n) and not LAYOUT.search(n)]
            comp.append((scale, cand[0] if cand else None))
        a1_out[pid] = dict(n_scales=len(lst), classes=classes,
                           distinct=len(set(classes)), constant=(len(set(classes)) == 1),
                           primary=lst[0][2],
                           compute_engines=[dict(scale=s, engine=e) for s, e in comp],
                           compute_constant=(len({e for _, e in comp}) == 1),
                           compute_engine=comp[0][1] if comp else None)
    # A2/A3/A4 per cell
    for pid in (25, 95, 32):
        fw = [r for r in rows if r.get("pid") == pid and r.get("kind") == "fixed_weight"
              and r.get("status") == "ok"]
        per = {}
        for r in fw:
            s = r.get("sigma_meas")
            if not s:
                continue
            per.setdefault(r["scale"], []).append(dict(
                ms=r["maxabs"] / s, rho=r["rho_ew"], sigma=s, sig_thr=r["sig_thr"],
                n_over=r["n_over"], frac=r["frac"], N=r["n"], rms_C=r["rms_C"]))
        scales = sorted(per)
        med = {}
        for c in scales:
            d = per[c]
            med[c] = dict(ms=st.median([x["ms"] for x in d]), rho=st.median([x["rho"] for x in d]),
                          sigma=st.median([x["sigma"] for x in d]),
                          sig_thr=st.median([x["sig_thr"] for x in d if x["sig_thr"]]),
                          n_over=st.median([x["n_over"] for x in d]),
                          n_over_range=[min(x["n_over"] for x in d), max(x["n_over"] for x in d)],
                          ms_cv=(st.pstdev([x["ms"] for x in d]) / st.mean([x["ms"] for x in d])
                                 if len(d) > 1 else None),
                          n_draws=len(d))
        lin = [c for c in scales if c in LINEAR[pid]]
        res = {}
        for name, cs in (("full_ladder", scales), ("linear_sub_ladder", lin)):
            if len(cs) < 3:
                res[name] = None
                continue
            xs = [math.log(med[c]["sig_thr"]) for c in cs]
            y_ms = [math.log(med[c]["ms"]) for c in cs]
            y_rho = [math.log(med[c]["rho"]) for c in cs]
            s_ms, i_ms, r2_ms = ols(xs, y_ms)
            s_rho, i_rho, r2_rho = ols(xs, y_rho)
            res[name] = dict(n=len(cs), scales=cs,
                             slope_ms=s_ms, r2_ms=r2_ms,
                             slope_rho=s_rho, r2_rho=r2_rho,
                             ms_at_min_coord=math.exp(i_ms + s_ms * min(xs)),
                             ms_at_max_coord=math.exp(i_ms + s_ms * max(xs)),
                             ms_ratio_endpoints=(math.exp(i_ms + s_ms * max(xs)) /
                                                 math.exp(i_ms + s_ms * min(xs))),
                             shape_factor_at_mid=math.exp(i_ms + s_ms * 0.5 * (min(xs) + max(xs))),
                             coord_min=math.exp(min(xs)), coord_max=math.exp(max(xs)),
                             span_decades=(max(xs) - min(xs)) / math.log(10))
        out["cells"].append(dict(pid=pid, scales=scales, medians={("%.10g" % c): med[c] for c in scales},
                                 A3_A4=res,
                                 A5_regime=[dict(scale=c, sig_thr=med[c]["sig_thr"], n_over=med[c]["n_over"],
                                                 n_over_range=med[c]["n_over_range"]) for c in scales]))
    # A6 cross-family at matched coordinate
    conv = next(c for c in out["cells"] if c["pid"] == 25)
    gemm = next(c for c in out["cells"] if c["pid"] == 95)
    pairs = []
    for c_conv, v_conv in conv["medians"].items():
        for c_gemm, v_gemm in gemm["medians"].items():
            if not (v_conv["sig_thr"] and v_gemm["sig_thr"]):
                continue
            r = v_gemm["sig_thr"] / v_conv["sig_thr"]
            if 0.8 <= r <= 1.25:
                pairs.append(dict(conv_scale=float(c_conv), gemm_scale=float(c_gemm),
                                  coord_conv=v_conv["sig_thr"], coord_gemm=v_gemm["sig_thr"],
                                  ms_conv=v_conv["ms"], ms_gemm=v_gemm["ms"],
                                  ratio=v_conv["ms"] / v_gemm["ms"]))
    out["A1_engine"] = a1_out
    out["A6_matched_coord"] = pairs
    json.dump(out, open(OUT, "w"), indent=1)
    for c in out["cells"]:
        print("=== pid", c["pid"])
        print(" A1", json.dumps(a1_out.get(c["pid"])))
        for k, v in (c["A3_A4"] or {}).items():
            if v:
                print(" ", k, "n", v["n"], "slope_ms %.3f r2 %.3f" % (v["slope_ms"], v["r2_ms"]),
                      "slope_rho %.3f r2 %.4f" % (v["slope_rho"], v["r2_rho"]),
                      "ms %.3f->%.4f (%.1fx) span %.2f dec" % (v["ms_at_max_coord"], v["ms_at_min_coord"],
                                                               v["ms_ratio_endpoints"], v["span_decades"]))
        print("  medians:", {k: round(v["ms"], 3) for k, v in c["medians"].items()})
    print("A6", json.dumps(pairs))


if __name__ == "__main__":
    main()
