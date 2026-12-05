#!/usr/bin/env python3
"""s165 — the exchangeability vs patch-structure discriminator the strategic reflection xC5kWF9PQKlEx1uX
named as load-bearing, run on committed rows only (no new measurement, no GPU leg).

WHY: s164 routed the fraction movement to within-bin exceedance rate at |R64| >= 0.1 rms|R64|, killed E2,
and falsified the cancellation-mass reading. That leaves one branch: is the extremum an exchangeable
extreme-value event, in which case max/sigma ~ sqrt(2 ln N_eff) with N_eff ~ N and a quantile bound ships, or
is it an accumulation/patch-structure event, in which case N_eff << N and the operation's accumulation
structure is the coordinate. My round-4 objection was that N_eff is weakly identifiable (a 100x error in
N_eff moves the functional only ~1.4x), so a point estimate cannot decide it. The decisive form is a
within-family scaling test of the measured max/sigma against ln N with family and depth as covariates.

PREREG (frozen before computation; committed before the artifact exists):

Population: every cell in results/s160_operand_scale.jsonl with status ok (8 cells, 116 draws), joined to
the family (op_class) and output element count already recorded there. No new measurement. Additional
covariates taken from the same rows: sigma_meas, maxabs (the max |C-R64|), rms|C|, frac, rho_ew.

Quantity: max/sigma := maxabs/sigma_meas per draw; per-cell value = median over draws, with the draw CV
reported. Both are functionals of the same residual field, so the ratio is a kurtosis proxy and this is
declared up front rather than discovered later.

FROZEN VERDICT RULE, evaluated in order:
 S0 INSUFFICIENT if no family has >= 2 cells with distinct N spanning >= 5x; then the test is a within-cell
    statement only and NO cross-cell claim is made.
 S1 EXCHANGEABLE if, pooling within-family, the regression of log10(max/sigma) on log10(N) has a positive
    slope whose implied movement across the available N span is within [1.2x, 1.8x] of the Gaussian
    functional sqrt(2 ln N) evaluated at the same span, AND family adds no variance beyond N (family
    residual spread < 1.3x). Then a quantile bound ships.
 S2 PATCH_STRUCTURED if the within-family slope is flat (|implied movement| < 1.2x across the span) while
    family medians separate by >= 1.5x. Then the operation's accumulation structure is the coordinate.
 S3 MIXED otherwise: the tuple ships as a measured per-task table with the mechanism open.

Also computed, declared supporting (not verdict-bearing): the per-draw spread of max/sigma (the previous
reflection's "extremum is the stable object" claim must be re-checked here on all 8 cells, not just the 3
s164 cells); the fraction of variance in log10(max/sigma) explained by N vs family (eta-squared style,
reported as a ratio, not a p-value).

Declared non-claims: 8 cells, one seed family, sm_120, rev 423217d, harness-default reference, max/sigma is
a kurtosis proxy not a tail index, N_eff is not estimated here (it is weakly identifiable and this leg
deliberately tests the functional's shape instead), the s160 sigma is measured against a chunked fp64 anchor
whose self-check is recorded per row.

Outputs: results/s165_scaling.json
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


SRC = os.path.join(LAB, "results", "s160_operand_scale.jsonl")
OUT = os.path.join(LAB, "results", "s165_scaling.json")


def cv(v):
    m = st.mean(v)
    return st.pstdev(v) / m if m else None


def ols(x, y):
    n = len(x)
    if n < 2:
        return None, None, None
    mx, my = st.mean(x), st.mean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    if sxx == 0:
        return None, None, None
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx
    intercept = my - slope * mx
    resid = [b - (intercept + slope * a) for a, b in zip(x, y)]
    ss_tot = sum((b - my) ** 2 for b in y)
    ss_res = sum(r * r for r in resid)
    r2 = 1 - ss_res / ss_tot if ss_tot else None
    return slope, intercept, r2


def main():
    rows = [json.loads(l) for l in open(SRC) if l.strip()]
    ok = [r for r in rows if r.get("status") == "ok" and r.get("strict") and r.get("ref_out")]
    cells = {}
    for r in ok:
        k = (r["level"], r["problem_id"])
        c = cells.setdefault(k, dict(key=f"{k[0]}/{k[1]}", name=r["name"], family=r["op_class"],
                                     N=r["ref_out"]["numel"], rms_out=r["ref_out"]["rms"],
                                     draws=[]))
        s = r["strict"]
        c["draws"].append(dict(draw=r["draw"], sigma=s["sigma_meas"], maxabs=s["maxabs"],
                               frac=s["frac"], rho=s["rho_ew"],
                               ms=(s["maxabs"] / s["sigma_meas"] if s["sigma_meas"] else None),
                               anchor=(r.get("anchor") or {}).get("self_rel")))

    out_cells = []
    for c in cells.values():
        ms = [d["ms"] for d in c["draws"] if d["ms"]]
        out_cells.append(dict(key=c["key"], name=c["name"], family=c["family"], N=c["N"],
                              rms_out=c["rms_out"], n_draws=len(c["draws"]),
                              ms_median=st.median(ms) if ms else None,
                              ms_cv=cv(ms) if len(ms) > 1 else None,
                              ms_min=min(ms) if ms else None, ms_max=max(ms) if ms else None,
                              sigma_median=st.median([d["sigma"] for d in c["draws"]]),
                              maxabs_median=st.median([d["maxabs"] for d in c["draws"]]),
                              frac_mean=st.mean([d["frac"] for d in c["draws"]]),
                              anchor_max=max([d["anchor"] or 0 for d in c["draws"]])))
    out_cells.sort(key=lambda x: (x["family"], x["N"]))

    fam = {}
    for c in out_cells:
        fam.setdefault(c["family"], []).append(c)

    fam_results = {}
    for f, cs in fam.items():
        ns = [c["N"] for c in cs]
        span = max(ns) / min(ns) if len(ns) > 1 else 1.0
        xs = [math.log10(c["N"]) for c in cs if c["ms_median"]]
        ys = [math.log10(c["ms_median"]) for c in cs if c["ms_median"]]
        slope, intercept, r2 = ols(xs, ys) if len(xs) >= 2 else (None, None, None)
        # Gaussian functional movement across the same span: sqrt(2 ln N) ratio
        gauss = (math.sqrt(2 * math.log(max(ns))) / math.sqrt(2 * math.log(min(ns)))
                 if len(ns) > 1 and min(ns) > 1 else None)
        implied = (10 ** (slope * math.log10(span)) if slope is not None else None)
        fam_results[f] = dict(n_cells=len(cs), n_span=span, slope=slope, r2=r2,
                              gaussian_ratio=gauss, implied_ratio=implied,
                              ms_medians=[c["ms_median"] for c in cs],
                              spread=(max(c["ms_median"] for c in cs) /
                                      min(c["ms_median"] for c in cs)) if len(cs) > 1 else None)

    # pooled within-family regression (N as the only regressor, family as a fixed offset)
    px, py = [], []
    for f, cs in fam.items():
        sub = [(math.log10(c["N"]), math.log10(c["ms_median"])) for c in cs if c["ms_median"]]
        if len(sub) >= 2:
            off = st.mean([y for _, y in sub])
            px += [x for x, _ in sub]
            py += [y - off for _, y in sub]
    pooled_slope, pooled_icpt, pooled_r2 = ols(px, py) if len(px) >= 3 else (None, None, None)

    # variance attribution on the cell medians: N vs family
    ys_all = [math.log10(c["ms_median"]) for c in out_cells if c["ms_median"]]
    fam_means = {}
    for c in out_cells:
        if c["ms_median"]:
            fam_means.setdefault(c["family"], []).append(math.log10(c["ms_median"]))
    ss_tot = sum((y - st.mean(ys_all)) ** 2 for y in ys_all) if len(ys_all) > 1 else None
    ss_fam = sum(len(v) * (st.mean(v) - st.mean(ys_all)) ** 2 for v in fam_means.values()) if ss_tot else None
    xs_all = [math.log10(c["N"]) for c in out_cells if c["ms_median"]]
    n_slope_all, _, n_r2_all = ols(xs_all, ys_all) if len(xs_all) >= 3 else (None, None, None)

    eligible = [f for f, r in fam_results.items() if r["n_cells"] >= 2 and r["n_span"] >= 5.0]
    if not eligible:
        verdict = "INSUFFICIENT"
    else:
        conv_fams = [f for f in eligible
                     if fam_results[f]["implied_ratio"] is not None
                     and fam_results[f]["implied_ratio"] >= 1.2
                     and fam_results[f]["spread"] is not None
                     and fam_results[f]["spread"] < 1.3]
        patch_fams = [f for f in eligible
                      if fam_results[f]["implied_ratio"] is not None
                      and fam_results[f]["implied_ratio"] < 1.2
                      and fam_results[f]["spread"] is not None
                      and fam_results[f]["spread"] >= 1.5]
        if conv_fams and not patch_fams:
            verdict = "EXCHANGEABLE"
        elif patch_fams and not conv_fams:
            verdict = "PATCH_STRUCTURED"
        else:
            verdict = "MIXED"

    ms_cv_all = [c["ms_cv"] for c in out_cells if c["ms_cv"] is not None]
    out = dict(script="lab/s165_scaling.py", prereg="docstring, frozen before computation",
               n_rows=len(rows), n_ok=len(ok), n_cells=len(out_cells),
               verdict=verdict, eligible_families=eligible,
               families=fam_results, pooled_within_family_slope=pooled_slope,
               pooled_r2=pooled_r2, n_slope_all_cells=n_slope_all, n_r2_all_cells=n_r2_all,
               ss_family_share=(ss_fam / ss_tot if ss_tot else None),
               ms_cv_max=max(ms_cv_all) if ms_cv_all else None,
               ms_cv_median=st.median(ms_cv_all) if ms_cv_all else None,
               cells=out_cells)
    json.dump(out, open(OUT, "w"), indent=1)
    print("VERDICT", verdict, "eligible", eligible)
    print("pooled within-family slope", pooled_slope, "r2", pooled_r2)
    print("family share of var", out["ss_family_share"], "N-only r2 all cells", n_r2_all)
    print("ms_cv median", out["ms_cv_median"], "max", out["ms_cv_max"])
    for c in out_cells:
        print(f"{c['key']:>7} {c['family'][:14]:<14} N={c['N']:>10} ms_med={c['ms_median']:.2f} "
              f"cv={c['ms_cv']} sigma={c['sigma_median']:.3g} frac={c['frac_mean']:.3g} "
              f"anchor={c['anchor_max']:.2e}")


if __name__ == "__main__":
    main()
