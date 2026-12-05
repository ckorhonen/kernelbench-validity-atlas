#!/usr/bin/env python
"""s161 — attribution of the within-cell instability of the residual scale (s160b D2/D3 follow-up).

WHY: s160b found PER_CELL_CONSTANT_MIXED — the per-cell constant sigma_meas/rms|C| is stable (CV<0.25) in
5 of 8 cells but spans 73.9x across cells, and 3 cells are not stable within themselves (L2/48 CV .369,
L2/93 CV .289, L2/25 CV .255). The diary named the decisive follow-up: is that within-cell instability the
engine class changing between draws, or the operand cancellation ratio moving? s112 profiled 2/48, 2/93 and
2/100 at the same 16 draws, so the categorical half can be answered from committed records.

PREREG (frozen before computation; committed before any artifact is written):

Population: the 8 s160 cells / 116 ok rows (results/s160_operand_scale.jsonl), plus results/s112_conv_profile.jsonl
for the 3 cells it profiled (2/48, 2/93, 2/100 at draws 0-15, matching s160's draw index and seed).

M1 CATEGORICAL (engine identity per draw): extract the primary conv engine name per draw (the entry containing
   both 'implicit_gemm' and 'execute_kernel'; helper/layout kernels excluded per s112c). Count distinct primaries
   within each profiled cell.
M2 WITHIN-CELL CORRELATES: for each cell with >=8 draws and non-degenerate variance, Spearman(sigma_meas, x)
   for x in {rmsC, cancel_ratio (= rmsC/op_rms), op_rms, numel, rho_ew, frac}. Report every pair; no threshold
   is applied to the reporting, only to the verdict.
M3 CROSS-CELL: Spearman over the 8 cells between (const_cv, cancel_cv) and between (sigma_cv, cancel_cv).

FROZEN VERDICT RULE (order, first match wins per clause; no post-hoc rescue):
 K1 ENGINE: ENGINE_IS_THE_SOURCE if any profiled cell shows >1 distinct primary engine across its draws;
    ENGINE_INVARIANT otherwise (then the class cannot explain within-cell scale movement in profiled cells).
 K2 WITHIN-CELL: of the cells with const_cv >= 0.25 (the unstable set, by s160b's own D2 bar), count how many
    show |Spearman(sigma_meas, cancel_ratio)| >= 0.4. WITHIN_CELL_CANCELLATION if >= 2 of 3;
    WITHIN_CELL_UNATTRIBUTED otherwise.
 K3 CROSS-CELL: CONST_TRACKS_CANCELLATION if Spearman(const_cv, cancel_cv) >= 0.6 over the 8 cells;
    NO_CROSS_CELL_LAW otherwise.

KILL CLAUSE (declared): if K2 is WITHIN_CELL_UNATTRIBUTED and K3 is NO_CROSS_CELL_LAW, the per-cell constant
ships PER-DRAW with no predictor, and the deliverable statement is "the constant is stable where cancellation
is stable" — a scope, not a law.

Declared non-claims: one seed family, sm_120, rev 423217d, harness-default reference, chunked fp64 anchor;
engine identity is observed only for the 3 s112-profiled cells, so K1 is scoped to them; Spearman over 8 cells
is descriptive and K3 is a screen, not a fitted model.

Outputs: results/s161_instability_attribution.json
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
PROF = os.path.join(RES, "s112_conv_profile.jsonl")
OUT = os.path.join(RES, "s161_instability_attribution.json")
UNSTABLE_BAR = 0.25
RHO_BAR = 0.4
K3_BAR = 0.6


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
    n = len(x)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def primary_engine(names):
    for nm in names or []:
        if "implicit_gemm" in nm and "execute_kernel" in nm:
            return nm
    return (names or [None])[0]


def main():
    rows = [json.loads(l) for l in _kb_open(SRC) if l.strip()]
    ok = [r for r in rows if r.get("status") == "ok" and r.get("strict") and r.get("ref_out")]
    cells = {}
    for r in ok:
        k = "%d/%d" % (r["level"], r["problem_id"])
        e = cells.setdefault(k, dict(name=r["name"], op_class=r["op_class"], d=[]))
        e["d"].append(r)

    # M1 engine identity from the committed profile (matched by cell + draw)
    prof = [json.loads(l) for l in _kb_open(PROF) if l.strip()]
    prof_by = {}
    for r in prof:
        if r.get("status") != "ok":
            continue
        prof_by.setdefault("%d/%d" % (r["level"], r["problem_id"]), {})[r["draw"]] = r

    m1 = {}
    for k, draws in prof_by.items():
        prims = []
        matched = 0
        for dr in sorted(draws):
            rec = draws[dr]
            p = primary_engine(rec.get("conv_names"))
            prims.append(p)
            if k in cells and any(x["draw"] == dr for x in cells[k]["d"]):
                matched += 1
        m1[k] = dict(n_draws=len(draws), n_matched_to_s160=matched,
                     n_distinct_primary=len(set(prims)),
                     primaries=sorted(set(prims)),
                     engine_share_range=[min(r["conv_share"] for r in draws.values()),
                                         max(r["conv_share"] for r in draws.values())])

    # M2/M3 per-cell quantities
    per = []
    for k, v in sorted(cells.items()):
        d = v["d"]
        sig = [x["strict"]["sigma_meas"] for x in d]
        rmsC = [x["ref_out"]["rms"] for x in d]
        op = [max([o["rms"] or 0.0 for o in x["operands"]]) for x in d]
        canc = [c / o if o else None for c, o in zip(rmsC, op)]
        rho = [x["strict"]["rho_ew"] for x in d]
        frac = [x["strict"]["frac"] for x in d]
        numel = [float(x["strict"]["total"]) for x in d]
        const = [s / r for s, r in zip(sig, rmsC) if r]
        rec = dict(key=k, name=v["name"], op_class=v["op_class"], n_draws=len(d),
                   sigma_cv=cv(sig), sigma_median=st.median(sig),
                   frac_cv=cv(frac) if st.mean(frac) > 0 else None,
                   frac_mean=st.mean(frac), frac_min=min(frac), frac_max=max(frac),
                   const_cv=cv(const), const_median=st.median(const) if const else None,
                   cancel_cv=cv([c for c in canc if c]),
                   cancel_median=st.median([c for c in canc if c]) if any(canc) else None,
                   rmsC_cv=cv(rmsC), op_rms_cv=cv(op),
                   numel_distinct=len(set(numel)))
        # within-cell correlations
        pairs = {}
        for name, y in (("rmsC", rmsC), ("cancel_ratio", canc), ("op_rms", op),
                        ("numel", numel), ("rho_ew", rho), ("frac", frac)):
            yy = [v for v in y if v is not None]
            xx = [s for s, v in zip(sig, y) if v is not None]
            pairs[name] = spearman(xx, yy)
        rec["within_cell_spearman"] = pairs
        per.append(rec)

    # K1
    k1 = "ENGINE_INVARIANT"
    for k, m in m1.items():
        if m["n_distinct_primary"] > 1:
            k1 = "ENGINE_IS_THE_SOURCE"

    # K2
    unstable = [c for c in per if c["const_cv"] is not None and c["const_cv"] >= UNSTABLE_BAR]
    hits = [c for c in unstable
            if c["within_cell_spearman"].get("cancel_ratio") is not None
            and abs(c["within_cell_spearman"]["cancel_ratio"]) >= RHO_BAR]
    if unstable and len(hits) >= 2:
        k2 = "WITHIN_CELL_CANCELLATION"
    else:
        k2 = "WITHIN_CELL_UNATTRIBUTED"

    # K3
    cvs = [c for c in per if c["const_cv"] is not None and c["cancel_cv"] is not None]
    k3_rho = spearman([c["const_cv"] for c in cvs], [c["cancel_cv"] for c in cvs]) if len(cvs) >= 4 else None
    k3s_rho = spearman([c["sigma_cv"] for c in cvs], [c["cancel_cv"] for c in cvs]) if len(cvs) >= 4 else None
    k3 = "CONST_TRACKS_CANCELLATION" if (k3_rho is not None and k3_rho >= K3_BAR) else "NO_CROSS_CELL_LAW"

    kill = k2 == "WITHIN_CELL_UNATTRIBUTED" and k3 == "NO_CROSS_CELL_LAW"

    out = dict(script="lab/s161_instability_attribution.py",
               prereg="docstring, frozen before computation",
               source=SRC, profile_source=PROF,
               n_ok_rows=len(ok), n_cells=len(cells),
               m1_engine_identity=m1,
               k1_verdict=k1,
               k2_unstable_bar=UNSTABLE_BAR, k2_rho_bar=RHO_BAR,
               k2_unstable_cells=[c["key"] for c in unstable],
               k2_hits=[c["key"] for c in hits],
               k2_verdict=k2,
               k3_bar=K3_BAR, k3_spearman_const_cv_vs_cancel_cv=k3_rho,
               k3_spearman_sigma_cv_vs_cancel_cv=k3s_rho,
               k3_verdict=k3,
               kill_fired=kill,
               cells=per,
               non_claims=["one seed family", "sm_120", "rev 423217d",
                           "harness-default reference, not the producer procedure",
                           "fp64 anchor is a chunked approximation",
                           "engine identity observed only for the 3 s112-profiled cells",
                           "Spearman over 8 cells is a screen, not a fitted model"])
    json.dump(out, open(OUT, "w"), indent=1)

    print("M1 engine identity:", {k: v["n_distinct_primary"] for k, v in m1.items()})
    print("K1", k1)
    print("unstable cells (const_cv>=%.2f):" % UNSTABLE_BAR, [c["key"] for c in unstable])
    for c in per:
        print("  %-7s %-14s constCV %-6s cancelCV %-6s sigmaCV %-6s rho(sig,cancel) %s"
              % (c["key"], c["op_class"],
                 "%.3f" % c["const_cv"] if c["const_cv"] is not None else "-",
                 "%.3f" % c["cancel_cv"] if c["cancel_cv"] is not None else "-",
                 "%.3f" % c["sigma_cv"] if c["sigma_cv"] is not None else "-",
                 "%.3f" % c["within_cell_spearman"]["cancel_ratio"]
                 if c["within_cell_spearman"].get("cancel_ratio") is not None else "-"))
    print("K2", k2, "hits", [c["key"] for c in hits])
    print("K3", k3, "rho(const_cv,cancel_cv)=%s sigma=%s"
          % ("%.3f" % k3_rho if k3_rho is not None else "-",
             "%.3f" % k3s_rho if k3s_rho is not None else "-"))
    print("KILL FIRED:", kill)


if __name__ == "__main__":
    main()
