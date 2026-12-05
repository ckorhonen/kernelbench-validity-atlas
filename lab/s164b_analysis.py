#!/usr/bin/env python3
"""s164b — POST-HOC analysis of the s164 rows (no new measurement, no threshold changed).

WHY: s164's summary block carried two coded slips that I am recording rather than repairing silently:

  SLIP 1 (identity check): the printed identity_residual computed sum(counts_b*overs_b)/n - frac, but the
  decomposition identity is frac = sum_b (counts_b/n)*(overs_b/counts_b) = sum_b overs_b/n, so the check
  divided the count in twice. Corrected here; the per-row counts and overs in the artifact are unaffected
  (they were computed by bucketize/bincount, not by that expression).

  SLIP 2 (E2 counter): e2_bit_identical printed 0 because the expression `(x or 1) == 0.0` treats a 0.0
  difference as falsy and substitutes 1. The recorded e2_max_abs_diff is 0.0 on every row, so the correct
  count is 24/24 bit-identical. The frozen R0 clause is unaffected: it tests the repeat's exceedance count,
  which was recorded directly and is 0 on every row.

Also computed here, declared post-hoc:
  P1 the corrected identity residual per row and its maximum (must be 0 to float tolerance).
  P2 the structural caveat on the routing rule: mass_active is the summed mass over bins that ever exceed.
     Where the active bins cover the whole tensor (L2/48: bins 3+4 = 1.0000 of the mass) that quantity is
     constant by construction, so the E1 branch is unreachable there and only the bin-level mass CVs and
     rate CVs carry information. Reported per cell so the aggregate route is read with its scope.
  P3 the per-bin table in physical terms: |R64|/rms|R64| band, mean mass, mass CV, mean exceedance rate,
     rate CV, and the max rate, so a reader can see WHICH magnitudes fail.
  P4 the variance shares V_mass/(V_mass+V_rate) and V_rate/(V_mass+V_rate) per cell.
  P5 s154's within-cell ordering re-scored on the corrected arrays, with the number of distinct frac values
     per cell (a Spearman on a constant vector is undefined and must be reported as such, not as 0).

Outputs: results/s164b_analysis.json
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


SRC = os.path.join(LAB, "results", "s164_frac_bins.jsonl")
OUT = os.path.join(LAB, "results", "s164b_analysis.json")
NBIN = 6
CELLS = [(2, 48), (2, 93), (2, 100)]


def spearman(a, b):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for pos, i in enumerate(order):
            r[i] = float(pos + 1)
        return r
    ra, rb = rank(a), rank(b)
    ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else None


def cv(v):
    m = st.mean(v)
    return st.pstdev(v) / m if m else None


def var(v):
    return st.pvariance(v) if len(v) > 1 else 0.0


def main():
    rows = [json.loads(l) for l in open(SRC) if l.strip()]
    ok = [r for r in rows if r.get("status") == "ok"]
    resid = []
    for r in ok:
        d = r["decomp"]
        ident = sum(d["overs"]) / d["n"] - d["frac"]
        resid.append(abs(ident))
    e2_ident = sum(1 for r in ok if (r.get("e2_max_abs_diff") or 1) == 0.0)
    e2_ident_fixed = sum(1 for r in ok if r.get("e2_max_abs_diff") == 0.0)
    e2_frac_hits = sum(1 for r in ok if (r.get("e2_frac_diff") or 0) != 0)

    cells = []
    for level, pid in CELLS:
        rs = [r for r in ok if r["level"] == level and r["problem_id"] == pid]
        fr = [r["decomp"]["frac"] for r in rs]
        mass = [[r["decomp"]["counts"][b] / r["decomp"]["n"] for r in rs] for b in range(NBIN)]
        rate = [[(r["decomp"]["overs"][b] / r["decomp"]["counts"][b]) if r["decomp"]["counts"][b] else 0.0
                 for r in rs] for b in range(NBIN)]
        active = [b for b in range(NBIN) if any(x > 0 for x in rate[b])]
        mass_act = [sum(mass[b][i] for b in active) for i in range(len(rs))] if active else [0.0] * len(rs)
        v_mass = sum(var(mass[b]) * st.mean(rate[b]) ** 2 for b in active) if active else 0.0
        v_rate = sum(st.mean(mass[b]) ** 2 * var(rate[b]) for b in active) if active else 0.0
        tot = v_mass + v_rate
        bins = []
        for b in range(NBIN):
            if not any(mass[b]) and not any(rate[b]):
                continue
            bins.append(dict(b=b, band=(["<1e-3", "1e-3..1e-2", "1e-2..1e-1", "0.1..1", "1..10", ">10"][b]),
                             mass_mean=st.mean(mass[b]), mass_cv=cv(mass[b]),
                             rate_mean=st.mean(rate[b]),
                             rate_cv=(cv(rate[b]) if any(rate[b]) else None),
                             rate_max=max(rate[b]), overs_total=sum(r["decomp"]["overs"][b] for r in rs)))
        cancel = [r["cancel"] for r in rs]
        uu = [r["u"] for r in rs]
        distinct = len(set(fr))
        cells.append(dict(key=f"{level}/{pid}", n=len(rs), frac=fr, distinct_frac=distinct,
                          frac_min=min(fr), frac_max=max(fr), frac_cv=cv(fr),
                          active_bins=active, mass_active_mean=st.mean(mass_act),
                          mass_active_cv=cv(mass_act),
                          mass_active_trivial=bool(abs(st.mean(mass_act) - 1.0) < 1e-9 and cv(mass_act) == 0.0),
                          v_mass=v_mass, v_rate=v_rate,
                          share_mass=(v_mass / tot if tot else None),
                          share_rate=(v_rate / tot if tot else None),
                          bins=bins,
                          rho_frac_cancel=(spearman(fr, cancel) if distinct > 1 else None),
                          rho_frac_u=(spearman(fr, uu) if distinct > 1 else None),
                          sigma=[[r["decomp"]["sigma_meas"] for r in rs]][0],
                          cancel=cancel, u=uu,
                          e2_frac_diff=[r.get("e2_frac_diff") for r in rs],
                          identity_residual_max=max(abs(sum(r["decomp"]["overs"]) / r["decomp"]["n"]
                                                       - r["decomp"]["frac"]) for r in rs)))

    out = dict(script="lab/s164b_analysis.py",
               declared="POST-HOC; arithmetic on s164 rows, no new measurement, no threshold changed",
               coded_slips=[
                   "identity_residual printed by s164 divided counts in twice; corrected here "
                   f"(max corrected residual {max(resid):.3e})",
                   "s164's e2_bit_identical counter used (x or 1)==0.0, which treats a 0.0 difference as "
                   f"falsy; corrected count is {e2_ident_fixed}/{len(ok)}"],
               n_rows=len(rows), n_ok=len(ok),
               identity_residual_max_corrected=max(resid) if resid else None,
               e2_bit_identical_corrected=e2_ident_fixed,
               e2_frac_diff_nonzero_rows=e2_frac_hits,
               e2_max_abs_diff=max([r.get("e2_max_abs_diff") or 0 for r in ok], default=None),
               cells=cells)
    json.dump(out, open(OUT, "w"), indent=1)
    print("rows", len(ok), "identity_resid_max", out["identity_residual_max_corrected"])
    print("E2 bit-identical", e2_ident_fixed, "/", len(ok), "frac-diff rows", e2_frac_hits)
    for c in cells:
        print("\n", c["key"], "distinct_frac", c["distinct_frac"], "frac", c["frac_min"], c["frac_max"],
              "cv", c["frac_cv"], "active", c["active_bins"], "mass_act_mean", c["mass_active_mean"],
              "trivial", c["mass_active_trivial"])
        print("   share_rate", c["share_rate"], "share_mass", c["share_mass"],
              "rho_cancel", c["rho_frac_cancel"], "rho_u", c["rho_frac_u"])
        for b in c["bins"]:
            print("   ", b["band"], "mass", b["mass_mean"], "mass_cv", b["mass_cv"],
                  "rate", b["rate_mean"], "rate_cv", b["rate_cv"], "rate_max", b["rate_max"])


if __name__ == "__main__":
    main()
