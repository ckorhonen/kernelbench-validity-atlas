#!/usr/bin/env python3
"""s159 — dimensionless recomputation of the extreme-tail consistency check (units-error test).

WHY: s157b (results/s157b_extreme_tail.json) compared an observed maximum residual in ABSOLUTE units
against sigma*sqrt(2 ln N) where sigma was inverted from the exceedance fraction in units of the GATE.
But the benchmark predicate at src/kernelbench/eval.py:804 is candidate-scaled: |C-R| <= g + g|C|. The
rho_ew column already normalises by (g + g|C|) elementwise, so frac and rho are in the same dimensionless
units and maxabs is not. If that is the explanation for L1/11's 62.4x, then recomputing BOTH sides in the
rho normalisation must put every defined cell in band, and the size of the discrepancy in the v1 arithmetic
must track the output scale of the cell (the (1+|C|) factor at the maximising element).

PREREG (frozen before the run; CPU only, committed artifacts only, no new measurement):
Inputs: lab/results/s110_band.jsonl (368 rows, 23 cells, 16 draws each; fields strict.rho_ew, strict.frac,
strict.maxabs, strict.total, ref_max_abs, label, op_class). s157b's v1 per-cell ratios are re-read from
lab/results/s157b_extreme_tail.json for comparison only, never recomputed from it.

Definitions:
 D1 dimensionless implied sigma: sigma_dim = 1 / inv_cdf(1 - frac/2), i.e. sigma expressed in units of the
    elementwise threshold (g + g|C|). Valid only for 0 < frac < 1.
 D2 dimensionless maximum: rho_ew is already max|C-R|/(g+g|C|) over elements, so the predicted extreme is
    sigma_dim * sqrt(2 ln N) and the consistency ratio is R_dim = rho_ew / that.
 D3 absolute-units ratio (v1): R_abs = maxabs / (sigma_gate * sqrt(2 ln N)) with sigma_gate = g/inv_cdf(1-frac/2).
 D4 conditioning number of the inversion: C_inv = d ln sigma / d ln frac = 2/z^2 at z = inv_cdf(1-frac/2).
 D5 implied output scale at the maximising element: S_impl = maxabs/(g*rho_ew) - 1, which must satisfy
    0 <= S_impl <= ref_max_abs for the units account to hold (the maximising element cannot exceed the
    largest reference output).

FROZEN VERDICT RULE (evaluated in this order):
 V1 UNITS_ERROR_CONFIRMED if (a) >= 14 of the 16 ratio-defined cells have median R_dim in [0.5, 2.0], AND
    (b) for every ratio-defined cell with ref_max_abs >= 10 the v1/v2 discrepancy factor median(R_abs/R_dim)
    is >= 5, AND (c) for every such cell 0 <= S_impl <= ref_max_abs on all 16 draws.
    UNITS_ERROR_NOT_CONFIRMED otherwise (report which clause failed).
 V2 (dissociation, independent of V1) FRAC_BULK_MOVES_TAIL_STABLE if on the 5 mixed cells the median
    frac_cv/cv_sample >= 10 AND the median R_dim CV <= 0.20; DISSOCIATION_ABSENT otherwise; reported per cell.
 V3 (s157b relabel) if V1 fires, s157b's tail_verdict EXTREME_TAIL_INCONSISTENT is a DENOMINATOR/UNITS
    defect and its secondary reading EXTREME_TAIL_CONSISTENT_ON_DEFINED_CELLS is superseded by the
    dimensionless result. Recorded as relabel only; s157b's file is not edited.

Declared non-claims: sigma is still inverted from frac, so V1 is a consistency check between two tails of the
same distribution under the benchmark's own normalisation, not an independent prediction (the independent
prediction needs the measured operand scale and is the next GPU leg). Gaussian bulk assumed, stated not
tested. One seed family, sm_120, rev 423217d, 16 draws per cell.

Outputs: lab/results/s159_dimensionless_tail.json
"""
import json
import math
import os
import statistics as st
from collections import defaultdict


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


RES = _kb_res_dir(HERE)
OUT = os.path.join(RES, "s159_dimensionless_tail.json")
GATE = 1e-4
ND = st.NormalDist()


def z_from_frac(frac):
    if not (0.0 < frac < 1.0):
        return None
    z = ND.inv_cdf(1.0 - frac / 2.0)
    return z if z > 0 else None


rows = [json.loads(l) for l in open(os.path.join(RES, "s110_band.jsonl")) if l.strip()]
cells = defaultdict(list)
for r in rows:
    cells[(r["level"], r["problem_id"])].append(r)

v1 = json.load(open(os.path.join(RES, "s157b_extreme_tail.json")))
v1_by_key = {c["key"]: c for c in v1["cells"]}

per_cell = []
for k in sorted(cells):
    v = cells[k]
    key = f"{k[0]}/{k[1]}"
    r_dim, r_abs, conds, s_impls = [], [], [], []
    for x in v:
        s = x.get("strict") or {}
        N, f, m, rho = s.get("total"), s.get("frac"), s.get("maxabs"), s.get("rho_ew")
        if not N or f is None or m is None or rho is None or N <= 1:
            continue
        z = z_from_frac(f)
        if not z:
            continue
        pred_dim = (1.0 / z) * math.sqrt(2 * math.log(N))
        if pred_dim > 0:
            r_dim.append(rho / pred_dim)
            r_abs.append(m / (GATE / z * math.sqrt(2 * math.log(N))))
            conds.append(2.0 / (z * z))
            if rho > 0:
                s_impls.append(m / (GATE * rho) - 1.0)
    refmax = next((x.get("ref_max_abs") for x in v if x.get("ref_max_abs") is not None), None)
    n_draws = len(v)
    k_ex = sum(1 for x in v if ((x.get("strict") or {}).get("rho_ew") or 0) > 1.0)
    rate = k_ex / n_draws if n_draws else None
    fr = [x["strict"]["frac"] for x in v if x.get("strict") and x["strict"].get("frac") is not None]
    Ns = [x["strict"]["total"] for x in v if x.get("strict") and x["strict"].get("total")]
    pbar = (sum(fr) / len(fr)) if fr else None
    Nbar = st.mean(Ns) if Ns else None
    cv_sample = math.sqrt((1 - pbar) / (pbar * Nbar)) if pbar and Nbar and 0 < pbar < 1 else None
    frac_cv = (st.pstdev(fr) / st.mean(fr)) if len(fr) > 1 and st.mean(fr) > 0 else None
    ratio_disp = (st.pstdev(r_dim) / st.mean(r_dim)) if len(r_dim) > 1 and st.mean(r_dim) else None
    s_viol = [s for s in s_impls if refmax is not None and not (0.0 <= s <= refmax)]
    v1cell = v1_by_key.get(key, {})
    per_cell.append(dict(
        key=key, name=v[0]["name"], op_class=v[0]["op_class"], label=v[0]["label"],
        n_draws=n_draws, rate=rate, mixed=bool(rate is not None and 0 < rate < 1),
        ref_max_abs=refmax,
        n_ratio_defined=len(r_dim),
        R_dim_median=(st.median(r_dim) if r_dim else None),
        R_dim_min=(min(r_dim) if r_dim else None),
        R_dim_max=(max(r_dim) if r_dim else None),
        R_dim_cv=ratio_disp,
        R_abs_median=(st.median(r_abs) if r_abs else None),
        discrepancy_factor=((st.median(r_abs) / st.median(r_dim)) if r_dim and st.median(r_dim) else None),
        conditioning_median=(st.median(conds) if conds else None),
        S_impl_min=(min(s_impls) if s_impls else None),
        S_impl_max=(max(s_impls) if s_impls else None),
        S_impl_violations=len(s_viol),
        frac_cv=frac_cv, cv_sample=cv_sample,
        frac_overdispersion=((frac_cv / cv_sample) if frac_cv and cv_sample else None),
        v1_R_median=v1cell.get("ratio_median"),
        v1_verdict=v1cell.get("over_dispersed"),
    ))

defined = [c for c in per_cell if c["R_dim_median"] is not None]
in_band = [c for c in defined if 0.5 <= c["R_dim_median"] <= 2.0]
scaled = [c for c in defined if c["ref_max_abs"] is not None and c["ref_max_abs"] >= 10.0]
clause_a = len(in_band) >= 14
clause_b = bool(scaled) and all((c["discrepancy_factor"] or 0) >= 5.0 for c in scaled)
clause_c = bool(scaled) and all(c["S_impl_violations"] == 0 for c in scaled)

if clause_a and clause_b and clause_c:
    units_verdict = "UNITS_ERROR_CONFIRMED"
else:
    units_verdict = "UNITS_ERROR_NOT_CONFIRMED"

mixed = [c for c in per_cell if c["mixed"]]
mixed_with = [c for c in mixed if c["frac_overdispersion"] is not None and c["R_dim_cv"] is not None]
if mixed_with:
    med_over = st.median([c["frac_overdispersion"] for c in mixed_with])
    med_rdim_cv = st.median([c["R_dim_cv"] for c in mixed_with])
    dissoc = "FRAC_BULK_MOVES_TAIL_STABLE" if (med_over >= 10.0 and med_rdim_cv <= 0.20) else "DISSOCIATION_ABSENT"
else:
    med_over = med_rdim_cv = None
    dissoc = "DISSOCIATION_ABSENT"

out = dict(
    script="lab/s159_dimensionless_tail.py",
    prereg="docstring, frozen before run",
    gate=GATE,
    n_rows=len(rows), n_cells=len(per_cell),
    units_verdict=units_verdict,
    clauses=dict(a_in_band=f"{len(in_band)}/{len(defined)}", a_fired=clause_a,
                 b_scaled_cells=[c["key"] for c in scaled], b_fired=clause_b, c_fired=clause_c),
    n_ratio_defined=len(defined), n_in_band=len(in_band),
    dissociation_verdict=dissoc,
    mixed_median_frac_overdispersion=med_over,
    mixed_median_R_dim_cv=med_rdim_cv,
    s157b_relabel=dict(
        superseded_verdict=v1.get("tail_verdict"),
        superseded_secondary=(v1.get("post_hoc_denominator") or {}).get("secondary_verdict"),
        reason="v1 compared a gate-unit sigma against an absolute-unit maximum; the benchmark predicate is "
               "candidate-scaled so rho_ew and frac are the same units and maxabs is not."),
    cells=per_cell,
)
with open(OUT, "w") as f:
    json.dump(out, f, indent=1)

print(f"UNITS_VERDICT {units_verdict} clauses a={clause_a} b={clause_b} c={clause_c}")
print(f"in_band {len(in_band)}/{len(defined)}")
for c in defined:
    print(f"{c['key']:>7} {c['op_class'][:14]:<14} rate={c['rate']:.3f} refmax={c['ref_max_abs']} "
          f"R_dim={c['R_dim_median']:.3f} R_abs={c['R_abs_median']:.2f} disc={c['discrepancy_factor']:.1f} "
          f"cond={c['conditioning_median']:.3f} S={c['S_impl_min']:.1f}-{c['S_impl_max']:.1f} viol={c['S_impl_violations']}")
print(f"DISSOCIATION {dissoc} med_over={med_over} med_R_dim_cv={med_rdim_cv}")
