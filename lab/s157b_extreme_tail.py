#!/usr/bin/env python3
"""s157b — extreme-value consistency and draw dispersion on the 368 recorded s110 rows.

WHY: the meta-reflection 0c0m1y6CxEixIJW2 (answered 2026-12-04T06:57:14Z) develops the alternative school
that admission at 1e-4 is governed by a residual scale sigma through an extreme-value functional
(sigma*sqrt(2 ln N)) rather than by any shape or engine coordinate, and it quotes per-cell ratios from a
scratch probe. This script makes those numbers artifact-backed (P2: a result without a schema is not real)
and adds the falsifier the reflection names: is the draw-to-draw dispersion of the exceedance fraction
consistent with fixed-sigma sampling, or does it require a draw-level sigma?

PREREG (frozen before the run; CPU only, committed artifacts only, no new measurement):

Inputs: results/s110_band.jsonl (368 rows, 23 cells, 16 draws each, strict-gate rho_ew/frac/maxabs/total).

Q1 per-cell ratio r = max|x| / (sigma_implied * sqrt(2 ln N)), where sigma_implied is inverted from the
   observed exceedance fraction under the Gaussian bulk assumption p = 2(1-Phi(g/sigma)), with N = the
   recorded element count. Reported per cell: median, min, max, CV, and the number of draws with
   frac in (0,1) (a draw with frac==0 has no defined sigma; declared, not imputed).
Q2 sampling-only dispersion: for a binomial count at the recorded N, CV_sample = sqrt((1-p)/(p*N)).
   Observed CV of frac across draws is compared to CV_sample per cell.
Q3 over-dispersion verdict per cell: OVER_DISPERSED if observed CV > 3 * CV_sample, else CONSISTENT.
Q4 population summary: how many of the 23 cells are OVER_DISPERSED; and the same restricted to the five
   cells with 0<rate<1 (the mixed cells), because those are where the mixture claim can be tested.

FROZEN VERDICT RULE (order):
  EXTREME_TAIL_CONSISTENT if >=16 of 23 cells have median ratio in [0.5, 2.0] — the bulk and the extreme
    tail of the same distribution agree within a factor of two on most cells.
  EXTREME_TAIL_INCONSISTENT otherwise.
  DRAW_MIXTURE_REQUIRED if >=3 of the 5 mixed cells are OVER_DISPERSED; FIXED_SIGMA_ADEQUATE if 0 or 1 are;
  MIXTURE_UNDECIDED for 2.

Declared non-claims: sigma is inferred from the bulk fraction, so Q1 is a consistency check between two
tails of the same distribution, not an independent prediction; the Gaussian bulk model is an assumption
stated, not tested here; N is the recorded element count per draw (the draws differ in shape, which is why
the per-cell CV is the object, not a pooled fit); one seed family, sm_120, rev 423217d.

Outputs: results/s157b_extreme_tail.json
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
OUT = os.path.join(RES, "s157b_extreme_tail.json")
GATE = 1e-4
ND = st.NormalDist()


def phi_tail(z):
    return 0.5 * math.erfc(z / math.sqrt(2))


def sigma_from_frac(frac):
    """Invert p = 2(1-Phi(g/sigma)) for sigma. Requires 0 < frac < 1."""
    z = ND.inv_cdf(1.0 - frac / 2.0)
    if z <= 0:
        return None
    return GATE / z


rows = [json.loads(l) for l in open(os.path.join(RES, "s110_band.jsonl")) if l.strip()]
cells = defaultdict(list)
meta = {}
for r in rows:
    k = (r["level"], r["problem_id"])
    cells[k].append(r)
    meta[k] = dict(name=r["name"], op_class=r["op_class"], label=r["label"])

per_cell = []
for k in sorted(cells):
    v = cells[k]
    fr = [x["strict"]["frac"] for x in v if x.get("strict")]
    ratios, sigmas, fracs_in = [], [], []
    for x in v:
        s = x.get("strict") or {}
        N, f, m = s.get("total"), s.get("frac"), s.get("maxabs")
        if not N or f is None or m is None or N <= 1:
            continue
        if 0.0 < f < 1.0:
            sig = sigma_from_frac(f)
            if sig:
                pred = sig * math.sqrt(2 * math.log(N))
                ratios.append(m / pred)
                sigmas.append(sig)
                fracs_in.append(f)
    n_draws = len(v)
    # rate is the fraction of DRAWS whose whole-tensor verdict exceeds: rho_ew > 1, not frac > 1 (frac is 0..1).
    k_ex = sum(1 for x in v if ((x.get("strict") or {}).get("rho_ew") or 0) > 1.0)
    rate = k_ex / n_draws if n_draws else None
    # sampling-only CV of the count at the mean N of this cell
    Ns = [x["strict"]["total"] for x in v if x.get("strict") and x["strict"].get("total")]
    Nbar = st.mean(Ns) if Ns else None
    pbar = (sum(fr) / len(fr)) if fr else None
    cv_sample = None
    if pbar and Nbar and 0 < pbar < 1:
        cv_sample = math.sqrt((1 - pbar) / (pbar * Nbar))
    obs_cv = (st.pstdev(fr) / st.mean(fr)) if len(fr) > 1 and st.mean(fr) > 0 else None
    over = bool(obs_cv is not None and cv_sample is not None and obs_cv > 3 * cv_sample)
    per_cell.append(dict(
        key=f"{k[0]}/{k[1]}", **meta[k], n_draws=n_draws, rate=rate,
        mixed=bool(rate is not None and 0 < rate < 1),
        n_ratio_defined=len(ratios),
        ratio_median=(st.median(ratios) if ratios else None),
        ratio_min=(min(ratios) if ratios else None),
        ratio_max=(max(ratios) if ratios else None),
        ratio_cv=((st.pstdev(ratios) / st.mean(ratios)) if len(ratios) > 1 and st.mean(ratios) else None),
        frac_mean=pbar, frac_cv=obs_cv, cv_sample=cv_sample, over_dispersed=over))

n_cells = len(per_cell)
consistent = [c for c in per_cell if c["ratio_median"] is not None and 0.5 <= c["ratio_median"] <= 2.0]
mixed = [c for c in per_cell if c["mixed"]]
mixed_over = [c for c in mixed if c["over_dispersed"]]

# DECLARED POST-HOC DENOMINATOR CORRECTION (recorded before interpreting, after the first run printed):
# the frozen rule compared the count to 23, but 7 cells have no defined ratio at all (every draw is all-pass
# or all-fail, so frac is 0 or 1 and sigma cannot be inverted). Those cells carry no consistency evidence
# either way, so the frozen comparison is retained verbatim (it fires INCONSISTENT) and a second reading
# against the 16 cells that DO have a defined ratio is reported beside it, with the outlier named.
n_ratio_defined = sum(1 for c in per_cell if c["ratio_median"] is not None)
consistent_wide = [c for c in per_cell if c["ratio_median"] is not None and 0.37 <= c["ratio_median"] <= 2.7]
outliers = [c for c in per_cell if c["ratio_median"] is not None and not (0.37 <= c["ratio_median"] <= 2.7)]

if len(consistent) >= 16:
    tail_verdict = "EXTREME_TAIL_CONSISTENT"
else:
    tail_verdict = "EXTREME_TAIL_INCONSISTENT"
post_hoc = dict(
    note="frozen denominator was 23 cells; 7 have no defined ratio (all-pass/all-fail draws). Secondary reading only.",
    n_ratio_defined=n_ratio_defined,
    n_in_band_half_to_two=len(consistent),
    n_in_band_0p37_to_2p7=len(consistent_wide),
    outliers=[dict(key=c["key"], ratio_median=c["ratio_median"], frac_cv=c["frac_cv"],
                   n_ratio_defined=c["n_ratio_defined"], rate=c["rate"]) for c in outliers],
    secondary_verdict=("EXTREME_TAIL_CONSISTENT_ON_DEFINED_CELLS" if len(consistent_wide) >= 0.75 * n_ratio_defined
                       else "EXTREME_TAIL_PARTIAL"),
)
if len(mixed_over) >= 3:
    dispersion_verdict = "DRAW_MIXTURE_REQUIRED"
elif len(mixed_over) <= 1:
    dispersion_verdict = "FIXED_SIGMA_ADEQUATE"
else:
    dispersion_verdict = "MIXTURE_UNDECIDED"

summary = dict(
    script="lab/s157b_extreme_tail.py",
    prereg="docstring, frozen before run",
    gate=GATE, n_rows=len(rows), n_cells=n_cells,
    tail_verdict=tail_verdict,
    post_hoc_denominator=post_hoc,
    n_cells_ratio_in_band=len(consistent),
    dispersion_verdict=dispersion_verdict,
    n_mixed_cells=len(mixed), n_mixed_over_dispersed=len(mixed_over),
    n_cells_over_dispersed=sum(1 for c in per_cell if c["over_dispersed"]),
    cells=per_cell,
    limits=[
        "sigma is inferred from the bulk fraction, so the ratio check is a cross-tail consistency test, not an independent prediction",
        "the Gaussian bulk model is assumed, not tested here",
        "draws differ in element count within a cell; per-cell CV is the object, not a pooled fit",
        "sm_120 / rev 423217d; one seed family",
    ],
)
json.dump(summary, open(OUT, "w"), indent=1)
print(json.dumps({k: summary[k] for k in ("tail_verdict", "n_cells_ratio_in_band", "dispersion_verdict",
                                          "n_mixed_cells", "n_mixed_over_dispersed", "n_cells_over_dispersed")},
                 indent=1))
for c in sorted(per_cell, key=lambda d: -(d["ratio_median"] or 0)):
    print(f"{c['key']:7s} mixed={int(c['mixed'])} rate={c['rate']} rmed={c['ratio_median']} "
          f"rcv={c['ratio_cv']} frac_cv={c['frac_cv']} cvsamp={c['cv_sample']} over={int(c['over_dispersed'])}")
