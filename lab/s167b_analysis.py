#!/usr/bin/env python3
"""s167b — scoring pass for s167, run from the committed rows because the in-run scoring block was lost when
the ssh session ended (the 90 measured rows were written and are intact). The rules are copied verbatim from
s167_heldout.py's docstring and its scoring block, both committed at 54a4edc BEFORE any row existed; nothing
here is a new threshold. Stdlib only, no torch.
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


RES = os.path.join(LAB, "results")
ROWS = os.path.join(RES, "s167_heldout.jsonl")
SUM = os.path.join(RES, "s167_summary.json")
GATE = 1e-4
CELLS = [dict(level=2, pid=32, op="conv", batches=[1, 2, 8, 32, 64], depth=576,
              fit_batches=[1, 2, 8], pred_batch=64),
         dict(level=2, pid=40, op="gemm", batches=[1, 2, 8, 32, 128, 512], depth=4096,
              fit_batches=[1, 2, 8], pred_batch=512)]
F_FAMILY = {"conv": 1.74, "gemm": 1.54}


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
    rows = [json.loads(l) for l in open(ROWS)]
    out = dict(script="lab/s167b_analysis.py", prereg="rules verbatim from s167_heldout.py @54a4edc",
               note="scoring recomputed from committed rows after the in-run scoring block was lost to an ssh exit",
               gate=GATE, n_rows=len(rows), n_ok=sum(1 for r in rows if r.get("status") == "ok"), cells=[])
    for cell in CELLS:
        ok = [r for r in rows if r.get("pid") == cell["pid"] and r.get("kind") == "fixed_weight"
              and r.get("status") == "ok"]
        per = {}
        for b in cell["batches"]:
            rr = [r for r in ok if r["batch"] == b]
            if not rr:
                continue
            per[b] = dict(N=st.median([r["n"] for r in rr]),
                          ms=st.median([r["rho_ew"] for r in rr]),
                          ms_cv=(st.pstdev([r["rho_ew"] for r in rr]) / st.mean([r["rho_ew"] for r in rr])),
                          sigma=st.median([r["sigma_meas"] for r in rr]),
                          sig_thr=st.median([r["sig_thr"] for r in rr]),
                          frac=st.mean([r["frac"] for r in rr]),
                          n_over=st.median([r["n_over"] for r in rr]),
                          bcv=(st.median([r["block_rms_cv"] for r in rr if r.get("block_rms_cv")]) if any(r.get("block_rms_cv") for r in rr) else None),
                          n_draws=len(rr))
        fit = [per[b] for b in cell["fit_batches"] if b in per]
        p1 = None
        if len(fit) >= 3 and cell["pred_batch"] in per:
            xs = [math.log(p["N"]) for p in fit]
            ys = [math.log(p["ms"]) for p in fit]
            sl, ic, r2 = ols(xs, ys)
            tgt = per[cell["pred_batch"]]
            pred = math.exp(ic + sl * math.log(tgt["N"]))
            ratio = tgt["ms"] / pred
            p1 = dict(slope=sl, intercept=ic, r2=r2, pred_N=tgt["N"], pred_ms=pred,
                      meas_ms=tgt["ms"], ratio=ratio,
                      in_band=(0.75 <= ratio <= 1.35), band=[0.75, 1.35])
        f = F_FAMILY[cell["op"]]
        p2_pts = []
        for b in cell["batches"][-2:]:
            if b in per and not (cell["op"] == "gemm" and b == 1):
                p = per[b]
                pred = f * math.sqrt(2 * math.log(p["N"]))
                r = p["ms"] / pred
                p2_pts.append(dict(batch=b, N=p["N"], pred_ms=pred, meas_ms=p["ms"], ratio=r,
                                   in_band=(0.70 <= r <= 1.40)))
        p3 = None
        if per:
            sthr = st.median([p["sig_thr"] for p in per.values()])
            fr = [p["frac"] for p in per.values()]
            ov = [p["n_over"] for p in per.values()]
            if sthr >= 0.15:
                pred_reg = "POPULATION_RATE"
                obs_reg = "POPULATION_RATE" if (max(fr) / max(1e-12, min(fr)) <= 2 and min(fr) > 0) else "OTHER"
            elif sthr <= 0.12:
                pred_reg = "EXTREMUM_COUNT"
                obs_reg = "EXTREMUM_COUNT" if (ov[0] == 0 and ov[-1] <= 10) else "OTHER"
            else:
                pred_reg, obs_reg = "UNCERTAIN", "UNSCORED"
            p3 = dict(sig_thr=sthr, predicted=pred_reg, observed=obs_reg,
                      frac_per_batch=fr, over_per_batch=ov)
        ctl = [r for r in rows if r.get("pid") == cell["pid"] and r.get("kind") == "alt_weight"]
        ctl = ctl[0] if ctl else None
        p4 = None
        if ctl and ctl.get("status") == "ok":
            b = ctl["batch"]
            fixed = [r["rho_ew"] for r in ok if r["batch"] == b]
            mu = st.mean(fixed) if fixed else None
            sd = st.pstdev(fixed) if len(fixed) > 1 else None
            z = ((ctl["rho_ew"] - mu) / sd) if sd else None
            p4 = dict(batch=b, alt_ms=ctl["rho_ew"], fixed_mean=mu, fixed_sd=sd, z=z,
                      outside=(abs(z) > 2 if z is not None else None),
                      alt_fingerprint=ctl["weight_fingerprint"])
        out["cells"].append(dict(pid=cell["pid"], op=cell["op"], task_file=cell.get("task_file"),
                                 depth=cell["depth"], weight_fingerprint=cell.get("weight_fingerprint"),
                                 per_batch={str(k): v for k, v in per.items()},
                                 P1=p1, P2=p2_pts, P3=p3, P4=p4))
        print("cell", cell["pid"], "P1", p1 and round(p1["ratio"], 3),
              "P2", [round(x["ratio"], 3) for x in p2_pts], "P3", p3 and (p3["predicted"], p3["observed"]),
              "P4", p4 and round(p4["z"], 2) if p4 and p4["z"] is not None else None)

    p1s = [c["P1"]["in_band"] for c in out["cells"] if c["P1"]]
    p2all = [x["in_band"] for c in out["cells"] for x in c["P2"]]
    p3s = [c["P3"]["predicted"] == c["P3"]["observed"] for c in out["cells"] if c["P3"]]
    out["verdict"] = dict(
        P1=("P1_FAILS_BOTH" if p1s and not any(p1s) else
            "P1_EXTRAPOLATES" if all(p1s) else "P1_PARTIAL"),
        P2=("P2_FAMILY_KEYED" if p2all and sum(p2all) >= 3 and len(p2all) >= 4 else
            "P2_CELL_KEYED" if sum(p2all) <= 1 else "P2_PARTIAL"),
        P2_band_hits=[sum(p2all), len(p2all)],
        P3=("P3_TRANSFERS" if p3s and all(p3s) else "P3_FAILS_BOTH" if p3s and not any(p3s) else "P3_PARTIAL"),
        P4_controls=[c["P4"] and c["P4"]["outside"] for c in out["cells"] if c["P4"]])
    json.dump(out, open(SUM, "w"), indent=1)
    print("VERDICT", json.dumps(out["verdict"]))


if __name__ == "__main__":
    main()
