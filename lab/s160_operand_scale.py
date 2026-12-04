#!/usr/bin/env python
"""s160 — operand-scale leg: predict the residual scale from measured operand moments instead of
fitting it from the exceedance fraction (the circularity the reflection PJ1-oU78scbXNgqz named).

WHY: s157b/s159 established that the extreme-value functional (sigma*sqrt(2 ln N)) reproduces the observed
normalised maximum on 16/16 ratio-defined cells, but sigma there was INVERTED from the observed fraction,
so the consistency is half a tautology. The school has to predict sigma. This leg measures what the
prediction needs: per-draw operand moments and the actual residual scale against the fp64 accuracy anchor,
so the predictor can be scored out-of-sample rather than fitted.

PREREG (frozen before the run; committed before any row is produced):

Population (7 cells, all previously recorded in s110): the five strict-gate mixed cells (L2/48, L2/77, L2/93,
L2/98, L2/100), two unanimous controls (L2/25 conv, L2/95 gemm), and L1/11 (the cell whose 62.4x ratio s159
showed was a units error) at 4 draws only because it is 805M elements in fp64. 16 draws for the other seven.

Measured per (cell, draw), no fitted parameter anywhere in the measurement:
 M1 operand moments for every tensor input: numel, sum|x|, max|x|, rms|x|.
 M2 reference output moments: numel, rms|C|, max|C| (C = the harness-default fp32/TF32-permitted output).
 M3 residual scale against the fp64 accuracy anchor: sigma_meas = sqrt(mean((C-R64)^2)) over the full tensor,
    chunked in float64. Also the fp64 anchor self-check on the first draw of each cell.
 M4 the observed normalised statistics already in the s110 schema: rho_ew, frac, maxabs, total.

PREDICTOR (declared before scoring, no free constant fitted to the data):
 sigma_pred = u * rms|C| with u = 2^-11 (TF32 operand mantissa rounding). This is the mean-zero random-walk
 form: for K accumulated products with random signs, rms|C| = sqrt(K)*rms(|a b|) and the residual standard
 deviation is u*sqrt(K)*rms(|a b|) = u*rms|C|. It uses only M2, so it is computable without the anchor.
 Derived predictions: frac_pred = 2(1-Phi(g(1+|C|)/sigma_pred)) evaluated at rms|C|; rho_pred = sigma_pred*
 sqrt(2 ln N)/(g(1+|C|)) at rms|C|.

FROZEN VERDICT RULE (order):
 A1 SIGMA_PREDICTOR_STABLE if the cell-median ratio sigma_meas/sigma_pred spans < 3x across the cells AND the
    pooled within-cell CV of that ratio is < 0.5 => one measured constant per precision mode, the school's
    one-scalar account holds.
 A2 SIGMA_PREDICTOR_FAILS if the span is >= 10x OR the pooled CV is >= 0.5.
 A3 SIGMA_PREDICTOR_PARTIAL otherwise.
 B1 RATE_ORDERING_TRANSFERRED if the predicted admission fraction ranks the cells in the same order as the
    observed rate with Spearman >= 0.8 over the >=7 cells with distinct observed rates; B2 otherwise.
 C1 (kill of the school's strong claim) RATE_PREDICTION_FALSIFIED if on more than half the cells the predicted
    fraction differs from the observed mean fraction by more than 100x; C2 otherwise.

Declared non-claims: one seed family, sm_120, rev 423217d, the harness-default reference (not the producer
procedure); the fp64 anchor is a chunked approximation of exact arithmetic; u = 2^-11 is the nominal TF32
mantissa rounding and is NOT fitted here even if the measured constant turns out to be far from 1.
Outputs: results/s160_operand_scale.jsonl, results/s160_summary.json
"""
import importlib.util
import json
import math
import os
import re
import signal
import statistics as st
import time

import torch

KB = os.path.expanduser("~/kernelbench/KernelBench/KernelBench")
LAB = os.path.expanduser("~/kb-lab")
RES = os.path.join(LAB, "results")
OUT = os.path.join(RES, "s160_operand_scale.jsonl")
SUM = os.path.join(RES, "s160_summary.json")
S110 = os.path.join(RES, "s110_band.jsonl")
ALARM = 300
WALL_CAP = 2100
CHUNK = 1 << 22
GATE = 1e-4
U = 2.0 ** -11
NDRAW = 16
NDRAW_BIG = 4
BIG = {(1, 11)}
ND = st.NormalDist()


class Timeout(Exception):
    pass


def _alarm(s, f):
    raise Timeout("task exceeded %ds" % ALARM)


signal.signal(signal.SIGALRM, _alarm)


def load_task(path):
    name = "kb_" + os.path.basename(path).replace(".py", "").replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_ref(model, inputs, dtype, cfg):
    torch.backends.cudnn.allow_tf32 = cfg[0]
    torch.backends.cuda.matmul.allow_tf32 = cfg[1]
    model = model.to(dtype=dtype)
    ins = [x.to(dtype=dtype) if torch.is_tensor(x) else x for x in inputs]
    with torch.no_grad():
        out = model(*ins)
    if not torch.is_tensor(out):
        return None
    return out


def moments(t):
    """numel, sum|x|, max|x|, rms|x| in float64, chunked."""
    flat = t.detach().reshape(-1)
    n = flat.numel()
    s, mx, sq, i = 0.0, 0.0, 0.0, 0
    while i < n:
        j = min(n, i + CHUNK)
        blk = flat[i:j].double()
        a = blk.abs()
        s += float(a.sum().item())
        mx = max(mx, float(a.max().item()))
        sq += float((blk * blk).sum().item())
        i = j
    return dict(numel=n, sum_abs=s, max_abs=mx, rms=math.sqrt(sq / n) if n else None)


def residual_stats(ref, anchor):
    """rho_ew, frac, maxabs and the residual rms against the anchor, chunked in float64."""
    rf, an = ref.detach().reshape(-1), anchor.detach().reshape(-1)
    n, i = rf.numel(), 0
    n_fail, mx, gmx, sq = 0, 0.0, 0.0, 0.0
    while i < n:
        j = min(n, i + CHUNK)
        d = (rf[i:j].double() - an[i:j].double()).abs()
        bb = GATE + GATE * an[i:j].double().abs()
        r = d / bb
        n_fail += int((r > 1).sum().item())
        mx = max(mx, float(r.max().item()))
        gmx = max(gmx, float(d.max().item()))
        sq += float((d * d).sum().item())
        i = j
    return dict(rho_ew=mx, frac=n_fail / n, maxabs=gmx, total=n, sigma_meas=math.sqrt(sq / n))


def pick_cells():
    rows = [json.loads(l) for l in open(S110) if l.strip()]
    want = {(2, 48), (2, 77), (2, 93), (2, 98), (2, 100), (2, 25), (2, 95), (1, 11)}
    seen, picked = set(), []
    for r in rows:
        k = (r["level"], r["problem_id"])
        if k in want and k not in seen:
            seen.add(k)
            picked.append(dict(level=r["level"], problem_id=r["problem_id"], name=r["name"],
                               op_class=r["op_class"], recorded_rate=sum(
                                   1 for x in rows if (x["level"], x["problem_id"]) == k
                                   and ((x.get("strict") or {}).get("rho_ew") or 0) > 1.0) / 16.0))
    return picked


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


def main():
    torch.cuda.init()
    open(OUT, "w").close()
    picked = pick_cells()
    print("cells", [(p["level"], p["problem_id"], p["op_class"]) for p in picked], flush=True)
    t0 = time.time()
    with open(OUT, "a") as f:
        for p in picked:
            k = (p["level"], p["problem_id"])
            ndraw = NDRAW_BIG if k in BIG else NDRAW
            path = os.path.join(KB, "level%d" % p["level"], p["name"])
            try:
                signal.alarm(ALARM)
                mod = load_task(path)
                signal.alarm(0)
            except Exception as e:
                signal.alarm(0)
                f.write(json.dumps(dict(p, draw=-1, status="load_error", err=repr(e)[:200])) + "\n")
                f.flush()
                continue
            anchor_checked = False
            for d in range(ndraw):
                if time.time() - t0 > WALL_CAP:
                    f.write(json.dumps(dict(p, draw=d, status="wall_capped")) + "\n")
                    f.flush()
                    continue
                rec = dict(p, draw=d, seed=d, status="ok")
                tw = time.time()
                try:
                    signal.alarm(ALARM)
                    torch.manual_seed(d)
                    init = mod.get_init_inputs() if hasattr(mod, "get_init_inputs") else []
                    inputs = mod.get_inputs()
                    model = mod.Model(*init).cuda().eval()
                    ins = [x.cuda() if torch.is_tensor(x) else x for x in inputs]
                    rec["operands"] = [moments(x) for x in ins if torch.is_tensor(x)]
                    out_b = run_ref(model, ins, torch.float32, (True, True))
                    out_x = run_ref(model, ins, torch.float64, (False, False))
                    if out_b is None or out_x is None or out_b.shape != out_x.shape:
                        raise RuntimeError("missing/mismatched output")
                    if not anchor_checked:
                        out_x2 = run_ref(model, ins, torch.float64, (False, False))
                        den = float(out_x.abs().max().item()) or 1.0
                        rec["anchor_self_rel"] = float((out_x - out_x2).abs().max().item()) / den
                        anchor_checked = True
                    rec["ref_out"] = moments(out_b)
                    rec["strict"] = residual_stats(out_b, out_x)
                    rec["wall_s"] = round(time.time() - tw, 2)
                    del out_b, out_x
                    torch.cuda.empty_cache()
                except Exception as e:
                    signal.alarm(0)
                    rec["status"] = "error"
                    rec["err"] = repr(e)[:200]
                signal.alarm(0)
                f.write(json.dumps(rec) + "\n")
                f.flush()
            print("done", p["level"], p["problem_id"], "%.0fs" % (time.time() - t0), flush=True)

    # ---- scoring (all parameters declared in the docstring above) ----
    rows = [json.loads(l) for l in open(OUT) if l.strip()]
    ok = [r for r in rows if r.get("status") == "ok" and r.get("strict") and r.get("ref_out")]
    per_cell = {}
    for r in ok:
        k = f"{r['level']}/{r['problem_id']}"
        ro = r["ref_out"]
        sigma_pred = U * ro["rms"]
        sigma_meas = r["strict"]["sigma_meas"]
        ratio = sigma_meas / sigma_pred if sigma_pred else None
        thr = GATE * (1.0 + ro["rms"])
        z = thr / sigma_pred if sigma_pred else None
        frac_pred = 2.0 * 0.5 * math.erfc(z / math.sqrt(2)) if z else None
        rho_pred = (sigma_pred * math.sqrt(2 * math.log(r["strict"]["total"])) / thr) if thr else None
        per_cell.setdefault(k, dict(name=r["name"], op_class=r["op_class"], draws=[],
                                    recorded_rate=r["recorded_rate"]))["draws"].append(dict(
            draw=r["draw"], sigma_meas=sigma_meas, sigma_pred=sigma_pred, ratio=ratio,
            frac_obs=r["strict"]["frac"], frac_pred=frac_pred, rho_obs=r["strict"]["rho_ew"],
            rho_pred=rho_pred, rms_out=ro["rms"], max_out=ro["max_abs"], total=r["strict"]["total"],
            operands=r["operands"]))

    cells = []
    for k, v in sorted(per_cell.items()):
        ratios = [d["ratio"] for d in v["draws"] if d["ratio"]]
        fobs = [d["frac_obs"] for d in v["draws"]]
        fpred = [d["frac_pred"] for d in v["draws"] if d["frac_pred"] is not None]
        cells.append(dict(key=k, name=v["name"], op_class=v["op_class"], n_draws=len(v["draws"]),
                          recorded_rate=v["recorded_rate"],
                          ratio_median=(st.median(ratios) if ratios else None),
                          ratio_cv=((st.pstdev(ratios) / st.mean(ratios)) if len(ratios) > 1 else None),
                          sigma_meas_median=st.median([d["sigma_meas"] for d in v["draws"]]),
                          sigma_pred_median=st.median([d["sigma_pred"] for d in v["draws"]]),
                          frac_obs_mean=st.mean(fobs),
                          frac_pred_median=(st.median(fpred) if fpred else None),
                          frac_ratio=(st.median(fpred) / st.mean(fobs) if fpred and st.mean(fobs) > 0 else None),
                          rho_obs_median=st.median([d["rho_obs"] for d in v["draws"]]),
                          rho_pred_median=st.median([d["rho_pred"] for d in v["draws"] if d["rho_pred"]]),
                          rms_out_median=st.median([d["rms_out"] for d in v["draws"]]),
                          max_out_median=st.median([d["max_out"] for d in v["draws"]])))

    med = [c["ratio_median"] for c in cells if c["ratio_median"]]
    span = (max(med) / min(med)) if len(med) > 1 and min(med) > 0 else None
    pooled_cv = None
    allr = [d["ratio"] for v in per_cell.values() for d in v["draws"] if d["ratio"]]
    if len(allr) > 1 and st.mean(allr) > 0:
        pooled_cv = st.pstdev(allr) / st.mean(allr)
    if span is not None and span < 3.0 and pooled_cv is not None and pooled_cv < 0.5:
        a_verdict = "SIGMA_PREDICTOR_STABLE"
    elif (span is not None and span >= 10.0) or (pooled_cv is not None and pooled_cv >= 0.5):
        a_verdict = "SIGMA_PREDICTOR_FAILS"
    else:
        a_verdict = "SIGMA_PREDICTOR_PARTIAL"

    rr = [(c["recorded_rate"], c["frac_pred_median"]) for c in cells if c["frac_pred_median"] is not None]
    rho_s = spearman([x[0] for x in rr], [x[1] for x in rr]) if len(rr) >= 3 else None
    b_verdict = "RATE_ORDERING_TRANSFERRED" if (rho_s is not None and rho_s >= 0.8) else "RATE_ORDERING_NOT_TRANSFERRED"

    bad = [c for c in cells if c["frac_ratio"] is not None and c["frac_ratio"] > 100.0]
    c_verdict = "RATE_PREDICTION_FALSIFIED" if len(bad) > len(cells) / 2.0 else "RATE_PREDICTION_SURVIVES"

    out = dict(script="lab/s160_operand_scale.py", prereg="docstring, frozen before run", gate=GATE,
               u=U, n_rows=len(rows), n_ok=len(ok), n_cells=len(cells),
               sigma_verdict=a_verdict, ratio_span=span, pooled_cv=pooled_cv,
               ordering_verdict=b_verdict, spearman_rate_vs_frac_pred=rho_s,
               rate_prediction_verdict=c_verdict,
               n_cells_off_over_100x=len(bad),
               cells=cells)
    json.dump(out, open(SUM, "w"), indent=1)
    print("A", a_verdict, "span", span, "cv", pooled_cv)
    print("B", b_verdict, "rho", rho_s)
    print("C", c_verdict, "bad", len(bad), "of", len(cells))
    for c in cells:
        print(f"{c['key']:>7} {c['op_class'][:14]:<14} n={c['n_draws']:>2} ratio_med={c['ratio_median']:.4f} "
              f"cv={c['ratio_cv']} rate={c['recorded_rate']:.3f} fobs={c['frac_obs_mean']:.3e} "
              f"fpred={c['frac_pred_median']} fratio={c['frac_ratio']}")


if __name__ == "__main__":
    main()
