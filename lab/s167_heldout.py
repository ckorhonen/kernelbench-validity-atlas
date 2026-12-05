#!/usr/bin/env python3
"""s167 — held-out validation of the s166 tuple (strategic reflection xC5kWF9PQKlEx1uX step 3, owed two ticks).

WHY: s166 measured, at fixed shape with weights fixed, that max/sigma follows a power law in N (alpha 11.4 conv /
19.2 gemm) whose Gaussian functional under-predicts the observed max by a stable factor (1.74x conv / 1.54x gemm,
spread 1.25/1.12 over the whole span), and that sigma/threshold (.226 gemm / .092 conv) separates a population-rate
regime from an extremum-count regime. That is a tuple fitted on two cells. The deliverable the strategic plan asked
for is the tuple VALIDATED on tasks it was not fitted on: predict max/sigma and the regime for held-out tasks inside
a pre-declared band, with the weights recorded (s166's alt-weight control moved the level by 6.7/4.6 sigma, so the
level is weight-keyed and the factor is the only candidate transferable quantity).

PREREG (frozen before the run; committed before any row exists):

Held-out population (NOT in s166; s166 used L2/25 conv K=144 and L2/95 gemm K=8192):
 H1 conv: L2/32 Conv2d(64->128, k3) -> scale -> min over channel, declared input (64,64,256,256).
          Depth K = 64*3*3 = 576 (4x s166's conv depth). Output N at batch b = b*1*254*254.
          Batches [1,2,8,32,64]; batch 64 is the largest that keeps the fp64 conv intermediate at the 4.2 GB
          that s166 already ran at batch 128 on L2/25.
 H2 gemm: L2/40 Linear(4096->4096) -> scale -> residual add, declared input (16384,4096). Depth K = 4096
          (half s166's gemm depth). Output N at batch b = b*4096. Batches [1,2,8,32,128,512].

Design identical to s166 otherwise: ONE model instance per cell built under manual_seed(0) and reused for every
batch and draw (weights fixed by design, fingerprint sum|w| recorded); 8 draws per (cell,batch) with seeds 0..7,
inputs drawn from the task's declared shape with the batch dimension replaced, independently seeded per
(batch,draw) — NOT nested. Alt-weight control at the largest batch (second instance, seed 9999), fingerprint
recorded. Measured per row: reference output under harness-default flags (tf32 both), chunked fp64 anchor,
anchor self-check, sigma = rms(C-R64), maxabs, frac at g=1e-4 reference-scaled, rho_ew, N, block-rms CV over
4096-element blocks (stationarity), and timing (descriptive).

PRE-DECLARED PREDICTIONS AND BANDS (bars fixed before scoring; each has its own falsifier):

 P1 WITHIN-TASK EXTRAPOLATION. Fit ln(max/sigma) on ln N using the three LOWEST batches of each held-out cell
    (H1: 1,2,8; H2: 1,2,8), then predict the highest batch. Band: measured/predicted in [0.75, 1.35].
    FALSIFIER P1: the ratio falls outside the band on BOTH cells => the tuple has no within-task predictive power
    and ships as a measured table with no extrapolation claim.
 P2 CROSS-TASK SHAPE FACTOR (the bold transfer claim). s166 measured max/sigma = f*sqrt(2 ln N) with f = 1.74
    (conv) / 1.54 (gemm) and spread 1.25/1.12 over a 128x/1024x N span at fixed weights. Predict the held-out
    cells' max/sigma at their TWO largest batches from (family, N) alone: ms_hat = f_family*sqrt(2 ln N).
    Band: measured/predicted in [0.70, 1.40] (s165's measured within-family spread was up to 3.01x, so this is a
    real transfer test, not a restatement). Batch 1 of the gemm cell is EXCLUDED (s166 recorded a gemv-style
    engine at batch 1 with sigma 4.78e-8, a regime discontinuity declared as part of the operation coordinate).
    FALSIFIER P2: outside the band on >=3 of the 4 scored points => the shape factor is cell-keyed, not
    family-keyed, and the tuple ships the factor per task.
 P3 REGIME TRANSFER. Compute sigma/(g(1+rms|R64|)) pre-run from the measured sigma; if >= 0.15 predict
    POPULATION_RATE (frac roughly constant across the batch sweep, ratio max/min <= 2), if <= 0.12 predict
    EXTREMUM_COUNT (frac 0 at the smallest batches and <= 10 elements at the largest), else predict UNCERTAIN and
    do not score. FALSIFIER P3: predicted regime contradicted on BOTH cells => the sigma/threshold coordinate is
    not transferable and the regime column is measured-only.
 P4 WEIGHT-KEYING (control, declared): the alt-weight control row at the largest batch must fall outside the
    fixed-weight draw spread of that batch, otherwise the level is not weight-keyed here and P2's factor is being
    read on a cell where weights do not matter.

Supporting, declared not verdict-bearing: per-batch sigma, block-rms CV and implied kurtosis (does the stationary
field of s166 reproduce at 4x / 0.5x depth?), alpha from the full 5-6 batch sweep, implied N_eff table.

Declared non-claims: two held-out cells, one draw family per cell, sm_120, rev 423217d, harness-default
reference, the fp64 anchor is a chunked approximation, engine class may change with batch (recorded, not
controlled), E2 nondeterminism was killed 24/24 in s164 and is not retested.

Outputs: results/s167_heldout.jsonl, results/s167_summary.json
"""
import json
import math
import os
import signal
import statistics as st
import sys
import time

import torch

LAB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LAB)
import kb_draw  # noqa: E402

OUT = os.path.join(LAB, "results", "s167_heldout.jsonl")
SUM = os.path.join(LAB, "results", "s167_summary.json")
GATE = 1e-4
CHUNK = 1 << 22
BLOCK = 4096
ALARM = 420
WALL_CAP = 1500
NDRAW = 8
CELLS = [dict(level=2, pid=32, op="conv", batches=[1, 2, 8, 32, 64], depth=576,
              fit_batches=[1, 2, 8], pred_batch=64),
         dict(level=2, pid=40, op="gemm", batches=[1, 2, 8, 32, 128, 512], depth=4096,
              fit_batches=[1, 2, 8], pred_batch=512)]
REF_B = (True, True)
F_FAMILY = {"conv": 1.74, "gemm": 1.54}


class Timeout(Exception):
    pass


def _alarm(s, f):
    raise Timeout("task exceeded %ds" % ALARM)


signal.signal(signal.SIGALRM, _alarm)


def set_flags(mm, cc):
    torch.backends.cuda.matmul.allow_tf32 = bool(mm)
    torch.backends.cudnn.allow_tf32 = bool(cc)


def build_model(mod, seed):
    torch.manual_seed(seed)
    init = mod.get_init_inputs() if hasattr(mod, "get_init_inputs") else []
    m = mod.Model(*init).cuda().eval()
    wsum = 0.0
    for p in m.parameters():
        p.data = p.data.float()
        wsum += float(p.data.abs().sum().item())
    return m, wsum


def make_input(mod, batch, seed):
    """Draw the task's declared input shape with the batch dimension replaced, independently seeded."""
    torch.manual_seed(seed)
    ins = []
    for t in mod.get_inputs():
        if torch.is_tensor(t):
            shp = list(t.shape)
            shp[0] = batch
            ins.append(torch.rand(*shp))
        else:
            ins.append(t)
    return [x.cuda().float() if torch.is_tensor(x) else x for x in ins]


def stats(ref, anchor):
    rf, an = ref.detach().reshape(-1), anchor.detach().reshape(-1)
    n, i = rf.numel(), 0
    n_fail, mx, gmx, sq = 0, 0.0, 0.0, 0.0
    blocks = []
    cur_sq, cur_n = 0.0, 0
    while i < n:
        j = min(n, i + CHUNK)
        d = (rf[i:j].double() - an[i:j].double())
        ad = d.abs()
        bb = GATE + GATE * an[i:j].double().abs()
        n_fail += int((ad > bb).sum().item())
        mx = max(mx, float((ad / bb).max().item()))
        gmx = max(gmx, float(ad.max().item()))
        sq += float((d * d).sum().item())
        d2 = (d * d)
        pos = 0
        while pos < d2.numel():
            take = min(BLOCK - cur_n, d2.numel() - pos)
            cur_sq += float(d2[pos:pos + take].sum().item())
            cur_n += take
            pos += take
            if cur_n == BLOCK:
                blocks.append(math.sqrt(cur_sq / BLOCK))
                cur_sq, cur_n = 0.0, 0
        i = j
    if cur_n:
        blocks.append(math.sqrt(cur_sq / cur_n))
    sig = math.sqrt(sq / n)
    bmed = st.median(blocks) if blocks else None
    bcv = (st.pstdev(blocks) / st.mean(blocks)) if len(blocks) > 1 and st.mean(blocks) else None
    return dict(n=n, frac=n_fail / n, rho_ew=mx, maxabs=gmx, sigma_meas=sig,
                n_blocks=len(blocks), block_rms_cv=bcv,
                block_max_over_med=(max(blocks) / bmed if bmed else None))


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
    torch.cuda.init()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").close()
    t0 = time.time()
    rows = []
    with open(OUT, "a") as f:
        for cell in CELLS:
            mod, fname = kb_draw.load_task(cell["level"], cell["pid"])
            m, wsum = build_model(mod, 0)
            cell["task_file"] = fname
            cell["weight_fingerprint"] = wsum
            print("cell", cell["pid"], fname, "wsum %.6g" % wsum, flush=True)
            set_flags(*REF_B)
            for b in cell["batches"]:
                for d in range(NDRAW):
                    if time.time() - t0 > WALL_CAP:
                        f.write(json.dumps(dict(pid=cell["pid"], op=cell["op"], batch=b, draw=d,
                                                status="wall_capped")) + "\n")
                        f.flush()
                        continue
                    rec = dict(level=cell["level"], pid=cell["pid"], op=cell["op"], task_file=fname,
                               depth=cell["depth"], weight_fingerprint=wsum, batch=b, draw=d, seed=d,
                               status="ok", kind="fixed_weight")
                    try:
                        signal.alarm(ALARM)
                        ins = make_input(mod, b, d)
                        with torch.no_grad():
                            ref = m(*ins)
                        torch.cuda.synchronize()
                        t1 = time.time()
                        anchor = kb_draw.fp64_anchor(m, ins, chunk=16)
                        torch.cuda.synchronize()
                        rec["t_anchor_s"] = time.time() - t1
                        rec.update(stats(ref, anchor))
                        thr = GATE * (1.0 + math.sqrt(max(0.0, (anchor.double() ** 2).mean().item())))
                        rec["sig_thr"] = rec["sigma_meas"] / thr if thr else None
                        rec["n_over"] = int(round(rec["frac"] * rec["n"]))
                        del ref, anchor, ins
                        torch.cuda.empty_cache()
                        signal.alarm(0)
                    except Exception as e:  # noqa: BLE001
                        signal.alarm(0)
                        rec["status"] = "error"
                        rec["error"] = "%s: %s" % (type(e).__name__, e)
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    rows.append(rec)
                print("done %d batch %d %ds" % (cell["pid"], b, time.time() - t0), flush=True)
            # alt-weight control at largest batch
            mb, wb = build_model(mod, 9999)
            try:
                signal.alarm(ALARM)
                ins = make_input(mod, cell["batches"][-1], 0)
                with torch.no_grad():
                    ref = mb(*ins)
                anchor = kb_draw.fp64_anchor(mb, ins, chunk=16)
                ctl = dict(level=cell["level"], pid=cell["pid"], op=cell["op"], task_file=fname,
                           depth=cell["depth"], weight_fingerprint=wb, batch=cell["batches"][-1],
                           draw=0, seed=0, status="ok", kind="alt_weight")
                ctl.update(stats(ref, anchor))
                thr = GATE * (1.0 + math.sqrt(max(0.0, (anchor.double() ** 2).mean().item())))
                ctl["sig_thr"] = ctl["sigma_meas"] / thr if thr else None
                ctl["n_over"] = int(round(ctl["frac"] * ctl["n"]))
                del ref, anchor, ins
                torch.cuda.empty_cache()
                signal.alarm(0)
            except Exception as e:  # noqa: BLE001
                signal.alarm(0)
                ctl = dict(pid=cell["pid"], kind="alt_weight", status="error",
                           error="%s: %s" % (type(e).__name__, e))
            f.write(json.dumps(ctl) + "\n")
            f.flush()
            rows.append(ctl)
            print("alt-weight control %d %ds" % (cell["pid"], time.time() - t0), flush=True)
            del m, mb
            torch.cuda.empty_cache()

    # ---- scoring, frozen rules ----
    out = dict(script="lab/s167_heldout.py", prereg="docstring, frozen before run", gate=GATE,
               n_rows=len(rows), n_ok=sum(1 for r in rows if r.get("status") == "ok"), cells=[])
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
                          bcv=st.median([r["block_rms_cv"] for r in rr if r["block_rms_cv"]]),
                          n_draws=len(rr))
        # P1 within-task extrapolation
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
        # P2 cross-task shape factor
        f = F_FAMILY[cell["op"]]
        p2_pts = []
        for b in cell["batches"][-2:]:
            if b in per and not (cell["op"] == "gemm" and b == 1):
                p = per[b]
                pred = f * math.sqrt(2 * math.log(p["N"]))
                r = p["ms"] / pred
                p2_pts.append(dict(batch=b, N=p["N"], pred_ms=pred, meas_ms=p["ms"], ratio=r,
                                   in_band=(0.70 <= r <= 1.40)))
        # P3 regime
        p3 = None
        if per:
            sthr = st.median([p["sig_thr"] for p in per.values()])
            fr = [p["frac"] for p in per.values()]
            ov = [p["n_over"] for p in per.values()]
            if sthr >= 0.15:
                pred_reg, obs_reg = "POPULATION_RATE", (
                    "POPULATION_RATE" if (max(fr) / max(1e-12, min(fr)) <= 2 and min(fr) > 0) else "OTHER")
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
        out["cells"].append(dict(pid=cell["pid"], op=cell["op"], task_file=cell["task_file"],
                                 depth=cell["depth"], weight_fingerprint=cell["weight_fingerprint"],
                                 per_batch={str(k): v for k, v in per.items()},
                                 P1=p1, P2=p2_pts, P3=p3, P4=p4))
        print("cell", cell["pid"], "P1", p1 and round(p1["ratio"], 3),
              "P2", [round(x["ratio"], 3) for x in p2_pts], "P3", p3 and (p3["predicted"], p3["observed"]),
              flush=True)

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
    print("VERDICT", json.dumps(out["verdict"]), flush=True)


if __name__ == "__main__":
    main()
