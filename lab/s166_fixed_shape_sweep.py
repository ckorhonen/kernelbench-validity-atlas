#!/usr/bin/env python3
"""s166 — fixed-shape within-family N sweep: separate N from shape by varying batch on one kernel with
the weights held identical, and measure whether the residual extremum is exchangeable in the element
count (max/sigma ~ sqrt(2 ln N)) or set by the operation's accumulation/patch structure (flat in N, with
a spatially non-stationary residual field).

WHY: s165 tested max/sigma against ln N across cells and returned MIXED, but its N spans were also shape
spans, so N and shape were not separated; the strategic reflection xC5kWF9PQKlEx1uX's change-course trigger
("N explains it and the functional is reproduced") could not fire at that power, because the Gaussian
functional moves only ~1.09x over a 16x N span while median draw CVs are 0.10-0.23. The decisive design is
one kernel, one weight set, one accumulation depth, batch varied: N moves, everything else does not.

PREREG (frozen before the run; committed before any row exists):

Population: L2/25 (conv, Conv2d->min-over-channel->tanh->tanh; accumulation depth K=16*3*3=144) with batch
in [1,2,8,32,128], and L2/95 (gemm, Linear->AvgPool1d->GELU->scale->max-over-dim; K=8192) with batch in
[1,2,8,32,128,512,1024]. 8 draws per (cell,batch), seeds 0..7, inputs drawn with the task's own generator
shape (torch.rand of the task's declared shape with batch replaced), independently per (batch,draw) — NOT
nested, so a monotone increase is not built in by construction.

WEIGHTS FIXED BY DESIGN: one model instance per cell, built once under manual_seed(0), reused for every
batch and draw. Weight fingerprint (sum|w|) recorded once per cell. CONTROL (declared): at the largest
batch, one extra draw with a second model instance built from seed 9999 — if that row's max/sigma moves
outside the draw spread of the fixed-weight rows, the weights are a live covariate and the sweep is
declared confounded.

Measured per (cell,batch,draw), no fitted parameter:
 M1 reference output under the harness-default flags (tf32 both), chunked fp64 anchor, anchor self-check.
 M2 sigma_meas = rms(C-R64), maxabs, frac at g=1e-4 (reference-scaled), rho_ew, output numel N.
 M3 block structure of the residual field: rms of |C-R64| in consecutive blocks of 4096 elements;
    reported as CV of block rms, max/median block rms, and the share of squared residual carried by the
    top 1% of blocks. This is the direct test of "patch/accumulation structure": a stationary field has
    block-rms CV ~ 1/sqrt(4096) ~ .016; a patch field does not.
 M4 timing of the reference call (descriptive only).

FROZEN VERDICT RULE, per cell, evaluated in order (bars set before scoring):
 K0 INSUFFICIENT if fewer than 4 distinct batches completed; no cross-N claim for that cell.
 E1 EXCHANGEABLE_IN_N if the OLS slope of max/sigma on ln N is within [0.6,1.4] x the Gaussian slope
    1/sqrt(2 ln N_mid) AND R^2 >= 0.8 AND the implied max/sigma at N=1 is <= 2.0 (half-normal range).
 E2 PATCH_STRUCTURED if |slope| < 0.4 x the Gaussian slope (flat within the pre-declared band) OR the
    implied max/sigma at N=1 exceeds 2.0 while R^2 < 0.5.
 E3 MIXED otherwise.
 Aggregate: GLOBAL_<route> if both cells route the same; PER_CELL otherwise, and then the deliverable is
 the per-cell map with no cross-family law claimed.

Supporting, declared not verdict-bearing: block-rms CV and top-1%-block share per cell (the mechanism
reading); frac vs N; implied N_eff = exp((max/sigma)^2/2) per batch, reported as a table because it is
weakly identifiable (a 100x error moves the functional 1.4x).

Declared non-claims: two cells, sm_120, rev 423217d, harness-default reference, one seed family per cell,
engine class may change with batch (cudnn algo selection depends on batch — recorded as part of the
operation coordinate, not controlled), the fp64 anchor is a chunked approximation, E2 nondeterminism was
killed 24/24 in s164 and is not retested here.

Outputs: results/s166_fixed_shape_sweep.jsonl, results/s166_summary.json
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

OUT = os.path.join(LAB, "results", "s166_fixed_shape_sweep.jsonl")
SUM = os.path.join(LAB, "results", "s166_summary.json")
GATE = 1e-4
CHUNK = 1 << 22
BLOCK = 4096
ALARM = 420
WALL_CAP = 1500
NDRAW = 8
CELLS = [dict(level=2, pid=25, op="conv", batches=[1, 2, 8, 32, 128], depth=144),
         dict(level=2, pid=95, op="gemm", batches=[1, 2, 8, 32, 128, 512, 1024], depth=8192)]
REF_B = (True, True)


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
        # block rms on this chunk, continuing across chunk boundaries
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
    top = sorted(blocks, reverse=True)
    k = max(1, len(top) // 100)
    share = (sum(x * x for x in top[:k]) / sq) if sq else None
    return dict(n=n, frac=n_fail / n, rho_ew=mx, maxabs=gmx, sigma_meas=sig,
                n_blocks=len(blocks), block_rms_cv=bcv,
                block_max_over_med=(max(blocks) / bmed if bmed else None),
                top1pct_block_share=share)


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
    with open(OUT, "a") as f:
        for cell in CELLS:
            mod, fname = kb_draw.load_task(cell["level"], cell["pid"])
            m, wsum = build_model(mod, 0)
            cell["task_file"] = fname
            cell["weight_fingerprint"] = wsum
            print("cell", cell["pid"], fname, "wsum %.6g" % wsum, flush=True)
            for b in cell["batches"]:
                for d in range(NDRAW):
                    if time.time() - t0 > WALL_CAP:
                        f.write(json.dumps(dict(pid=cell["pid"], op=cell["op"], batch=b, draw=d,
                                                status="wall_capped")) + "\n")
                        f.flush()
                        continue
                    rec = dict(level=cell["level"], pid=cell["pid"], op=cell["op"], task_file=fname,
                               depth=cell["depth"], weight_fingerprint=wsum, batch=b, draw=d, seed=d,
                               control="fixed_weights", status="ok")
                    tw = time.time()
                    try:
                        signal.alarm(ALARM)
                        ins = make_input(mod, b, 5000 + d * 97 + b)
                        set_flags(*REF_B)
                        with torch.no_grad():
                            c = torch.as_tensor(m(*ins)).float()
                        anchor, info = kb_draw.fp64_anchor_ex(m, ins, chunk=8)
                        rec["anchor"] = dict(path=info.get("path"), self_rel=info.get("self_check"))
                        rec["ref_out"] = dict(numel=int(c.numel()), rms=float(
                            (c.double() ** 2).mean().sqrt().item()), max_abs=float(c.abs().max().item()))
                        rec["stats"] = stats(c, anchor)
                        rec["wall_s"] = round(time.time() - tw, 2)
                        del c, anchor, ins
                        torch.cuda.empty_cache()
                    except Exception as e:
                        signal.alarm(0)
                        rec["status"] = "error"
                        rec["err"] = repr(e)[:200]
                    signal.alarm(0)
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                print("done", cell["pid"], "batch", b, "%.0fs" % (time.time() - t0), flush=True)
            # declared control: different weights at the largest batch, one draw
            bmax = max(cell["batches"])
            if time.time() - t0 <= WALL_CAP:
                m2, wsum2 = build_model(mod, 9999)
                rec = dict(level=cell["level"], pid=cell["pid"], op=cell["op"], task_file=fname,
                           depth=cell["depth"], weight_fingerprint=wsum2, batch=bmax, draw=-1,
                           control="alt_weights_seed9999", status="ok")
                try:
                    signal.alarm(ALARM)
                    ins = make_input(mod, bmax, 777)
                    set_flags(*REF_B)
                    with torch.no_grad():
                        c = torch.as_tensor(m2(*ins)).float()
                    anchor, info = kb_draw.fp64_anchor_ex(m2, ins, chunk=8)
                    rec["anchor"] = dict(path=info.get("path"), self_rel=info.get("self_check"))
                    rec["ref_out"] = dict(numel=int(c.numel()), rms=float(
                        (c.double() ** 2).mean().sqrt().item()), max_abs=float(c.abs().max().item()))
                    rec["stats"] = stats(c, anchor)
                    del c, anchor, ins
                    torch.cuda.empty_cache()
                except Exception as e:
                    rec["status"] = "error"
                    rec["err"] = repr(e)[:200]
                signal.alarm(0)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                del m2
            del m
            torch.cuda.empty_cache()

    # ---- scoring (all bars declared in the docstring) ----
    rows = [json.loads(l) for l in open(OUT) if l.strip()]
    ok = [r for r in rows if r.get("status") == "ok" and r.get("stats") and r.get("control") == "fixed_weights"]
    cells_out = []
    for cell in CELLS:
        pts = {}
        for r in ok:
            if r["pid"] != cell["pid"]:
                continue
            s = r["stats"]
            ms = s["maxabs"] / s["sigma_meas"] if s["sigma_meas"] else None
            pts.setdefault(r["batch"], []).append(dict(draw=r["draw"], N=s["n"], ms=ms, sigma=s["sigma_meas"],
                                                       maxabs=s["maxabs"], frac=s["frac"], rho=s["rho_ew"],
                                                       bcv=s["block_rms_cv"], bmax_med=s["block_max_over_med"],
                                                       top1=s["top1pct_block_share"]))
        rowsout = []
        for b, ds in sorted(pts.items()):
            ms = [d["ms"] for d in ds if d["ms"]]
            rowsout.append(dict(batch=b, N=ds[0]["N"], n_draws=len(ds),
                                ms_median=st.median(ms) if ms else None,
                                ms_cv=(st.pstdev(ms) / st.mean(ms)) if len(ms) > 1 else None,
                                frac_mean=st.mean([d["frac"] for d in ds]),
                                sigma_median=st.median([d["sigma"] for d in ds]),
                                bcv_median=st.median([d["bcv"] for d in ds if d["bcv"]]),
                                top1_median=st.median([d["top1"] for d in ds if d["top1"]]),
                                implied_neff=(math.exp(st.median(ms) ** 2 / 2) if ms else None)))
        usable = [x for x in rowsout if x["ms_median"] and x["N"]]
        if len(usable) >= 4:
            x = [math.log(u["N"]) for u in usable]
            y = [u["ms_median"] for u in usable]
            slope, icpt, r2 = ols(x, y)
            nmid = math.exp(st.mean(x))
            gslope = 1.0 / math.sqrt(2.0 * math.log(nmid)) if nmid > 1 else None
            ms_at_1 = icpt if icpt is not None else None
            ratio = (slope / gslope) if (slope is not None and gslope) else None
            if ratio is not None and 0.6 <= ratio <= 1.4 and (r2 or 0) >= 0.8 and (ms_at_1 or 0) <= 2.0:
                v = "EXCHANGEABLE_IN_N"
            elif ratio is not None and (abs(ratio) < 0.4 or ((ms_at_1 or 0) > 2.0 and (r2 or 0) < 0.5)):
                v = "PATCH_STRUCTURED"
            else:
                v = "MIXED"
        else:
            slope, icpt, r2, gslope, ratio, ms_at_1, v = None, None, None, None, None, None, "INSUFFICIENT"
        ctl = [r for r in rows if r.get("pid") == cell["pid"] and r.get("control") == "alt_weights_seed9999"
               and r.get("status") == "ok"]
        ctlrow = None
        if ctl:
            s = ctl[0]["stats"]
            ctlrow = dict(batch=ctl[0]["batch"], ms=(s["maxabs"] / s["sigma_meas"] if s["sigma_meas"] else None),
                          fingerprint=ctl[0]["weight_fingerprint"])
        cells_out.append(dict(pid=cell["pid"], op=cell["op"], task_file=cell["task_file"],
                              weight_fingerprint=cell["weight_fingerprint"], points=rowsout,
                              slope=slope, intercept=icpt, r2=r2, gaussian_slope=gslope, slope_ratio=ratio,
                              ms_at_N1=ms_at_1, verdict=v, alt_weight_control=ctlrow))
    verdicts = [c["verdict"] for c in cells_out]
    agg = ("GLOBAL_" + verdicts[0]) if len(set(verdicts)) == 1 else "PER_CELL"
    out = dict(script="lab/s166_fixed_shape_sweep.py", prereg="docstring, frozen before run",
               gate=GATE, n_rows=len(rows), n_ok=len(ok), n_cells=len(cells_out),
               aggregate=agg, verdicts=verdicts, cells=cells_out)
    json.dump(out, open(SUM, "w"), indent=1)
    print("AGG", agg, verdicts)
    for c in cells_out:
        print(c["pid"], c["op"], c["verdict"], "slope", c["slope"], "gslope", c["gaussian_slope"],
              "ratio", c["slope_ratio"], "r2", c["r2"], "ms@1", c["ms_at_N1"])
        for p in c["points"]:
            print("   b=%-5s N=%-10s ms=%.3f cv=%s frac=%.3e bcv=%s top1=%s" % (
                p["batch"], p["N"], p["ms_median"], p["ms_cv"], p["frac_mean"], p["bcv_median"], p["top1_median"]))
        print("   alt-weight control", c["alt_weight_control"])


if __name__ == "__main__":
    main()
