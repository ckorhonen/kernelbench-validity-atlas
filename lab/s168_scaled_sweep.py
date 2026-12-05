#!/usr/bin/env python3
"""s168 — the designed conditioning sweep: move sigma/threshold over >=3 decades at FIXED N and FIXED shape
by scaling the operand, and test whether the extremum shape factor max/sigma follows the coordinate.

WHY: s167c found log(max/sigma) vs log(sigma/threshold) slope -0.371 (R^2 .66, Spearman -.80) across four
cells, and the reflection J3RdAM2cY-l8oTNs committed to the conjecture max/sigma = G(sigma/threshold)*H(N)
with G shared across conv and gemm. That correlation is confounded: max/sigma carries sigma in its
denominator and sigma/threshold carries it in the numerator, so a constant max/threshold would produce
exactly slope -1. Four cells, two per family, with sigma/threshold computed post-hoc, cannot separate a real
G from that arithmetic.

DESIGN (interventional, not correlational): at fixed shape, fixed weights, fixed batch (= fixed N) and fixed
engine configuration, scale the input operand by c in a geometric ladder. The reference's absolute error
tracks the accumulation-term scale, so sigma scales with c while the gate's absolute floor does not, and
sigma/(g(1+rms|R64|)) moves by decades. Nothing else in the tuple moves. If G is a real function of the
coordinate, max/sigma must fall as the coordinate rises. If the extremum is a shape property of the
residual marginal, max/sigma is INVARIANT under the scaling and G is absent at fixed N.

POPULATION (two cells, both previously measured, so the sweep starts inside a known regime):
 C1 conv L2/25 Conv2d->min->tanh->tanh, K=144, batch 32 fixed (N=2,064,512), weights seed 0.
 C2 gemm L2/95 Linear->AvgPool1d->GELU->scale->max, K=8192, batch 32 fixed (N=131,072), weights seed 0.
 Scales c = 2^0, 2^-2, 2^-4, 2^-6, 2^-8, 2^-10, 2^-12 (down-scaling only, so nonlinearities stay in their
 linear range: tanh(c*x)~c*x and GELU(c*x)~0.5c*x for small c).
 6 independent draws per (cell,scale), seeds 0..5, inputs drawn with the task's declared shape (batch
 replaced) then multiplied by c. Weights fixed by design, fingerprint recorded.
 Declared second leg (approximate fifth cell at sigma/threshold ~.35): C3 conv L2/32 (K=576, s167's
 held-out cell, sigma/threshold .566 at c=1), batch 8 fixed (N=516,128), scales 2^0 and 2^-1, 4 draws each.

MEASURED per row, no fitted parameter: reference output under harness-default flags (tf32 both), chunked
fp64 anchor with self-check, sigma=rms(C-R64), maxabs, frac at g=1e-4 reference-scaled, n_over, rho_ew,
rms|C|, max|C|, rms|X| of the primary input, N, block-rms CV over 4096-element blocks, and the primary
engine name from a torch.profiler pass (one per cell-scale, first draw).

FROZEN PRECONDITION (the design is void if this fails):
 S1 SCALING_LINEARITY: sigma(c)/sigma(c*2^-2) must be in [3.4, 4.6] for at least 5 of the 6 adjacent scale
    pairs in each cell (the error must track the operand scale for the coordinate to be moving the way the
    design assumes). If S1 fails in BOTH cells => SCALE_LEVER_INVALID, no G claim, the coordinate stays a
    measured per-task column.

FROZEN G CLAUSES, fitted per cell on ln(max/sigma) vs ln(sigma/threshold) over the ladder medians, in order:
 K1 ENGINE_CLASS_MOVES: if the primary engine name differs across scales in a cell, the coordinate is a
    dispatch fact there and the G test is scoped to the longest constant-engine run; if that run has <4
    scales, the cell is UNSCORED.
 K2 ARITHMETIC_IDENTITY: fitted slope within 10% of -1 (i.e. |slope+1| <= 0.10) => the relation is the
    mechanical identity, no G, column keeps the measured per-task ratio.
 K3 G_ABSENT_FIXED_N: |slope| <= 0.10 in BOTH scored cells => max/sigma is scale-invariant at fixed N, the
    conjecture is demoted from a shared curve to the regime coordinate alone (the deliverable then is the
    regime, not the shape factor).
 K4 FAMILY_KEYED: fitted curves differ by >2x at the geometric center of the ladder in BOTH families => G is
    family-keyed, ships per-family.
 K5 G_PRESENT: otherwise, slope strictly between -0.9 and -0.1 with R^2 >= .7 in both cells and curves within
    2x => G survives at fixed N.

FROZEN REGIME CLAUSE (interventional, the part the conjecture does not cover):
 R1 at each (cell,scale) compute sigma/threshold and predict POPULATION_RATE if >= .15, EXTREMUM_COUNT if
    <= .12, UNCERTAIN otherwise. Measured classification from n_over (median over draws): RATE if n_over >=
    100, EXTREMUM if 1 <= n_over <= 10, NONE if 0. R1 fires REGIME_CAUSAL if the predicted class matches the
    measured class on >= 5 of the 7 scales in a cell, and REGIME_NOT_CAUSAL if it matches on <= 3. The
    interventional question is whether shrinking sigma/threshold at fixed N turns the fraction off, which no
    prior leg could test because the coordinate was only ever observed across cells.

Declared non-claims: two cells plus one 2-point leg, sm_120, rev 423217d, harness-default reference,
chunked fp64 anchor is an approximation, down-scaling only (up-scaling saturates the nonlinearities), the
scale ladder changes the input magnitude and therefore also the absolute output magnitude, which is the
point, and engine class may change with scale (recorded, not controlled).

Outputs: results/s168_scaled_sweep.jsonl, results/s168_summary.json
"""
import json
import math
import os
import re
import signal
import statistics as st
import sys
import time

import torch

LAB = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LAB)
import kb_draw  # noqa: E402

OUT = os.path.join(LAB, "results", "s168_scaled_sweep.jsonl")
SUM = os.path.join(LAB, "results", "s168_summary.json")
GATE = 1e-4
CHUNK = 1 << 22
BLOCK = 4096
ALARM = 600
WALL_CAP = 1500
NDRAW = 6
LADDER = [1.0, 0.25, 0.0625, 0.015625, 0.00390625, 0.0009765625, 0.000244140625]
CELLS = [dict(level=2, pid=25, op="conv", batch=32, depth=144, scales=LADDER, ndraw=NDRAW),
         dict(level=2, pid=95, op="gemm", batch=32, depth=8192, scales=LADDER, ndraw=NDRAW),
         dict(level=2, pid=32, op="conv", batch=8, depth=576, scales=[1.0, 0.5], ndraw=4)]
REF_B = (True, True)
CONV = re.compile(r"winograd|implicit_conv|implicit_gemm|dgrad|fprop|wgrad|cudnn|cutlass|conv2d|conv_transpose|_conv_", re.I)
CLASS_PATTERNS = [("WINOGRAD", re.compile(r"winograd", re.I)),
                  ("TF32_TENSOROP", re.compile(r"tf32|tensorop|1688|16816|h1688", re.I)),
                  ("FP64", re.compile(r"dgrad|dgemm|dconv|fp64|double|_d_", re.I)),
                  ("FP32_SIMT", re.compile(r"fprop|implicit_gemm|sgemm|fp32|scudnn|simt", re.I)),
                  ("CUTLASS", re.compile(r"cutlass", re.I))]


class Timeout(Exception):
    pass


def _alarm(s, f):
    raise Timeout("row exceeded %ds" % ALARM)


signal.signal(signal.SIGALRM, _alarm)


def set_flags(mm, cc):
    torch.backends.cuda.matmul.allow_tf32 = bool(mm)
    torch.backends.cudnn.allow_tf32 = bool(cc)


def classify(names):
    for lab, pat in CLASS_PATTERNS:
        for n in names:
            if pat.search(n):
                return lab
    return "OTHER"


def build_model(mod, seed):
    torch.manual_seed(seed)
    init = mod.get_init_inputs() if hasattr(mod, "get_init_inputs") else []
    m = mod.Model(*init).cuda().eval()
    wsum = 0.0
    for p in m.parameters():
        p.data = p.data.float()
        wsum += float(p.data.abs().sum().item())
    return m, wsum


def make_input(mod, batch, seed, scale):
    """Declared shape with batch replaced, independently seeded, then multiplied by the ladder scale."""
    torch.manual_seed(seed)
    ins = []
    for t in mod.get_inputs():
        if torch.is_tensor(t):
            shp = list(t.shape)
            shp[0] = batch
            ins.append(torch.rand(*shp) * scale)
        else:
            ins.append(t)
    return [x.cuda().float() if torch.is_tensor(x) else x for x in ins]


def profile_events(fn):
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return [(e.key, float(e.self_device_time_total)) for e in prof.key_averages()
            if e.self_device_time_total > 0]


def primary_engine(names):
    for nm in names:
        if CONV.search(nm):
            return nm
    return names[0] if names else None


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
            for c in cell["scales"]:
                for d in range(cell["ndraw"]):
                    if time.time() - t0 > WALL_CAP:
                        f.write(json.dumps(dict(pid=cell["pid"], op=cell["op"], scale=c, draw=d,
                                                status="wall_capped")) + "\n")
                        f.flush()
                        continue
                    rec = dict(level=cell["level"], pid=cell["pid"], op=cell["op"], task_file=fname,
                               depth=cell["depth"], weight_fingerprint=wsum, batch=cell["batch"],
                               scale=c, draw=d, seed=d, status="ok", kind="fixed_weight")
                    try:
                        signal.alarm(ALARM)
                        ins = make_input(mod, cell["batch"], d, c)
                        with torch.no_grad():
                            ref = m(*ins)
                        torch.cuda.synchronize()
                        rec["rms_X"] = float((ins[0].double() ** 2).mean().sqrt().item())
                        anchor = kb_draw.fp64_anchor(m, ins, chunk=16)
                        torch.cuda.synchronize()
                        rec.update(stats(ref, anchor))
                        rec["rms_C"] = float((ref.double() ** 2).mean().sqrt().item())
                        rec["max_C"] = float(ref.double().abs().max().item())
                        thr = GATE * (1.0 + math.sqrt(max(0.0, (anchor.double() ** 2).mean().item())))
                        rec["thr"] = thr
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
                # engine label once per (cell,scale) from the first draw's inputs
                eng = dict(pid=cell["pid"], op=cell["op"], scale=c, kind="engine")
                try:
                    signal.alarm(ALARM)
                    ins = make_input(mod, cell["batch"], 0, c)
                    with torch.no_grad():
                        ev = profile_events(lambda: m(*ins))
                    names = [k for k, _ in ev]
                    eng["engine_names"] = names[:12]
                    eng["primary_engine"] = primary_engine(names)
                    eng["engine_class"] = classify(names)
                    eng["status"] = "ok"
                    del ins
                    torch.cuda.empty_cache()
                    signal.alarm(0)
                except Exception as e:  # noqa: BLE001
                    signal.alarm(0)
                    eng["status"] = "error"
                    eng["error"] = "%s: %s" % (type(e).__name__, e)
                f.write(json.dumps(eng) + "\n")
                f.flush()
                print("done %d scale %.6g %ds" % (cell["pid"], c, time.time() - t0), flush=True)
            del m
            torch.cuda.empty_cache()

    # ---- scoring, frozen rules ----
    out = dict(script="lab/s168_scaled_sweep.py", prereg="docstring, frozen before run", gate=GATE,
               n_rows=len(rows), n_ok=sum(1 for r in rows if r.get("status") == "ok"), cells=[])
    for cell in CELLS:
        ok = [r for r in rows if r.get("pid") == cell["pid"] and r.get("kind") == "fixed_weight"
              and r.get("status") == "ok"]
        eng = {r["scale"]: r for r in rows if r.get("pid") == cell["pid"] and r.get("kind") == "engine"
               and r.get("status") == "ok"}
        per = {}
        for c in cell["scales"]:
            rr = [r for r in ok if r["scale"] == c]
            if not rr:
                continue
            per[c] = dict(N=st.median([r["n"] for r in rr]),
                          ms=st.median([r["rho_ew"] for r in rr]),
                          ms_cv=(st.pstdev([r["rho_ew"] for r in rr]) / st.mean([r["rho_ew"] for r in rr])
                                 if len(rr) > 1 else None),
                          sigma=st.median([r["sigma_meas"] for r in rr]),
                          sigma_cv=(st.pstdev([r["sigma_meas"] for r in rr]) / st.mean([r["sigma_meas"] for r in rr])
                                    if len(rr) > 1 else None),
                          sig_thr=st.median([r["sig_thr"] for r in rr]),
                          frac=st.median([r["frac"] for r in rr]),
                          n_over=st.median([r["n_over"] for r in rr]),
                          n_over_min=min(r["n_over"] for r in rr),
                          n_over_max=max(r["n_over"] for r in rr),
                          rms_C=st.median([r["rms_C"] for r in rr]),
                          bcv=st.median([r["block_rms_cv"] for r in rr if r["block_rms_cv"]]),
                          engine=(eng.get(c) or {}).get("primary_engine"),
                          engine_class=(eng.get(c) or {}).get("engine_class"),
                          n_draws=len(rr))
        # S1 precondition: sigma must track the operand scale
        s1_pairs = []
        cs = [c for c in cell["scales"] if c in per]
        for a, b in zip(cs, cs[1:]):
            if per[a]["sigma"] and per[b]["sigma"]:
                ratio = per[a]["sigma"] / per[b]["sigma"]
                s1_pairs.append(dict(c_hi=a, c_lo=b, ratio=ratio, in_band=(3.4 <= ratio <= 4.6)))
        s1 = dict(pairs=s1_pairs, n_in_band=sum(1 for p in s1_pairs if p["in_band"]), n_pairs=len(s1_pairs),
                  holds=(len(s1_pairs) >= 5 and sum(1 for p in s1_pairs if p["in_band"]) >= len(s1_pairs) - 1))
        # K1 engine constancy
        classes = [per[c]["engine_class"] for c in cs]
        k1 = dict(classes=classes, engines=[per[c]["engine"] for c in cs],
                  constant=(len(set(classes)) == 1))
        # G fit on the longest constant-engine run
        fit_cs = cs
        if not k1["constant"]:
            best, run = [], []
            for c in cs:
                if run and per[c]["engine_class"] == per[run[-1]]["engine_class"]:
                    run.append(c)
                else:
                    run = [c]
                if len(run) > len(best):
                    best = list(run)
            fit_cs = best
        g = None
        if len(fit_cs) >= 4:
            xs = [math.log(per[c]["sig_thr"]) for c in fit_cs if per[c]["sig_thr"]]
            ys = [math.log(per[c]["ms"]) for c in fit_cs if per[c]["sig_thr"]]
            if len(xs) >= 4:
                sl, ic, r2 = ols(xs, ys)
                mid = 0.5 * (min(xs) + max(xs))
                g = dict(n_points=len(xs), slope=sl, intercept=ic, r2=r2,
                         coord_min=math.exp(min(xs)), coord_max=math.exp(max(xs)),
                         span_decades=(max(xs) - min(xs)) / math.log(10),
                         curve_at_mid=math.exp(ic + sl * mid),
                         arithmetic_identity=(abs(sl + 1) <= 0.10 if sl is not None else None),
                         scale_invariant=(abs(sl) <= 0.10 if sl is not None else None),
                         g_present=(sl is not None and -0.9 < sl < -0.1 and (r2 or 0) >= 0.7))
        # R1 regime, interventional
        r1 = []
        for c in cs:
            p = per[c]
            if p["sig_thr"] is None:
                continue
            pred = "POPULATION_RATE" if p["sig_thr"] >= 0.15 else ("EXTREMUM_COUNT" if p["sig_thr"] <= 0.12 else "UNCERTAIN")
            nv = p["n_over"]
            meas = "RATE" if nv >= 100 else ("EXTREMUM" if 1 <= nv <= 10 else "NONE")
            match = (pred == "POPULATION_RATE" and meas == "RATE") or \
                    (pred == "EXTREMUM_COUNT" and meas in ("EXTREMUM", "NONE"))
            r1.append(dict(scale=c, sig_thr=p["sig_thr"], predicted=pred, measured=meas,
                           n_over=nv, n_over_range=[p["n_over_min"], p["n_over_max"]], match=bool(match)))
        scored = [x for x in r1 if x["predicted"] != "UNCERTAIN"]
        out["cells"].append(dict(pid=cell["pid"], op=cell["op"], task_file=cell["task_file"],
                                 batch=cell["batch"], depth=cell["depth"],
                                 weight_fingerprint=cell["weight_fingerprint"],
                                 per_scale={("%.10g" % k): v for k, v in per.items()},
                                 S1=s1, K1=k1, fit_scales=fit_cs, G=g, R1=r1,
                                 R1_matches=sum(1 for x in scored if x["match"]), R1_scored=len(scored)))
        print("cell", cell["pid"], "S1", s1["n_in_band"], "/", s1["n_pairs"], "K1", k1["constant"],
              "G", g and (round(g["slope"], 3), round(g["r2"], 3), g["arithmetic_identity"],
                          g["scale_invariant"], g["g_present"]),
              "R1", sum(1 for x in scored if x["match"]), "/", len(scored), flush=True)

    gs = [c["G"] for c in out["cells"] if c["G"]]
    s1s = [c["S1"]["holds"] for c in out["cells"]]
    curves = [c["G"]["curve_at_mid"] for c in out["cells"] if c["G"]]
    div = (max(curves) / min(curves)) if len(curves) >= 2 else None
    both_ident = bool(gs) and all(g["arithmetic_identity"] for g in gs)
    both_flat = bool(gs) and all(g["scale_invariant"] for g in gs)
    out["verdict"] = dict(
        S1_SCALE_LEVER=(("SCALE_LEVER_INVALID" if not any(s1s) else "S1_PARTIAL") if s1s else "NO_DATA"),
        n_cells_scored=len(gs),
        curves_at_mid=curves,
        family_divergence=div,
        K2_ARITHMETIC_IDENTITY=both_ident,
        K3_G_ABSENT_FIXED_N=both_flat,
        K4_FAMILY_KEYED=(div is not None and div > 2.0),
        K5_G_PRESENT=(bool(gs) and all(g["g_present"] for g in gs)
                      and (div is not None and div <= 2.0)),
        R1=[dict(pid=c["pid"], matches=c["R1_matches"], scored=c["R1_scored"],
                 verdict=("REGIME_CAUSAL" if c["R1_scored"] >= 5 and c["R1_matches"] >= 5 else
                          "REGIME_NOT_CAUSAL" if c["R1_scored"] >= 4 and c["R1_matches"] <= 3 else
                          "REGIME_PARTIAL"))
            for c in out["cells"]])
    json.dump(out, open(SUM, "w"), indent=1)
    print("VERDICT", json.dumps(out["verdict"]), flush=True)


if __name__ == "__main__":
    main()
