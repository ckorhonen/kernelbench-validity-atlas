#!/usr/bin/env python3
"""s186 — weight-condition discriminator for the reference's two-term error model.

WHY: the Refresh reflection found, in committed s168 rows, that conv-25's sigma(c) is not a single
power law: sigma plateaus at 1.531e-5 for c>=0.25 (absolute term) and tracks 8.2e-5*c for c<=0.0625
(relative term), i.e. sigma^2 = A^2 + (B c)^2 with A=1.531e-5, B=8.2e-5 and crossover c*=A/B=0.19,
which is where the measured domain edge sits. That fit is post-hoc on one cell, and the absolute
term's origin is unattributed: it could be the weight tensor's fp32 quantization (weight-keyed,
scales with the weight magnitude) or an input/anchor/other term independent of the weights.

DESIGN (interventional, one variable moved): for each cell, three weight conditions at fixed shape,
fixed batch, fixed input seeds and fixed flags:
  w1   shipped weights, init seed 0, scale 1.0
  w025 the SAME shipped weights multiplied by 0.25 (fp32 re-round, so the weight quantization error
       and the output both shrink by ~4x)
  wr   a re-drawn weight set (init seed 7), scale 1.0
Each arm runs the operand ladder c = 1, 2^-2, 2^-4, 2^-6, 2^-8 with 3 input draws (seeds 0..2).
Estimand per (cell, arm): OLS fit of sigma^2 on c^2 over the ladder medians gives a=A^2, b=B^2;
A=sqrt(a), B=sqrt(b), c*=A/B, R^2 of the fit. Per-row: sigma, rho_ew, frac at g=1e-4, rms_C,
engine names (one profiler pass per cell-arm-scale).

FROZEN CLAUSES (evaluated mechanically on the fit; a cell-arm with R^2 < 0.90 is UNSCORED):
  W1 WEIGHT_KEYED: A(w025)/A(w1) in [0.15,0.40] (predicted 0.25) in >=3 of 5 cells => the absolute
     term is the weight representation's quantization error.
  W2 ABSOLUTE_FLOOR: A(w025)/A(w1) in [0.85,1.15] (predicted 1.0) in >=3 of 5 cells => the absolute
     term is independent of the weights (input, anchor or fixed-cost source).
  W3 MIXED: neither fires; report per cell.
  B1 RELATIVE_INVARIANT: B(w025)/B(w1) in [0.6,1.6] in >=3 of 5 cells (the relative coefficient is a
     property of the arithmetic class, not of the weight magnitude). Otherwise B_WEIGHT_KEYED.
  R1 REDRAW_REPLICATES: A(wr)/A(w1) in [0.5,2.0] and B(wr)/B(w1) in [0.5,2.0] in >=3 of 5 cells.
  E1 ENGINE_CONSTANT: primary engine identical across the three arms of a cell (reported, and any
     cell where it moves is scoped out of the mechanism claim).
  G1 FAMILY_SEPARATION: between-family median |ln c*_i - ln c*_j| > 2x within-family median => edges
     are family-keyed; otherwise TASK_OR_CLASS_KEYED (the derived-coordinate reading).
FALSIFIER (written before the run): if A is weight-keyed (W1) but c* moves with the weight scale
(|ln c*(w025)/c*(w1)| > 0.69, i.e. >2x) in >=3 of 5 cells, the two-term decomposition is refuted as
a model of the domain edge and the paper reports per-arm edges instead.

POPULATION: conv L2/25 (batch 32), conv L2/32 (batch 8), gemm L2/40 (batch 8), gemm L2/95 (batch 32),
conv_transpose L2/77 (batch 8). Two tasks per family for conv and gemm; convT has one ladder cell and
is reported as such. Declared non-claims: sm_120, rev 423217d, harness-default reference flags,
down-scaling only (up-scaling saturates the nonlinearities), 3 draws per point, chunked fp64 anchor
is an approximation, weight scaling re-rounds the weights (that is the manipulation).

Outputs: results/s186_weight_condition.jsonl, results/s186_summary.json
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

OUT = os.path.join(LAB, "results", "s186_weight_condition.jsonl")
SUM = os.path.join(LAB, "results", "s186_summary.json")
GATE = 1e-4
CHUNK = 1 << 22
BLOCK = 4096
ALARM = 900
WALL_CAP = 1500
NDRAW = 3
LADDER = [1.0, 0.25, 0.0625, 0.015625, 0.00390625]
ARMS = [("w1", 0, 1.0), ("w025", 0, 0.25), ("wr", 7, 1.0)]
CELLS = [dict(level=2, pid=25, op="conv", batch=32),
         dict(level=2, pid=32, op="conv", batch=8),
         dict(level=2, pid=40, op="gemm", batch=8),
         dict(level=2, pid=95, op="gemm", batch=32),
         dict(level=2, pid=77, op="conv_transpose", batch=8)]
REF_B = (True, True)
CONV = re.compile(r"winograd|implicit_conv|implicit_gemm|dgrad|fprop|wgrad|cudnn|cutlass|conv2d|conv_transpose|_conv_|gemm|sgemm", re.I)


class Timeout(Exception):
    pass


def _alarm(s, f):
    raise Timeout("row exceeded %ds" % ALARM)


signal.signal(signal.SIGALRM, _alarm)


def set_flags(mm, cc):
    torch.backends.cuda.matmul.allow_tf32 = bool(mm)
    torch.backends.cudnn.allow_tf32 = bool(cc)


def build_weights(mod, seed, wscale):
    torch.manual_seed(seed)
    init = mod.get_init_inputs() if hasattr(mod, "get_init_inputs") else []
    m = mod.Model(*init).cuda().eval()
    wsum = 0.0
    wrms_sq, wn = 0.0, 0
    with torch.no_grad():
        for p in m.parameters():
            p.data = p.data.float()
            if wscale != 1.0:
                p.data.mul_(wscale)
            wsum += float(p.data.abs().sum().item())
            wrms_sq += float((p.data.double() ** 2).sum().item())
            wn += p.data.numel()
    return m, wsum, math.sqrt(wrms_sq / max(1, wn))


def make_input(mod, batch, seed, scale):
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
    return dict(n=n, frac=n_fail / n, rho_ew=mx, maxabs=gmx, sigma_meas=sig,
                n_blocks=len(blocks))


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


def two_term(fit_points):
    """fit sigma^2 = a + b c^2 -> A=sqrt(a), B=sqrt(b)."""
    xs = [c * c for c, _ in fit_points]
    ys = [s * s for _, s in fit_points]
    if len(xs) < 3:
        return None
    sl, ic, r2 = ols(xs, ys)
    if sl is None:
        return None
    a = max(0.0, ic)
    b = max(0.0, sl)
    A, B = math.sqrt(a), math.sqrt(b)
    return dict(n_points=len(xs), a=a, b=b, A=A, B=B, r2=r2,
                c_star=(A / B if B > 0 else None))


def main():
    torch.cuda.init()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").close()
    t0 = time.time()
    rows = []
    with open(OUT, "a") as f:
        for cell in CELLS:
            mod, fname = kb_draw.load_task(cell["level"], cell["pid"])
            cell["task_file"] = fname
            for arm, seed, wscale in ARMS:
                m, wsum, wrms = build_weights(mod, seed, wscale)
                meta = dict(level=cell["level"], pid=cell["pid"], op=cell["op"], task_file=fname,
                            arm=arm, init_seed=seed, weight_scale=wscale,
                            weight_fingerprint=wsum, weight_rms=wrms, batch=cell["batch"])
                print("cell", cell["pid"], arm, fname, "wsum %.6g wrms %.4g" % (wsum, wrms), flush=True)
                set_flags(*REF_B)
                for c in LADDER:
                    for d in range(NDRAW):
                        rec = dict(meta, scale=c, draw=d, seed=d, status="ok", kind="row")
                        if time.time() - t0 > WALL_CAP:
                            rec["status"] = "wall_capped"
                            f.write(json.dumps(rec) + "\n")
                            f.flush()
                            continue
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
                            rec["anchor_info"] = dict(kb_draw.LAST_ANCHOR_INFO)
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
                    eng = dict(meta, scale=c, kind="engine")
                    try:
                        signal.alarm(ALARM)
                        ins = make_input(mod, cell["batch"], 0, c)
                        with torch.no_grad():
                            ev = profile_events(lambda: m(*ins))
                        names = [k for k, _ in ev]
                        eng["engine_names"] = names[:12]
                        eng["primary_engine"] = primary_engine(names)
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
                del m
                torch.cuda.empty_cache()
            print("cell %d done %ds" % (cell["pid"], time.time() - t0), flush=True)

    # ---- scoring, frozen rules ----
    out = dict(script="lab/s186_weight_condition.py", prereg="docstring, frozen before run", gate=GATE,
               n_rows=len(rows), n_ok=sum(1 for r in rows if r.get("status") == "ok"), cells=[])
    fits = {}
    for cell in CELLS:
        entry = dict(pid=cell["pid"], op=cell["op"], task_file=cell["task_file"], batch=cell["batch"],
                     arms={}, engines={}, engine_constant=None)
        for arm, seed, wscale in ARMS:
            rr = [r for r in rows if r.get("pid") == cell["pid"] and r.get("arm") == arm
                  and r.get("kind") == "row" and r.get("status") == "ok"]
            engs = [r for r in rows if r.get("pid") == cell["pid"] and r.get("arm") == arm
                    and r.get("kind") == "engine" and r.get("status") == "ok"]
            points = []
            per_scale = {}
            for c in LADDER:
                rs = [r for r in rr if r["scale"] == c]
                if not rs:
                    continue
                per_scale["%.10g" % c] = dict(
                    sigma=st.median([r["sigma_meas"] for r in rs]),
                    sigma_cv=(st.pstdev([r["sigma_meas"] for r in rs]) / st.mean([r["sigma_meas"] for r in rs])
                              if len(rs) > 1 else None),
                    rho=st.median([r["rho_ew"] for r in rs]),
                    frac=st.median([r["frac"] for r in rs]),
                    rms_C=st.median([r["rms_C"] for r in rs]),
                    n=st.median([r["n"] for r in rs]),
                    n_draws=len(rs))
                points.append((c, per_scale["%.10g" % c]["sigma"]))
            fit = two_term(points) if len(points) >= 3 else None
            eng_list = [dict(scale=e["scale"], engine=e.get("primary_engine")) for e in engs]
            entry["arms"][arm] = dict(per_scale=per_scale, fit=fit,
                                      weight_fingerprint=next((r["weight_fingerprint"] for r in rr), None),
                                      weight_rms=next((r["weight_rms"] for r in rr), None),
                                      engines=eng_list)
            entry["engines"][arm] = [e.get("primary_engine") for e in eng_list]
            if fit:
                fits[(cell["pid"], arm)] = fit
        # E1 engine constancy across arms (compare the c=1 engine)
        base = entry["engines"].get("w1") or []
        entry["engine_constant"] = all(
            (entry["engines"].get(a) or [None])[0] == (base[0] if base else None) for a in ("w025", "wr"))
        entry["base_engine"] = base[0] if base else None
        out["cells"].append(entry)

    def ratio(pid, arm, key):
        a = fits.get((pid, "w1"))
        b = fits.get((pid, arm))
        if not a or not b or not a[key] or not b[key]:
            return None
        return b[key] / a[key]

    scored = []
    for cell in CELLS:
        pid = cell["pid"]
        w1 = fits.get((pid, "w1"))
        if not w1 or (w1.get("r2") or 0) < 0.90:
            scored.append(dict(pid=pid, status="UNSCORED_fit", r2=(w1 or {}).get("r2")))
            continue
        rec = dict(pid=pid, op=cell["op"], A_ratio_w025=ratio(pid, "w025", "A"),
                   B_ratio_w025=ratio(pid, "w025", "B"),
                   A_ratio_wr=ratio(pid, "wr", "A"), B_ratio_wr=ratio(pid, "wr", "B"),
                   c_star_w1=w1["c_star"],
                   c_star_ratio_w025=(ratio(pid, "w025", "c_star")),
                   r2_w1=w1["r2"], status="scored")
        scored.append(rec)

    def count(pred):
        return sum(1 for s in scored if s.get("status") == "scored" and pred(s))

    w1 = count(lambda s: s["A_ratio_w025"] is not None and 0.15 <= s["A_ratio_w025"] <= 0.40)
    w2 = count(lambda s: s["A_ratio_w025"] is not None and 0.85 <= s["A_ratio_w025"] <= 1.15)
    b1 = count(lambda s: s["B_ratio_w025"] is not None and 0.6 <= s["B_ratio_w025"] <= 1.6)
    r1 = count(lambda s: s["A_ratio_wr"] is not None and s["B_ratio_wr"] is not None
               and 0.5 <= s["A_ratio_wr"] <= 2.0 and 0.5 <= s["B_ratio_wr"] <= 2.0)
    n_scored = count(lambda s: True)
    out["scored_cells"] = scored
    out["verdict"] = dict(
        W1_WEIGHT_KEYED=(w1 >= 3), W1_count=w1,
        W2_ABSOLUTE_FLOOR=(w2 >= 3), W2_count=w2,
        W3_MIXED=(w1 < 3 and w2 < 3),
        B1_RELATIVE_INVARIANT=(b1 >= 3), B1_count=b1,
        R1_REDRAW_REPLICATES=(r1 >= 3), R1_count=r1,
        n_scored=n_scored,
        E1_engine_constant_all=all(c["engine_constant"] for c in out["cells"]),
        E1_moving=[c["pid"] for c in out["cells"] if not c["engine_constant"]],
        falsifier_fired=sum(1 for s in scored if s.get("status") == "scored"
                            and s["c_star_ratio_w025"] is not None
                            and abs(math.log(s["c_star_ratio_w025"])) > 0.69) >= 3,
    )
    # G1 family separation on c* (w1 arm only)
    cs = [(c["pid"], c["op"], fits[(c["pid"], "w1")]["c_star"]) for c in CELLS
          if fits.get((c["pid"], "w1")) and fits[(c["pid"], "w1")]["c_star"]]
    out["c_star_table"] = [dict(pid=p, op=o, c_star=v) for p, o, v in cs]
    fam = {}
    for p, o, v in cs:
        fam.setdefault(o, []).append(math.log(v))
    within, between = [], []
    for o, vals in fam.items():
        for i in range(len(vals)):
            for j in range(i + 1, len(vals)):
                within.append(abs(vals[i] - vals[j]))
    ops = list(fam)
    for i in range(len(ops)):
        for j in range(i + 1, len(ops)):
            for a in fam[ops[i]]:
                for b in fam[ops[j]]:
                    between.append(abs(a - b))
    out["c_star_spread"] = dict(within_median=(st.median(within) if within else None),
                                between_median=(st.median(between) if between else None),
                                within_n=len(within), between_n=len(between))
    out["verdict"]["G1_FAMILY_SEPARATION"] = bool(
        within and between and st.median(between) > 2 * st.median(within))
    json.dump(out, open(SUM, "w"), indent=1)
    print("VERDICT", json.dumps(out["verdict"]), flush=True)


if __name__ == "__main__":
    main()
