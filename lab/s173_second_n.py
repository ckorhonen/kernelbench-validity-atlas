#!/usr/bin/env python3
"""s173 — the invariance claim's SECOND N: same operand ladder, same tasks, same weights, different batch.

WHY: s168 established that max|e|/sigma is scale-invariant at fixed N (fitted slope .007/.006) and that the
family ratio is ~1.55x. The review of revision v5 made two objections that this design can answer by
measurement: (a) the advertised "4% stability" quotes FITTED ENDPOINT values while the observed scale-wise
medians spread 8% (conv, linear sub-ladder) and 10% (gemm, full ladder) — s172 confirms that arithmetic;
(b) one conv task and one GEMM task differ in output size, depth, weights and nonlinearity, so matching one
coordinate does not identify a family constant. Holding task, weights, shape and engine fixed and moving only
the batch separates a TASK effect (this tuple's ratio) from an N effect, and measures the observed spread at a
second N so the headline number has a domain instead of a single ladder.

DESIGN: s168's cells C1 (L2/25 conv K=144) and C2 (L2/95 gemm K=8192) at batch 8 instead of 32 (4x fewer
outputs; conv N=516,128, gemm N=32,768). Identical weights (seed 0, fingerprint recorded), identical ladder
c = 2^0..2^-12, 6 independent draws per (cell,scale), identical flags (cudnn+matmul tf32 on), identical
chunked fp64 anchor. The batch-32 values come from the committed s168 artifact; nothing is re-measured there.

FROZEN PRECONDITION:
 S1 SCALING_LINEARITY: sigma(c)/sigma(c/4) in [3.4,4.6] for >=5 of 6 adjacent pairs in each cell. If S1 fails
    in both cells => SCALE_LEVER_INVALID at this N, no N claim.

FROZEN CLAUSES, in order:
 K1 ENGINE_CONSTANT: the primary compute engine (conv/gemm token, not the layout transform) must be identical
    across all scales in a cell. If it moves, the cell is scored only on its longest constant run and the
    coordinate is called a dispatch fact there.
 K2 N_EFFECT: at matched scales, r = ms(batch8)/ms(batch32). N_INVARIANT if r is within [0.87,1.15] at every
    matched scale in both cells; N_KEYED if r >= 1.5 or <= 0.667 at every matched scale in a cell; else
    N_PARTIAL. H(N) is reported as the median r over matched scales.
 K3 SPREAD_AT_SECOND_N: the observed spread of scale-wise medians within the linear sub-ladder at batch 8.
    SPREAD_REPLICATES if <= 1.15 in both cells (the 8-10% spread is a ladder property, so the headline must
    quote the measured spread, not a 4% fitted figure); SPREAD_N_CONDITIONAL if > 1.5 in either cell.
 K4 FULL_LADDER_TAIL: report the full-ladder max median and the scale at which it occurs, so saturation
    (conv tanh at c>=0.25) stays visible rather than being absorbed into a fit.

Declared non-claims: two tasks, one arch (sm_120), rev 423217d, down-scaling only, one weight draw per task,
batch is the only variable moved, and batch changes both N and the launch geometry, so a K2 effect is
"batch-keyed", not proven to be N per se. The batch-32 comparison rows are s168's committed rows.

Outputs: results/s173_second_n.jsonl, results/s173_summary.json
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

OUT = os.path.join(LAB, "results", "s173_second_n.jsonl")
SUM = os.path.join(LAB, "results", "s173_summary.json")
S168 = os.path.join(LAB, "results", "s168b_reading.json")
GATE = 1e-4
CHUNK = 1 << 22
BLOCK = 4096
ALARM = 600
WALL_CAP = 1200
NDRAW = 6
LADDER = [1.0, 0.25, 0.0625, 0.015625, 0.00390625, 0.0009765625, 0.000244140625]
CELLS = [dict(level=2, pid=25, op="conv", batch=8, depth=144, scales=LADDER, ndraw=NDRAW),
         dict(level=2, pid=95, op="gemm", batch=8, depth=8192, scales=LADDER, ndraw=NDRAW)]
REF_B = (True, True)
ENGINE_TOKEN = re.compile(r"implicit_gemm|implicit_conv|sgemm|gemm|dgrad|fprop|wgrad|winograd|conv", re.I)
CLASS_PATTERNS = [("WINOGRAD", re.compile(r"winograd", re.I)),
                  ("TF32_TENSOROP", re.compile(r"tf32|tensorop|1688|16816|h1688", re.I)),
                  ("FP64", re.compile(r"dgemm|dconv|fp64|double", re.I)),
                  ("FP32_SIMT", re.compile(r"sgemm|simt|scudnn", re.I))]


class Timeout(Exception):
    pass


def _alarm(s, f):
    raise Timeout("row exceeded %ds" % ALARM)


signal.signal(signal.SIGALRM, _alarm)


def set_flags(mm, cc):
    torch.backends.cuda.matmul.allow_tf32 = bool(mm)
    torch.backends.cudnn.allow_tf32 = bool(cc)


def classify(name):
    for lab, pat in CLASS_PATTERNS:
        if pat.search(name):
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


def compute_engine(names):
    """The engine token, excluding layout/pointwise kernels (the s168b D4 defect)."""
    for nm in names:
        if ENGINE_TOKEN.search(nm) and not re.search(r"nhwc|nchw|toNhwc|ToNchw|elementwise|pointwise", nm, re.I):
            return nm
    return None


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
    return dict(n=n, frac=n_fail / n, rho_ew=mx, maxabs=gmx, sigma_meas=sig)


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
                        anchor = kb_draw.fp64_anchor(m, ins, chunk=16)
                        torch.cuda.synchronize()
                        rec.update(stats(ref, anchor))
                        rec["ms"] = rec["maxabs"] / rec["sigma_meas"] if rec["sigma_meas"] else None
                        rec["rms_C"] = float((ref.double() ** 2).mean().sqrt().item())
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
                eng = dict(pid=cell["pid"], op=cell["op"], scale=c, kind="engine")
                try:
                    signal.alarm(ALARM)
                    ins = make_input(mod, cell["batch"], 0, c)
                    with torch.no_grad():
                        ev = profile_events(lambda: m(*ins))
                    names = [k for k, _ in ev]
                    eng["engine_names"] = names[:12]
                    eng["compute_engine"] = compute_engine(names)
                    eng["engine_class"] = classify(eng["compute_engine"] or "")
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

    base = json.load(open(S168))["cells"]
    base_by = {c["pid"]: c for c in base}
    out = dict(script="lab/s173_second_n.py", prereg="docstring, frozen before run", gate=GATE,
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
                          ms=st.median([r["ms"] for r in rr]),
                          ms_cv=(st.pstdev([r["ms"] for r in rr]) / st.mean([r["ms"] for r in rr])
                                 if len(rr) > 1 else None),
                          sigma=st.median([r["sigma_meas"] for r in rr]),
                          sig_thr=st.median([r["sig_thr"] for r in rr]),
                          rho=st.median([r["rho_ew"] for r in rr]),
                          frac=st.median([r["frac"] for r in rr]),
                          n_over=st.median([r["n_over"] for r in rr]),
                          engine=(eng.get(c) or {}).get("compute_engine"),
                          engine_class=(eng.get(c) or {}).get("engine_class"),
                          n_draws=len(rr))
        cs = [c for c in cell["scales"] if c in per]
        s1_pairs = []
        for a, b in zip(cs, cs[1:]):
            if per[a]["sigma"] and per[b]["sigma"]:
                ratio = per[a]["sigma"] / per[b]["sigma"]
                s1_pairs.append(dict(c_hi=a, c_lo=b, ratio=ratio, in_band=(3.4 <= ratio <= 4.6)))
        s1 = dict(pairs=s1_pairs, n_in_band=sum(1 for p in s1_pairs if p["in_band"]),
                  n_pairs=len(s1_pairs),
                  holds=(len(s1_pairs) >= 5 and sum(1 for p in s1_pairs if p["in_band"]) >= len(s1_pairs) - 1))
        engines = [per[c]["engine"] for c in cs]
        k1 = dict(engines=engines, classes=[per[c]["engine_class"] for c in cs],
                  constant=(len(set(engines)) == 1 and engines[0] is not None))
        b = base_by.get(cell["pid"])
        matched = []
        if b:
            for c in cs:
                key = "%.10g" % c
                if key in b["medians"]:
                    bms = b["medians"][key]["ms"]
                    matched.append(dict(scale=c, ms_b8=per[c]["ms"], ms_b32=bms,
                                        r=per[c]["ms"] / bms if bms else None))
        rs = [m["r"] for m in matched if m["r"]]
        lin = [per[c]["ms"] for c in cs if c <= 0.0625]
        full_max = max((per[c]["ms"], c) for c in cs)
        out["cells"].append(dict(pid=cell["pid"], op=cell["op"], task_file=cell["task_file"],
                                 batch=cell["batch"], depth=cell["depth"],
                                 weight_fingerprint=cell["weight_fingerprint"],
                                 per_scale={("%.10g" % k): v for k, v in per.items()},
                                 S1=s1, K1=k1, matched_batch=matched,
                                 r_median=(st.median(rs) if rs else None), r_min=(min(rs) if rs else None),
                                 r_max=(max(rs) if rs else None),
                                 linear_subladder_spread=(max(lin) / min(lin) if lin else None),
                                 full_ladder_max_ms=full_max[0], full_ladder_max_scale=full_max[1]))
        print("cell", cell["pid"], "S1", s1["n_in_band"], "/", s1["n_pairs"], "K1", k1["constant"],
              "r", (round(st.median(rs), 3) if rs else None), "spread",
              (round(max(lin) / min(lin), 3) if lin else None), flush=True)

    cells = out["cells"]
    s1s = [c["S1"]["holds"] for c in cells]
    k1s = [c["K1"]["constant"] for c in cells]
    r_all = [r for c in cells for r in ([c["r_min"], c["r_max"]] if c["r_min"] else [])]
    spreads = [c["linear_subladder_spread"] for c in cells if c["linear_subladder_spread"]]
    n_inv = all(0.87 <= m["r"] <= 1.15 for c in cells for m in c["matched_batch"] if m["r"])
    n_keyed = any(c["r_min"] and (c["r_min"] >= 1.5 or c["r_max"] <= 0.667) for c in cells)
    out["verdict"] = dict(
        S1_SCALE_LEVER=("SCALE_LEVER_INVALID" if not any(s1s) else ("S1_HOLDS" if all(s1s) else "S1_PARTIAL")),
        K1_ENGINE_CONSTANT=all(k1s),
        K2=(("N_INVARIANT" if n_inv else ("N_KEYED" if n_keyed else "N_PARTIAL"))),
        K2_H_N_median=[c["r_median"] for c in cells],
        K2_matched_r_range=[c["r_min"] for c in cells] + [c["r_max"] for c in cells],
        K3=(("SPREAD_REPLICATES" if spreads and max(spreads) <= 1.15 else
             ("SPREAD_N_CONDITIONAL" if spreads and max(spreads) > 1.5 else "SPREAD_PARTIAL"))),
        K3_linear_spread=[c["linear_subladder_spread"] for c in cells],
        K4_full_ladder=[dict(pid=c["pid"], max_ms=c["full_ladder_max_ms"], at_scale=c["full_ladder_max_scale"])
                        for c in cells])
    json.dump(out, open(SUM, "w"), indent=1)
    print("VERDICT", json.dumps(out["verdict"]), flush=True)


if __name__ == "__main__":
    main()
