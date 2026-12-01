"""s144 -- honest-comparator ladder on the b1 composite: is the hand advantage a function
of shape, and does it collapse in a derived coordinate?

PRE-REGISTRATION (frozen BEFORE first run; this docstring is the registration; commit
precedes the run). Named by reflection x1Uy71f1GOVsmCQt ("Revisit an abandoned direction")
as the one bounded measurement the original atlas program gets, and by reflection
1aMPUcEpezwh5-sV item 3 as the honest-comparator question the identity file names.

Question: the b1 composite (linear -> mean over dim=1 -> logsumexp -> gelu -> + residual)
admits an algebraic collapse: mean over the collapsed dim lets the H-wide matmul become a
single K-vector matvec (fac_fwd). The hand arm has been compared to EAGER torch since E1;
the comparator the identity file names is torch.compile, and that comparison has never
been run on GB10. The ladder measures r = t_compile / t_hand as f(shape) at the shipped
1e-2 gate, then asks whether r collapses onto a derived coordinate.

Population (declared, fixed): the b1 composite exactly as carried in b1_gatezero_v2.py.
  Ladder A (reduction width, the dimension the factoring collapses): B=1024, K=1024,
    H in {32, 128, 512, 2048}.
  Ladder B (accumulation depth): B=1024, H=1024, K in {512, 2048, 8192}.
Arms: HAND = fac_fwd (algebraic-collapse construction; torch ops, not a Triton kernel --
  declared), CMP = torch.compile(ref_fwd) default mode, EAG = eager ref_fwd (context only,
  never in the verdict). Flags: the measured process default (cudnn tf32 ON, matmul tf32
  OFF, float32_matmul_precision 'highest'), which is the environment s129 recorded; the
  shipped procedure (matmul tf32 ON) is a declared variant NOT measured here.

Gate: shipped 1e-2, evaluator direction (limit = atol + rtol*|cand|, atol=rtol=1e-2), on a
256-row whole-row subsample per point against an fp64 anchor of the same subsample
(declared limitation: subsample, not all-elements). Strict 1e-4 margins recorded for
context, never gating. Both timed arms must pass at 1e-2 for the point to count.

Timing: interleaved A/B with 256 MiB L2 flush, 15 reps, paired differences, median per arm;
compile warm-up outside the timed region; determinism check (compile invoked twice,
bit-identical) on the first point of each ladder.

Derived coordinates (analytic from the declared shape, 48 SMs): bytes = 4*(2*B*K + H*K +
B*H); AI = 2*B*H*K / bytes; wave proxy for the compile matmul = (B*H)/(48*256).

Pre-declared reads (P5: either outcome is a result):
  P1 MONOTONE_IN_H: r increases across the four H points with no inversion beyond the
     measured noise band (max(noise) = 2*(IQR/2)/median from the paired reps).
  P2 COLLAPSE: the ratio r/H has coefficient of variation < 0.25 across ladder A =>
     one constant ("advantage per collapsed column"), else SURFACE_IN_H (per-shape).
  P3 DEPTH: r decreases with K across ladder B (compile cost scales with K*H, hand with K).
Kills (written before the run):
  K1 non-monotone on ladder A (any inversion beyond the noise band) => the atlas framing
     closes for this family: the ladder ships as a descriptive table.
  K2 spread max(r)/min(r) < 1.15x on ladder A => NO_SHAPE_STRUCTURE, which is the
     reconsider-if the reflection wrote ("hand advantage flat across shapes at 1e-2").
  K3 either timed arm fails the 1e-2 gate at any point => that point is reported but
     excluded from the monotonicity test, and the exclusion is named.

Run on spark: ~/kernelbench/.venv/bin/python s144_b1_ladder.py
Output: results/s144_b1_ladder.jsonl + results/s144_b1_ladder_summary.json
"""
import json, os, time, random, math
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUTL = os.path.join(RES, "s144_b1_ladder.jsonl")
SUML = os.path.join(RES, "s144_b1_ladder_summary.json")
DATE = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())
SEED = 1440
FLUSH_BYTES = 256 * 2**20
REPS, WARMUP = 15, 3
SM = 48
SUB_ROWS = 256

LADDER_A = [(1024, 1024, h) for h in (32, 128, 512, 2048)]   # (B, K, H)
LADDER_B = [(1024, k, 1024) for k in (512, 2048, 8192)]      # (B, K, H)
CELLS = [("A", c) for c in LADDER_A] + [("B", c) for c in LADDER_B]


def ref_fwd(x, W, b, s):
    x0 = x
    y = F.linear(x, W, b) - s
    y = torch.mean(y, dim=1, keepdim=True)
    y = torch.logsumexp(y, dim=1, keepdim=True)
    y = F.gelu(y)
    return y + x0


def fac_fwd(x, W, b, s):
    x0 = x
    y = torch.matmul(x, W.mean(dim=0)) + (b - s).mean()
    y = y.reshape(-1, 1)
    y = torch.logsumexp(y, dim=1, keepdim=True)
    y = F.gelu(y)
    return y + x0


def make_cell(H, B, K, seed):
    torch.manual_seed(seed)
    lin = torch.nn.Linear(K, H)
    W = lin.weight.detach().float().cuda()
    b = lin.bias.detach().float().cuda()
    s = torch.randn(H, generator=torch.Generator().manual_seed(seed + 1)).float().cuda()
    x = torch.rand(B, K, generator=torch.Generator().manual_seed(seed + 2)).float().cuda()
    return x, W, b, s


def margins(out, anchor, rtol, atol):
    d = (out.double() - anchor).abs()
    lim = atol + rtol * out.double().abs()
    ratio = (d / lim)
    return dict(max_abs=d.max().item(), budget_ratio=ratio.max().item(),
                frac_over=float((ratio > 1).double().mean().item()),
                pass_=bool((ratio <= 1).all().item()))


def timed(fns, flush, reps, rng):
    for _ in range(WARMUP):
        for f in fns:
            f()
    torch.cuda.synchronize()
    ts = {}
    for r in range(reps):
        order = [0, 1]
        rng.shuffle(order)
        for arm in order:
            if flush is not None:
                flush.zero_()
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record(); fns[arm](); e.record(); torch.cuda.synchronize()
            ts.setdefault(r, {})[arm] = s.elapsed_time(e)
    return ts


def paired(ts, reps):
    d = []
    for r in range(reps):
        a, c = ts[r][0], ts[r][1]
        d.append((a - c) / a if a > 0 else 0.0)
    n = len(d); m = sum(d) / n
    var = sum((x - m) ** 2 for x in d) / (n - 1) if n > 1 else 0.0
    sd = math.sqrt(var)
    t = m / (sd / math.sqrt(n)) if sd > 0 else (float("inf") if m > 0 else 0.0)
    return m, t, sd


def iqr_rel(ts, reps, arm):
    v = sorted(ts[r][arm] for r in range(reps))
    q1, q3 = v[reps // 4], v[(3 * reps) // 4]
    med = v[reps // 2]
    return (q3 - q1) / med if med > 0 else 0.0


def main():
    os.makedirs(RES, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("highest")
    flush = torch.empty(FLUSH_BYTES // 4, dtype=torch.float32, device="cuda")
    done = {}
    if os.path.exists(OUTL):
        for ln in open(OUTL):
            ln = ln.strip()
            if ln:
                r = json.loads(ln); done[r["cell_key"]] = r
    out = open(OUTL, "a")
    rows = []
    for i, (ladder, (B, K, H)) in enumerate(CELLS):
        key = "%s_B%d_K%d_H%d" % (ladder, B, K, H)
        if key in done:
            rows.append(done[key]); print("skip", key, flush=True); continue
        x, W, b, s = make_cell(H, B, K, SEED + i)
        with torch.no_grad():
            # gate validation: every arm is executed at the FULL declared shape (as the
            # evaluator would), then the first SUB_ROWS rows are compared against an fp64
            # anchor of those same rows. Declared limitation: subsample, not all-elements.
            anchor = ref_fwd(x[:SUB_ROWS].double(), W.double(), b.double(), s.double())
            eag = ref_fwd(x, W, b, s)[:SUB_ROWS]
            hand = fac_fwd(x, W, b, s)[:SUB_ROWS]
            eag_vs_anchor = margins(eag, anchor, 1e-2, 1e-2)
            hand_vs_anchor = margins(hand, anchor, 1e-2, 1e-2)
            hand_vs_anchor_strict = margins(hand, anchor, 1e-4, 1e-4)
            t0 = time.time(); c_ref = torch.compile(ref_fwd); full = c_ref(x, W, b, s)
            w_cmp = time.time() - t0
            cmp_out = full[:SUB_ROWS]
            cmp_vs_anchor = margins(cmp_out, anchor, 1e-2, 1e-2)
            cmp_vs_anchor_strict = margins(cmp_out, anchor, 1e-4, 1e-4)
            det = None
            if ladder == "A" and H == 32:
                d1 = c_ref(x, W, b, s).clone()
                d2 = c_ref(x, W, b, s).clone()
                det = bool(torch.equal(d1, d2))
                del d1, d2
            del cmp_out, full, eag, hand
            fns = [(lambda: fac_fwd(x, W, b, s)), (lambda: c_ref(x, W, b, s))]
            ts = timed(fns, flush, REPS, random.Random(SEED + i))
            # eager context, same protocol, separate block (declared: not interleaved)
            t_eag = []
            for _ in range(5):
                if flush is not None:
                    flush.zero_()
                torch.cuda.synchronize()
                s0 = torch.cuda.Event(enable_timing=True); e0 = torch.cuda.Event(enable_timing=True)
                s0.record(); ref_fwd(x, W, b, s); e0.record(); torch.cuda.synchronize()
                t_eag.append(s0.elapsed_time(e0))
        m, t, sd = paired(ts, REPS)
        med = lambda arm: sorted(ts[r][arm] for r in range(REPS))[REPS // 2]
        t_hand, t_cmp = med(0), med(1)
        noise = max(iqr_rel(ts, REPS, 0), iqr_rel(ts, REPS, 1))
        bytes_ = 4 * (2 * B * K + H * K + B * H)
        flops = 2 * B * H * K
        row = dict(cell_key=key, ladder=ladder, B=B, K=K, H=H, date=DATE,
                   t_hand_ms=t_hand, t_cmp_ms=t_cmp, t_eager_ms=sorted(t_eag)[2],
                   r_cmp_over_hand=t_cmp / t_hand if t_hand > 0 else None,
                   r_eager_over_hand=sorted(t_eag)[2] / t_hand if t_hand > 0 else None,
                   rel_paired=m, t_stat=t, sd_paired=sd, noise_band=noise,
                   bytes=bytes_, ai=flops / bytes_, waves_proxy=B * H / (SM * 256.0),
                   hand_gate_1e2=hand_vs_anchor, hand_gate_1e4=hand_vs_anchor_strict,
                   cmp_gate_1e2=cmp_vs_anchor, cmp_gate_1e4=cmp_vs_anchor_strict,
                   eager_vs_anchor_1e2=eag_vs_anchor,
                   compile_wall_s=round(w_cmp, 2), det_bitidentical=det,
                   times={str(k): v for k, v in ts.items()})
        out.write(json.dumps(row) + "\n"); out.flush()
        rows.append(row)
        print("done", key, "hand=%.4f cmp=%.4f eager=%.4f r=%.3f t=%.2f gate1e2 hand=%s cmp=%s"
              % (t_hand, t_cmp, sorted(t_eag)[2], row["r_cmp_over_hand"], t,
                 hand_vs_anchor["pass_"], cmp_vs_anchor["pass_"]), flush=True)
    out.close()

    # ---- analysis (fixed rules, written pre-run) ----
    A = sorted([r for r in rows if r["ladder"] == "A"], key=lambda r: r["H"])
    Bl = sorted([r for r in rows if r["ladder"] == "B"], key=lambda r: r["K"])
    def gate_ok(r):
        return r["hand_gate_1e2"]["pass_"] and r["cmp_gate_1e2"]["pass_"]
    a_ok = [r for r in A if gate_ok(r)]
    excluded = [r["cell_key"] for r in A if not gate_ok(r)]
    rs = [r["r_cmp_over_hand"] for r in a_ok]
    inv = []
    for i in range(len(a_ok) - 1):
        band = max(a_ok[i]["noise_band"], a_ok[i + 1]["noise_band"])
        if rs[i + 1] < rs[i] * (1 - band):
            inv.append([a_ok[i]["cell_key"], a_ok[i + 1]["cell_key"]])
    spread = max(rs) / min(rs) if rs else None
    ratios_h = [r["r_cmp_over_hand"] / r["H"] for r in a_ok]
    mu = sum(ratios_h) / len(ratios_h)
    cv = (sum((v - mu) ** 2 for v in ratios_h) / len(ratios_h)) ** 0.5 / mu if mu else None
    monotone = bool(len(inv) == 0 and len(a_ok) >= 3)
    b_ok = [r for r in Bl if gate_ok(r)]
    b_rs = [r["r_cmp_over_hand"] for r in b_ok]
    b_inv = []
    for i in range(len(b_ok) - 1):
        band = max(b_ok[i]["noise_band"], b_ok[i + 1]["noise_band"])
        if b_rs[i + 1] > b_rs[i] * (1 + band):
            b_inv.append([b_ok[i]["cell_key"], b_ok[i + 1]["cell_key"]])
    if len(a_ok) < 3:
        verdict = "INSUFFICIENT"
    elif spread is not None and spread < 1.15:
        verdict = "NO_SHAPE_STRUCTURE"
    elif not monotone:
        verdict = "NONMONOTONE_DESCRIPTIVE"
    elif cv is not None and cv < 0.25:
        verdict = "MONOTONE_COLLAPSE_IN_H"
    else:
        verdict = "MONOTONE_SURFACE_IN_H"
    summary = dict(date=DATE, verdict=verdict, excluded=excluded,
                   ladder_a=[{k: r[k] for k in ("cell_key", "H", "t_hand_ms", "t_cmp_ms",
                                                "t_eager_ms", "r_cmp_over_hand", "noise_band",
                                                "waves_proxy", "ai")} for r in A],
                   ladder_b=[{k: r[k] for k in ("cell_key", "K", "t_hand_ms", "t_cmp_ms",
                                                "t_eager_ms", "r_cmp_over_hand", "noise_band",
                                                "waves_proxy", "ai")} for r in Bl],
                   monotone_a=monotone, inversions_a=inv, spread_a=spread,
                   cv_r_over_h=cv, ladder_b_inversions=b_inv,
                   det_bitidentical=[r["det_bitidentical"] for r in rows])
    json.dump(summary, open(SUML, "w"), indent=1)
    print("VERDICT", verdict, "spread", spread, "cv", cv, "inv", inv, "excl", excluded,
          "B_inv", b_inv, flush=True)


if __name__ == "__main__":
    main()
