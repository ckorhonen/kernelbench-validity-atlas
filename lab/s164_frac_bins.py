#!/usr/bin/env python3
"""s164 — per-bin decomposition of the exceedance fraction: does frac move because the input population
moves (E1), because the error tail moves inside a fixed population (E3), or because the kernel is
nondeterministic on identical inputs (E2)?

WHY: s160b measured a dissociation on 8/8 cells — the residual scale is draw-stable while the exceedance
fraction is not — and s161b then found the scale orders the fraction within a cell on 5/8 but left L2/48 an
unattributed lottery (operands fixed to five significant figures, constant element count, one engine on
16/16 draws, yet sigma spans 9.7e-6..3.2e-5 and frac 0..8.72e-3). The strategic reflection xC5kWF9PQKlEx1uX
names this as the load-bearing question: if frac is a property of the input population then admission is a
task-level property a declared draw protocol can pin down; if it is a rounding lottery then admission is
irreducibly a distribution. Those two readings imply opposite recommendations to benchmark users, so the
decomposition — not another global correlation — is the measurement that decides it.

PREREG (frozen before the run; committed before any row exists):

Population: L2/48 (conv, the lottery cell), L2/93 (conv_transpose, s161 cancellation-linked), L2/100
(conv_transpose, largest recorded draw spread). 8 draws each, seeds 0..7, built with
kb_draw.build(protocol="s110") so every frac is comparable row-for-row with the recorded map.

Measured per (cell, draw), no fitted parameter:
 M1 the reference output C under the harness-default flags (tf32 both, as s160) and the chunked fp64
    anchor R64 with its self-check.
 M2 the per-bin decomposition of the strict reference-scaled statistic frac = #{|C-R64| > g(1+|R64|)}/n at
    g=1e-4, binned by relative magnitude |R64|/rms|R64| in decades: [0,1e-3),[1e-3,1e-2),[1e-2,1e-1),
    [1e-1,1),[1,10),[10,inf). Per bin: mass_b = count/n and rate_b = P(exceed | bin). The identity
    frac = sum_b mass_b*rate_b is checked per row; a relative residual > 1e-12 is reported, not repaired.
 M3 per-draw scale and conditioning: sigma_meas = rms(C-R64), rms|C|, max|C|, rms|X| of the primary input,
    cancel = rms|C|/rms|X|, u = sigma_meas/(2^-11*rms|C|).
 M4 E2 kill test: the same inputs are run through the same model a second time in the same process; the
    elementwise max difference and the repeat's frac are recorded.

FROZEN ROUTING RULE, evaluated in this order:
 R0 E2_FIRED if on any of the 24 (cell,draw) pairs the repeat run's exceedance count differs from the
    first run's. If it fires, E2 takes priority as that cell's explanation and is reported with the
    element-set overlap; otherwise E2_KILLED on these cells.
 R1 E1_ROUTE (input population) for a cell if CV_across_draws(mass_active) >= 0.5 AND
    CV_across_draws(rate_active) < 0.5 AND V_mass >= 2*V_rate, where active bins are those with any
    exceedance in any draw, mass_active is their summed mass, rate_active the pooled rate over them,
    V_mass = sum_b Var_d(mass_b)*mean_d(rate_b)^2 and V_rate = sum_b mean_d(mass_b)^2*Var_d(rate_b).
 R2 E3_ROUTE (tail shape) for a cell if CV(rate_active) >= 0.5 AND V_rate >= 2*V_mass.
 R3 MIXED otherwise; NO_MOVEMENT if frac is 0 on every draw of the cell.
 Aggregate: GLOBAL_<route> if all three cells route the same; PER_CELL if they differ, in which case the
 deliverable is a per-task interval and the aggregate claim is only the per-cell map.

 FOLDED s154 (nine ticks overdue): engine class is invariant on exactly these three cells (s112: one primary
 engine on 16/16 draws each, committed), and accumulation depth is constant within a cell, so the cluster key
 reduces to the measured conditioning coordinates. Test: within-cell Spearman(frac, cancel) and
 Spearman(frac, u) over the 8 draws; s154's bar is |rho| >= 0.4. Kill: no coordinate reaches the bar in a
 cell => that cell's within-cell movement is unattributed and the constant ships per-draw for it.

Declared non-claims: three cells, 8 draws, sm_120, rev 423217d, harness-default reference (tf32 both),
reference-scaled statistic (the shipped orientation per s157), chunked fp64 anchor is an approximation, and
E2 is tested within-process only (cross-process algorithm variability is s104b's result and is cited, not
retested here).

Outputs: results/s164_frac_bins.jsonl, results/s164_summary.json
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

OUT = os.path.join(LAB, "results", "s164_frac_bins.jsonl")
SUM = os.path.join(LAB, "results", "s164_summary.json")
GATE = 1e-4
U = 2.0 ** -11
CHUNK = 1 << 22
ALARM = 420
WALL_CAP = 1900
NDRAW = 8
CELLS = [(2, 48, "conv"), (2, 93, "conv_transpose"), (2, 100, "conv_transpose")]
REL_EDGES = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
NBIN = len(REL_EDGES) + 1
REF_B = (True, True)


class Timeout(Exception):
    pass


def _alarm(s, f):
    raise Timeout("task exceeded %ds" % ALARM)


signal.signal(signal.SIGALRM, _alarm)


def set_flags(mm, cc):
    torch.backends.cuda.matmul.allow_tf32 = bool(mm)
    torch.backends.cudnn.allow_tf32 = bool(cc)


def moments(t):
    flat = t.detach().reshape(-1)
    n = flat.numel()
    sq, i = 0.0, 0
    while i < n:
        j = min(n, i + CHUNK)
        blk = flat[i:j].double()
        sq += float((blk * blk).sum().item())
        i = j
    return dict(numel=n, rms=math.sqrt(sq / n) if n else None)


def bin_decomp(ref, anchor, g, rms_ref, edges):
    """counts per relative-magnitude bin, exceed counts per bin, sigma_meas, maxabs."""
    rf = ref.detach().reshape(-1)
    an = anchor.detach().reshape(-1)
    n = rf.numel()
    bnd = torch.tensor(edges, dtype=torch.float64, device=an.device)
    counts = torch.zeros(NBIN, dtype=torch.float64, device=an.device)
    overs = torch.zeros(NBIN, dtype=torch.float64, device=an.device)
    sq, mx = 0.0, 0.0
    i = 0
    while i < n:
        j = min(n, i + CHUNK)
        a = an[i:j].double()
        d = (rf[i:j].double() - a).abs()
        rel = a.abs() / rms_ref
        idx = torch.bucketize(rel, bnd)
        counts += torch.bincount(idx, minlength=NBIN).double()
        thr = g * (1.0 + a.abs())
        overs += torch.bincount(idx[d > thr], minlength=NBIN).double()
        sq += float((d * d).sum().item())
        mx = max(mx, float(d.max().item()))
        i = j
    counts = counts.tolist()
    overs = overs.tolist()
    return dict(n=n, counts=counts, overs=overs, sigma_meas=math.sqrt(sq / n), maxabs=mx,
                frac=sum(overs) / n)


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


def cv(v):
    m = st.mean(v)
    return st.pstdev(v) / m if m else None


def var(v):
    return st.pvariance(v) if len(v) > 1 else 0.0


def main():
    torch.cuda.init()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").close()
    t0 = time.time()
    rows = []
    with open(OUT, "a") as f:
        for level, pid, opc in CELLS:
            for d in range(NDRAW):
                if time.time() - t0 > WALL_CAP:
                    f.write(json.dumps(dict(level=level, problem_id=pid, op_class=opc, draw=d,
                                            status="wall_capped")) + "\n")
                    continue
                rec = dict(level=level, problem_id=pid, op_class=opc, draw=d, seed=d)
                tw = time.time()
                try:
                    signal.alarm(ALARM)
                    set_flags(*REF_B)
                    m, ins, fname = kb_draw.build(level, pid, seed=d, protocol="s110")
                    rec["task_file"] = fname
                    with torch.no_grad():
                        c1 = torch.as_tensor(m(*ins)).float()
                    xm = moments(ins[0]) if torch.is_tensor(ins[0]) else None
                    anchor = kb_draw.fp64_anchor(m, ins, chunk=8)
                    info = dict(kb_draw.LAST_ANCHOR_INFO)
                    rec["anchor"] = dict(path=info.get("path"),
                                         self_rel=((info.get("self_check") or {}).get("rel")
                                                   if isinstance(info.get("self_check"), dict) else None))
                    rm = moments(anchor)
                    rec["ref_out"] = moments(c1)
                    rec["input"] = xm
                    b1 = bin_decomp(c1, anchor, GATE, rm["rms"], REL_EDGES)
                    # E2: same inputs, same process, second call
                    with torch.no_grad():
                        c2 = torch.as_tensor(m(*ins)).float()
                    rec["e2_max_abs_diff"] = float((c2 - c1).abs().max().item())
                    b2 = bin_decomp(c2, anchor, GATE, rm["rms"], REL_EDGES)
                    rec["decomp"] = b1
                    rec["decomp_repeat"] = dict(counts=b2["counts"], overs=b2["overs"], frac=b2["frac"])
                    rec["e2_frac_diff"] = b2["frac"] - b1["frac"]
                    rec["identity_residual"] = abs(
                        sum(mb * rb for mb, rb in zip(b1["counts"], b1["overs"])) / b1["n"] - b1["frac"])
                    rec["cancel"] = (rm["rms"] / xm["rms"]) if xm and xm["rms"] else None
                    rec["u"] = (b1["sigma_meas"] / (U * rm["rms"])) if rm["rms"] else None
                    rec["status"] = "ok"
                    del c1, c2, anchor
                    torch.cuda.empty_cache()
                except Exception as e:
                    rec["status"] = "error"
                    rec["err"] = repr(e)[:300]
                signal.alarm(0)
                rec["wall_s"] = round(time.time() - tw, 2)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                rows.append(rec)
                print("row", level, pid, d, rec.get("status"), rec.get("wall_s"), "%.0fs" % (time.time() - t0),
                      flush=True)
            print("done", level, pid, "%.0fs" % (time.time() - t0), flush=True)

    ok = [r for r in rows if r.get("status") == "ok"]
    e2_hits = [r for r in ok if abs(r.get("e2_frac_diff") or 0) > 0]
    e2_identical = [r for r in ok if (r.get("e2_max_abs_diff") or 1) == 0.0]

    cells = []
    for level, pid, opc in CELLS:
        rs = [r for r in ok if r["level"] == level and r["problem_id"] == pid]
        if not rs:
            cells.append(dict(key=f"{level}/{pid}", op_class=opc, n=0, route="NO_DATA"))
            continue
        fr = [r["decomp"]["frac"] for r in rs]
        mass = [[r["decomp"]["counts"][b] / r["decomp"]["n"] for r in rs] for b in range(NBIN)]
        rate = [[(r["decomp"]["overs"][b] / r["decomp"]["counts"][b]) if r["decomp"]["counts"][b] else 0.0
                 for r in rs] for b in range(NBIN)]
        active = [b for b in range(NBIN) if any(x > 0 for x in rate[b])]
        mass_act = [sum(mass[b][i] for b in active) for i in range(len(rs))] if active else [0.0] * len(rs)
        rate_act = [(sum(r["decomp"]["overs"][b] for b in active) /
                     max(sum(r["decomp"]["counts"][b] for b in active), 1)) for r in rs] if active else [0.0] * len(rs)
        v_mass = sum(var(mass[b]) * st.mean(rate[b]) ** 2 for b in active) if active else 0.0
        v_rate = sum(st.mean(mass[b]) ** 2 * var(rate[b]) for b in active) if active else 0.0
        cvm, cvr = cv(mass_act), cv(rate_act)
        if all(x == 0 for x in fr):
            route = "NO_MOVEMENT"
        elif cvm is not None and cvr is not None and cvm >= 0.5 and cvr < 0.5 and v_mass >= 2 * v_rate:
            route = "E1_ROUTE"
        elif cvr is not None and cvr >= 0.5 and v_rate >= 2 * v_mass:
            route = "E3_ROUTE"
        else:
            route = "MIXED"
        cancel = [r["cancel"] for r in rs if r.get("cancel")]
        uu = [r["u"] for r in rs if r.get("u")]
        rho_cancel = spearman(fr[:len(cancel)], cancel) if len(cancel) >= 4 and len(set(fr)) > 1 else None
        rho_u = spearman(fr[:len(uu)], uu) if len(uu) >= 4 and len(set(fr)) > 1 else None
        s154 = "UNATTRIBUTED" if not any(
            x is not None and abs(x) >= 0.4 for x in (rho_cancel, rho_u)) else "ATTRIBUTED"
        cells.append(dict(key=f"{level}/{pid}", op_class=opc, n=len(rs),
                          frac=fr, frac_min=min(fr), frac_max=max(fr), frac_cv=cv(fr),
                          bins=[dict(b=b, mass_mean=st.mean(mass[b]) if mass[b] else 0.0,
                                     mass_cv=cv(mass[b]) if mass[b] else None,
                                     rate_mean=st.mean(rate[b]) if rate[b] else 0.0,
                                     rate_cv=cv(rate[b]) if rate[b] else None,
                                     rate_max=max(rate[b]) if rate[b] else 0.0) for b in range(NBIN)],
                          active_bins=active, mass_active_cv=cvm, rate_active_cv=cvr,
                          v_mass=v_mass, v_rate=v_rate, route=route,
                          rho_frac_cancel=rho_cancel, rho_frac_u=rho_u, s154=s154,
                          sigma=[r["decomp"]["sigma_meas"] for r in rs],
                          cancel=[r.get("cancel") for r in rs], u=[r.get("u") for r in rs],
                          e2_frac_diff=[r.get("e2_frac_diff") for r in rs]))

    routes = [c.get("route") for c in cells]
    if all(x == routes[0] for x in routes) and routes[0] not in (None, "NO_DATA", "NO_MOVEMENT"):
        agg = "GLOBAL_" + routes[0]
    else:
        agg = "PER_CELL"

    out = dict(script="lab/s164_frac_bins.py", prereg="docstring, frozen before run", gate=GATE, u=U,
               rel_edges=REL_EDGES, n_rows=len(rows), n_ok=len(ok), n_cells=len(cells),
               e2_hits=len(e2_hits), e2_bit_identical=len(e2_identical),
               e2_max_abs_diff=max([r.get("e2_max_abs_diff") or 0 for r in ok], default=None),
               e2_frac_diff_max=max([abs(r.get("e2_frac_diff") or 0) for r in ok], default=None),
               identity_residual_max=max([r.get("identity_residual") or 0 for r in ok], default=None),
               aggregate=agg, cells=cells)
    json.dump(out, open(SUM, "w"), indent=1)
    print("AGG", agg)
    print("E2 hits", len(e2_hits), "identical", len(e2_identical), "maxdiff", out["e2_max_abs_diff"])
    for c in cells:
        print(c["key"], c.get("route"), "n", c.get("n"), "frac", c.get("frac_min"), c.get("frac_max"),
              "cvm", c.get("mass_active_cv"), "cvr", c.get("rate_active_cv"),
              "vm/vr", c.get("v_mass"), c.get("v_rate"), "s154", c.get("s154"),
              "rho_c", c.get("rho_frac_cancel"), "rho_u", c.get("rho_frac_u"))


if __name__ == "__main__":
    main()
