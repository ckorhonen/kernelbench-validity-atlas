#!/usr/bin/env python
"""s179_draw_inheritance.py — inheritance over DRAW POPULATIONS, and the chunked/fallback-arm accuracy probe.

PREREG (frozen before the completed run; commit precedes execution).

Follow-up debt from s174/s174b (ATLAS_A44): the pair-coordinate join was measured on ONE draw per task. A
reviewer's first question is whether "a near-exact arm inherits the reference's verdict" is a draw-stable
property or a lucky draw. This leg states it over a declared draw population, and answers the adjacent
question s174b raised as observed: the cudnn-disabled convT fallback arm was itself near-exact
(alpha 5.69e-4) and inherited the same 17.93%. Is cudnn-disabled systematically more accurate than the
TF32 reference on convT, or was that one draw?

Population (rule, not outcome): T1 = level-1 task 55 (conv_standard_2D, reference exceeds at 1e-4 in s71/s174);
T3 = level-1 task 57 (conv_transpose_2D, reference exceeds in s71/s174b). Draws = the s110 protocol
(kb_draw.build(protocol="s110"), seeds 0..7), i.e. the draw population under which every recorded map frac
was produced. 8 draws x 2 tasks.

Arms, same model instance and same inputs within a draw:
  A0  default fp32 reference (cudnn tf32 on, matmul tf32 off) — the benchmark's shipped default procedure
  A2  fp64-accumulated-then-rounded (alpha ~ 0 by construction)
  A3  declared chunked interior: conv split into 4 input-channel groups summed in fp32; convT split the
      same way over input channels. If the chunked arm cannot be constructed, record missing (no fallback).
  A4  cudnn-disabled fp32 realization (the s174b observed near-exact fallback)

Quantities per arm and draw, both gates (1e-4 fp32 gate, 1e-2 reduced-precision gate), chunked fp64 anchor:
  alpha = ||C-X||_2 / ||A0-X||_2, frac_over (evaluator-exact vs A0, candidate-scaled),
  tail_overlap = |cand-fail set ∩ ref-over set| / |cand-fail set|, rho_max of the reference, engine names.

Pre-registered predictions and kill clauses (frozen):
  P1 INHERITANCE_OVER_DRAWS: on every draw where the reference exceeds at 1e-4, A2 fails with frac_over > 0
     and tail_overlap >= 0.9. KILL_ACCURACY_SUFFICES_DRAW fires if A2 passes (frac_over == 0) on any
     exceed-draw => inheritance is draw-conditional and the grammar collapses to a tolerance statement there.
  P2 ACCURACY_PROBE: A4 (cudnn-disabled) is systematically more accurate than the TF32 reference on convT:
     CUDNN_OFF_SYSTEMATIC if alpha_A4 <= 0.5 on >=6/8 draws AND median <= 0.5; else NOT_SYSTEMATIC.
  P3 A2 and A4 pass at the 1e-2 reduced-precision gate on every draw (the shipped fp32 gate 1e-4 is where the
     pair property binds).
  P4 A3's own verdict is recorded, not predicted (chunked interior is a declared construction).
Controls: C1 A0 repeated in-process must be bit-identical per draw (s174 K1); C2 anchor self-check rel <= 1e-12;
C3 engine names printed for A0 and A4 every draw (a missing label is recorded, not repaired).
"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

LAB = os.path.expanduser("~/kb-lab")
sys.path.insert(0, LAB)
import kb_draw as KD

OUT = os.path.join(LAB, "results", "s179_draw_inheritance.jsonl")
SUMOUT = os.path.join(LAB, "results", "s179_draw_inheritance_summary.json")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
TASKS = [("T1", 1, 55), ("T3", 1, 57)]
SEEDS = list(range(8))
ATOL = {"1e-4": 1e-4, "1e-2": 1e-2}


def cast(x, dtype):
    if isinstance(x, torch.Tensor):
        return x.to(device="cuda", dtype=dtype) if x.is_floating_point() else x.to(device="cuda")
    if isinstance(x, (list, tuple)):
        return type(x)(cast(v, dtype) for v in x)
    return x


def first_tensor(o):
    if isinstance(o, torch.Tensor):
        return o
    if isinstance(o, (list, tuple)):
        for v in o:
            t = first_tensor(v)
            if t is not None:
                return t
    return None


def run(m, ins, dtype):
    with torch.no_grad():
        return first_tensor(m(*[cast(x, dtype) for x in ins]))


def chunked_conv(m, ins, groups=4):
    convs = [mm for mm in m.modules() if isinstance(mm, torch.nn.Conv2d)]
    if len(convs) != 1 or convs[0].groups != 1:
        return None
    conv = convs[0]
    x = cast(ins[0], torch.float32)
    w = conv.weight.detach().float()
    b = conv.bias.detach().float() if conv.bias is not None else None
    cin = x.shape[1]
    if cin % groups:
        return None
    parts = []
    for g in range(groups):
        sl = slice(g * cin // groups, (g + 1) * cin // groups)
        parts.append(F.conv2d(x[:, sl].contiguous(), w[:, sl].contiguous(), None,
                              conv.stride, conv.padding, conv.dilation, conv.groups))
    out = parts[0]
    for p in parts[1:]:
        out = out + p
    if b is not None:
        out = out + b.view(1, -1, *([1] * (out.dim() - 2)))
    return out


def chunked_convt(m, ins, groups=4):
    convs = [mm for mm in m.modules() if isinstance(mm, torch.nn.ConvTranspose2d)]
    if len(convs) != 1 or convs[0].groups != 1:
        return None
    conv = convs[0]
    x = cast(ins[0], torch.float32)
    w = conv.weight.detach().float()
    b = conv.bias.detach().float() if conv.bias is not None else None
    cin = x.shape[1]
    if cin % groups:
        return None
    parts = []
    for g in range(groups):
        sl = slice(g * cin // groups, (g + 1) * cin // groups)
        # ConvTranspose2d weight is (in_channels, out_channels/groups, kH, kW): slice dim0.
        parts.append(F.conv_transpose2d(x[:, sl].contiguous(), w[sl].contiguous(), None,
                                        conv.stride, conv.padding, conv.output_padding,
                                        conv.groups, conv.dilation))
    out = parts[0]
    for p in parts[1:]:
        out = out + p
    if b is not None:
        out = out + b.view(1, -1, *([1] * (out.dim() - 2)))
    return out


def engine_name(fn):
    try:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
        names = set()
        for e in prof.key_averages():
            if e.device_type == torch.autograd.DeviceType.CUDA and e.key != "cudaLaunchKernel":
                names.add(e.key)
        return sorted(names)[:4] or ["NONE"]
    except Exception as ex:
        return ["PROFILER_FAILED:%s" % type(ex).__name__]


def metrics(a0_64, x_64, c_64, n_total):
    out = {}
    d_ref = a0_64 - x_64
    n_ref = float(torch.linalg.vector_norm(d_ref))
    del d_ref
    d_cand = c_64 - x_64
    n_cand = float(torch.linalg.vector_norm(d_cand))
    del d_cand
    out["alpha"] = (n_cand / n_ref) if n_ref > 0 else None
    for tag, tol in ATOL.items():
        thr = tol + tol * c_64.abs()
        fail = (c_64 - a0_64).abs() > thr
        refover = (a0_64 - x_64).abs() > thr
        nf = int(fail.sum())
        nover = int(refover.sum())
        inter = int((fail & refover).sum())
        rho = float(((a0_64 - x_64).abs() / thr).max())
        out[tag] = {"frac_over": nf / n_total, "n_fail": nf, "n_ref_over": nover,
                    "tail_overlap": (inter / nf) if nf else None, "rho_max": rho,
                    "verdict": "fail" if nf else "pass"}
        del thr, fail, refover
    out["n_total"] = n_total
    return out


def main():
    torch.cuda.init()
    t0 = time.time()
    summary = {"rows": [], "draws": [], "kills": {}, "controls": {}}
    with open(OUT, "w") as fh:
        for tag, level, pid in TASKS:
            for seed in SEEDS:
                m, ins, fname = KD.build(level, pid, seed, protocol="s110")
                torch.backends.cudnn.allow_tf32 = True
                torch.backends.cuda.matmul.allow_tf32 = False
                a0 = run(m, ins, torch.float32)
                a0_rep = run(m, ins, torch.float32)
                anchor, ainfo = KD.fp64_anchor_ex(m, ins, chunk=16)
                x64 = anchor.reshape(-1)
                a2 = x64.float()
                a3 = chunked_conv(m, ins) if "conv_transpose" not in fname else chunked_convt(m, ins)
                a3_note = "chunked" if a3 is not None else "missing"
                torch.backends.cudnn.enabled = False
                a4 = run(m, ins, torch.float32)
                torch.backends.cudnn.enabled = True
                eng0 = engine_name(lambda: run(m, ins, torch.float32))

                def _off():
                    torch.backends.cudnn.enabled = False
                    r = run(m, ins, torch.float32)
                    torch.backends.cudnn.enabled = True
                    return r
                eng4 = engine_name(_off)
                a0_64 = a0.double().reshape(-1)
                n_total = int(a0_64.numel())
                row = {"task": tag, "problem_id": pid, "name": fname, "draw_seed": seed,
                       "n_total": n_total, "anchor_path": ainfo.get("path"),
                       "anchor_self_check": (ainfo.get("self_check") or {}).get("rel"),
                       "k1_a0_repeat_bit_identical": bool(torch.equal(a0, a0_rep)),
                       "a3_construction": a3_note, "engine_A0": eng0, "engine_A4": eng4, "arms": {}}
                for arm, val in (("A0", a0), ("A2", a2), ("A3", a3), ("A4", a4)):
                    if val is None:
                        row["arms"][arm] = {"missing": True}
                        continue
                    c_64 = val.double().reshape(-1)
                    mm = metrics(a0_64, x64, c_64, n_total)
                    mm["engine"] = eng0 if arm == "A0" else (["fp64_model_cast"] if arm == "A2" else
                                                             (eng4 if arm == "A4" else [a3_note]))
                    row["arms"][arm] = mm
                    del c_64
                row["ref_exceeds_1e-4"] = bool(row["arms"]["A0"]["1e-4"]["n_ref_over"] > 0)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                summary["rows"].append(row)
                r4 = row["arms"]["A0"]["1e-4"]
                print(tag, seed, "ref rho", round(r4["rho_max"], 3), "ref_over", round(r4["n_ref_over"] / n_total, 5),
                      "| A2", row["arms"]["A2"]["1e-4"]["verdict"], round(row["arms"]["A2"]["1e-4"]["frac_over"], 5),
                      "alpha", None if row["arms"]["A2"]["alpha"] is None else round(row["arms"]["A2"]["alpha"], 6),
                      "ov", row["arms"]["A2"]["1e-4"]["tail_overlap"],
                      "| A4 alpha", None if row["arms"]["A4"]["alpha"] is None else round(row["arms"]["A4"]["alpha"], 7),
                      "| A3", row["arms"]["A3"]["1e-4"]["verdict"], flush=True)
                del a0, a0_rep, a2, a3, a4, a0_64, x64, anchor
                torch.cuda.empty_cache()
    # frozen scoring
    kills = {}
    for tag in ("T1", "T3"):
        rows = [r for r in summary["rows"] if r["task"] == tag]
        ex = [r for r in rows if r["ref_exceeds_1e-4"]]
        inh = [r for r in ex if r["arms"]["A2"]["1e-4"]["verdict"] == "fail"
               and (r["arms"]["A2"]["1e-4"]["tail_overlap"] or 0) >= 0.9]
        kills[tag] = {"n_draws": len(rows), "n_ref_exceed": len(ex), "n_inherit": len(inh),
                      "ref_frac_med": (sorted(r["arms"]["A0"]["1e-4"]["n_ref_over"] / r["n_total"] for r in rows)[len(rows) // 2]),
                      "ref_rho_range": [min(r["arms"]["A0"]["1e-4"]["rho_max"] for r in rows),
                                        max(r["arms"]["A0"]["1e-4"]["rho_max"] for r in rows)],
                      "a2_alpha_med": (sorted(r["arms"]["A2"]["alpha"] for r in rows)[len(rows) // 2]),
                      "a4_alpha_med": (sorted(r["arms"]["A4"]["alpha"] for r in rows)[len(rows) // 2]),
                      "a4_alpha_frac_le_0.5": sum(1 for r in rows if (r["arms"]["A4"]["alpha"] or 9) <= 0.5),
                      "a4_inherits": sum(1 for r in ex if r["arms"]["A4"]["1e-4"]["verdict"] == "fail"
                                         and (r["arms"]["A4"]["1e-4"]["tail_overlap"] or 0) >= 0.9),
                      "a2_pass_at_1e-2": sum(1 for r in rows if r["arms"]["A2"]["1e-2"]["verdict"] == "pass"),
                      "a4_pass_at_1e-2": sum(1 for r in rows if r["arms"]["A4"]["1e-2"]["verdict"] == "pass")}
    t1 = kills["T1"]
    kills["INHERITANCE_OVER_DRAWS"] = bool(t1["n_ref_exceed"] == t1["n_draws"] and t1["n_inherit"] == t1["n_draws"])
    kills["KILL_ACCURACY_SUFFICES_DRAW"] = bool(t1["n_inherit"] < t1["n_ref_exceed"])
    kills["CUDNN_OFF_SYSTEMATIC"] = bool(t1["a4_alpha_frac_le_0.5"] >= 6 and (t1["a4_alpha_med"] or 9) <= 0.5
                                        and kills["T3"]["a4_alpha_frac_le_0.5"] >= 6
                                        and (kills["T3"]["a4_alpha_med"] or 9) <= 0.5)
    summary["kills"] = kills
    summary["controls"] = {
        "c1_all_repeat_identical": all(r["k1_a0_repeat_bit_identical"] for r in summary["rows"]),
        "c2_anchor_self_check_max": max((r["anchor_self_check"] or 0) for r in summary["rows"]),
        "c3_engine_labels_present": all(r["engine_A0"] and r["engine_A0"][0] != "NONE" for r in summary["rows"]),
    }
    summary["wall_s"] = round(time.time() - t0, 1)
    json.dump(summary, open(SUMOUT, "w"), indent=1)
    print("SUMMARY", json.dumps({"kills": summary["kills"], "controls": summary["controls"],
                                 "wall_s": summary["wall_s"]}))


if __name__ == "__main__":
    main()
