#!/usr/bin/env python3
"""s136 — per-(task, procedure) reference budget share on 8 benchmark gemm rows (Moonshot, reflection
gqqJt's missing connection). Prereg: lab/s136_prereg.md, frozen pre-run.

8 draws (s110 protocol, seeds 0..7) x 3 declared procedures (P_B shipped, P_A strict, P_M medium), one
chunked fp64 anchor per draw, per-draw rho/frac at 1e-4 and 1e-2, and the 1e-4 attribution counts
(n_fail on |cand-ref|, n_ref_induced on |ref-anchor|) in row chunks.

Emits results/s136_benchmark_share.jsonl and results/s136_summary.json.
"""
import json
import os
import signal
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kb_draw

TASKS = [(1, 6), (1, 15), (2, 28), (2, 33), (2, 53), (2, 63), (2, 75), (2, 88)]
SEEDS = list(range(8))
GATES = [(1e-4, 1e-4), (1e-2, 1e-2)]
ARMS = ("P_B", "P_A", "P_M")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
CFG_ALARM_S = 420
CHUNK = 1 << 18


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout("config exceeded %ds" % CFG_ALARM_S)


signal.signal(signal.SIGALRM, _alarm)


def set_proc(arm):
    torch.backends.cudnn.allow_tf32 = True
    if arm == "P_B":
        torch.set_float32_matmul_precision("high")
    elif arm == "P_A":
        torch.set_float32_matmul_precision("highest")
    elif arm == "P_M":
        torch.set_float32_matmul_precision("medium")
    elif arm == "P_OFF":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
    else:
        raise ValueError(arm)


def attr_counts(cand, ref, anchor, atol, rtol):
    """Chunked: n_fail on |cand-ref|>thr, n_ref_induced on that set where |ref-anchor|>thr."""
    cf = cand.reshape(-1, cand.shape[-1]) if cand.dim() > 1 else cand.reshape(-1, 1)
    rf = ref.reshape(-1, ref.shape[-1]) if ref.dim() > 1 else ref.reshape(-1, 1)
    af = anchor.reshape(-1, anchor.shape[-1]) if anchor.dim() > 1 else anchor.reshape(-1, 1)
    n_fail = 0
    n_ref = 0
    for i in range(0, cf.shape[0], CHUNK):
        j = min(i + CHUNK, cf.shape[0])
        thr = atol + rtol * af[i:j].abs()
        fail = (cf[i:j].double() - rf[i:j].double()).abs() > thr
        refover = (rf[i:j].double() - af[i:j]).abs() > thr
        n_fail += int(fail.sum())
        n_ref += int((fail & refover).sum())
    return n_fail, n_ref


def run_task(level, pid, rows):
    for seed in SEEDS:
        cell = {"task": f"L{level}/{pid}", "level": level, "problem_id": pid, "seed": seed,
                "status": "ok", "arms": {}, "attr": {}}
        signal.alarm(CFG_ALARM_S)
        try:
            m, ins, fname = kb_draw.build(level, pid, seed, protocol="s110")
            cell["task_file"] = fname
            anchor, info = kb_draw.fp64_anchor_ex(m, ins)
            sc = info.get("self_check") if isinstance(info, dict) else None
            cell["anchor_info"] = info
            cell["anchor_selfcheck_rel"] = (sc.get("rel") if isinstance(sc, dict) else None)
            outs = {}
            for arm in ARMS:
                set_proc(arm)
                with torch.no_grad():
                    ref = m(*ins)
                torch.cuda.synchronize()
                outs[arm] = torch.as_tensor(ref).float().clone()
                del ref
                out = {"rho": {}, "frac": {}, "maxabs": {}}
                for atol, rtol in GATES:
                    key = f"{atol:g}"
                    r = kb_draw.frac_vs_anchor(outs[arm], anchor, atol=atol, rtol=rtol)
                    out["rho"][key] = float(r["rho_ew"])
                    out["frac"][key] = float(r["frac"])
                    out["maxabs"][key] = float((outs[arm].double() - anchor).abs().max())
                cell["arms"][arm] = out
            # attribution at the strict gate
            for name, (cref, ccand) in {"share_B": ("P_B", "P_A"), "share_A": ("P_A", "P_B"),
                                        "share_M": ("P_M", "P_A")}.items():
                nf, nr = attr_counts(outs[ccand], outs[cref], anchor, 1e-4, 1e-4)
                cell["attr"][name] = {"n_fail": nf, "n_ref_induced": nr,
                                      "share": (nr / nf if nf else None)}
            # controls on seed 0
            if seed == 0:
                set_proc("P_OFF")
                with torch.no_grad():
                    r_off = torch.as_tensor(m(*ins)).float().clone()
                set_proc("P_A")
                with torch.no_grad():
                    r_a = torch.as_tensor(m(*ins)).float().clone()
                cell["K0_cudnn_inert"] = {"bit_identical": bool(torch.equal(r_off, r_a)),
                                          "maxabs": float((r_off - r_a).abs().max())}
                cell["K0_M_equals_B"] = {"bit_identical": bool(torch.equal(outs["P_M"], outs["P_B"])),
                                         "maxabs": float((outs["P_M"] - outs["P_B"]).abs().max())}
                set_proc("P_B")
                with torch.no_grad():
                    r1 = torch.as_tensor(m(*ins)).float().clone()
                    r2 = torch.as_tensor(m(*ins)).float().clone()
                cell["K1_repeat"] = {"bit_identical": bool(torch.equal(r1, r2)),
                                     "maxabs": float((r1 - r2).abs().max()),
                                     "rho_repeat": float(kb_draw.frac_vs_anchor(r2, anchor)["rho_ew"])}
                del r_off, r_a, r1, r2
            del outs, m, ins, anchor
            torch.cuda.empty_cache()
        except Timeout as e:
            cell["status"] = f"timeout: {e}"
        except Exception as e:
            cell["status"] = f"{type(e).__name__}: {e}"
        finally:
            signal.alarm(0)
        rows.append(cell)
        print(f"{cell['task']} seed {seed} {cell['status']}", flush=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    t0 = time.time()
    for level, pid in TASKS:
        run_task(level, pid, rows)
    with open(os.path.join(OUT_DIR, "s136_benchmark_share.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = {"tasks": [f"L{l}/{p}" for l, p in TASKS], "n_rows": len(rows),
               "ok": sum(1 for r in rows if r["status"] == "ok"), "wall_s": time.time() - t0,
               "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(os.path.join(OUT_DIR, "s136_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
