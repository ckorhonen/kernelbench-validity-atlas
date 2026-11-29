#!/usr/bin/env python3
"""s133 — procedure-keyed variance decomposition (Moonshot M1). Prereg: lab/s133_prereg.md.

One tuple (L1/14), 8 draws under the s110 protocol, three declared procedures, one fp64 anchor per draw.
Emits results/s133_procedure_decomp.jsonl (24 cells) and results/s133_summary.json.
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kb_draw

LEVEL, PID = 1, 14
SEEDS = list(range(8))
GATES = [(1e-4, 1e-4), (1e-2, 1e-2)]
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
ARMS = ("P_B", "P_A", "P_M")


def set_proc(arm):
    if arm == "P_B":
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("highest")
    elif arm == "P_A":
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    elif arm == "P_M":
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("medium")
    elif arm == "P_OFF":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    else:
        raise ValueError(arm)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for seed in SEEDS:
        m, ins, fname = kb_draw.build(LEVEL, PID, seed, protocol="s110")
        anchor, selfcheck = kb_draw.fp64_anchor_ex(m, ins)
        sc = selfcheck.get("self_check") if isinstance(selfcheck, dict) else None
        cell = {"task": f"L{LEVEL}/{PID}", "task_file": fname, "seed": seed,
                "anchor_selfcheck_rel": (sc.get("rel") if isinstance(sc, dict) else None),
                "anchor_info": selfcheck, "arms": {}}
        for arm in ARMS:
            set_proc(arm)
            ref = m(*ins)
            torch.cuda.synchronize()
            out = {"rho": {}, "frac": {}, "maxabs": {}}
            maxabs = float((torch.as_tensor(ref).double() - anchor).abs().max())
            for atol, rtol in GATES:
                key = f"{atol:g}"
                r = kb_draw.frac_vs_anchor(ref, anchor, atol=atol, rtol=rtol)
                out["rho"][key] = float(r["rho_ew"])
                out["frac"][key] = float(r["frac"])
                out["maxabs"][key] = maxabs
            cell["arms"][arm] = out
            del ref
            torch.cuda.empty_cache()
        # K0 control on draw 0 only: cudnn flag inertness
        if seed == 0:
            set_proc("P_OFF")
            ref_off = m(*ins)
            set_proc("P_A")
            ref_a = m(*ins)
            cell["K0_cudnn_inert"] = {"bit_identical": bool(torch.equal(ref_off, ref_a)),
                                      "maxabs": float((ref_off - ref_a).abs().max())}
            del ref_off, ref_a
        rows.append(cell)
        del m, ins, anchor
        torch.cuda.empty_cache()
        print(f"seed {seed} done", flush=True)
    with open(os.path.join(OUT_DIR, "s133_procedure_decomp.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("wrote", len(rows), "draws")


if __name__ == "__main__":
    main()
