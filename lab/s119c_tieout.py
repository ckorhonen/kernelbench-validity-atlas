#!/usr/bin/env python3
"""s119c — close the s119 tie-out clause. s119 could not tie out (4,4,32,32) because that tuple is
absent from the 56 s115 rows, and the s117b/s119 disagreement at (4,4,256,256) was resolved by the
declared pipeline relabel (both transforms present => winograd pipeline). This leg profiles the two
missing tie-out cells under identical flags and reports the tie-out under BOTH the dominance rule
(s119) and the relabel rule (s119b). GPU, profiler only. Writes lab/results/s119c_tieout.json."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")
import torch, torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity

torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = False
assert torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
ENG = ("implicit_gemm", "implicit_convolve", "winograd", "sgemm", "cutlass", "xmma")


def cell(H, W, C, CO):
    torch.manual_seed(0)
    x = torch.randn(1, C, H, W, device="cuda"); w = torch.randn(CO, C, 3, 3, device="cuda")
    fn = lambda: F.conv2d(x, w, padding=1)
    fn()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
    ev = [(e.key, float(e.self_device_time_total)) for e in prof.key_averages() if e.self_device_time_total > 0]
    tot = sum(t for _, t in ev) or 1.0
    eng = sorted([(n, t) for n, t in ev if any(k in n for k in ENG)], key=lambda z: -z[1])
    top = eng[0][0] if eng else None
    tl = (top or "").lower()
    dom = ("WINOGRAD" if "winograd" in tl else "TF32_TENSOROP" if ("tf32" in tl or "tensorop" in tl or "1688" in tl)
           else "FP32_SIMT" if ("sgemm" in tl or "simt" in tl) else ("DIRECT_CUDNN" if top and "direct" in tl else "NO_ENGINE"))
    names = [n for n, _ in ev]
    rel = ("WINOGRAD_PIPELINE" if any("winogradForwardData4x4" in n for n in names)
           and any("winogradForwardOutput4x4" in n for n in names) else dom)
    del x, w; torch.cuda.empty_cache()
    return {"tuple": [H, W, C, CO], "dominance": dom, "relabelled": rel,
            "top1": top, "top1_share": round((eng[0][1] / tot) if eng else 0, 3),
            "events": [{"name": n, "share": round(t / tot, 4)} for n, t in eng[:5]]}


cells = [cell(4, 4, 32, 32), cell(4, 4, 256, 256)]
probe = json.load(open(os.path.join(RES, "s117b_engine_probe.json")))
tie = []
# s117b used a coarse vocabulary; WINOGRAD_PIPELINE is a strict refinement of WINOGRAD, so the
# tie-out criterion is set-compatibility under refinement, not string equality.
REFINE = {"WINOGRAD": {"WINOGRAD", "WINOGRAD_PIPELINE"}, "TF32_TENSOROP": {"TF32_TENSOROP"},
          "FP32_SIMT": {"FP32_SIMT"}, "NO_ENGINE": {"NO_ENGINE", "DIRECT_CUDNN"}}
for c in cells:
    H, W, C, CO = c["tuple"]
    ref = next((p["class"] for p in probe.get("rows", []) if list(p["shape"])[1:] == [H, W, C, CO]), None)
    allow = REFINE.get(ref, {ref})
    tie.append({"tuple": c["tuple"], "s117b": ref, "s119c_dominance": c["dominance"],
                "s119c_relabelled": c["relabelled"],
                "match_dominance": ref == c["dominance"], "match_relabelled": ref == c["relabelled"],
                "compatible_dominance": c["dominance"] in allow,
                "compatible_relabelled": c["relabelled"] in allow})
res = {"date": "2026-11-17", "leg": "s119c", "purpose": "close s119 tie-out clause",
       "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
       "flags": {"cudnn_tf32": True, "matmul_tf32": False}, "cells": cells, "tieout": tie,
       "tieout_criterion": "set-compatibility under refinement (WINOGRAD -> {WINOGRAD, WINOGRAD_PIPELINE})",
       "tieout_ok_dominance": all(t["match_dominance"] for t in tie),
       "tieout_ok_relabelled": all(t["match_relabelled"] for t in tie),
       "tieout_compatible_dominance": all(t["compatible_dominance"] for t in tie),
       "tieout_compatible_relabelled": all(t["compatible_relabelled"] for t in tie),
       "non_claims": ["one draw per cell", "reference path only", "no timing claimed"]}
json.dump(res, open(os.path.join(RES, "s119c_tieout.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
