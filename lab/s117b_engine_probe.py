#!/usr/bin/env python3
"""s117b — measured engine class on the s115 shapes themselves (H=W=4), default flags.
Declared post-hoc extension of s117: s117's join borrowed dispatch cells from a 211x211 probe.
No timing claimed. Writes lab/results/s117b_engine_probe.json"""
import json, os, sys, torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "s117b_engine_probe.json")

def classify(names):
    ev = [n for n, _ in names]
    eng = [n for n in ev if ("implicit_gemm" in n or "implicit_convolve" in n or "winograd" in n
                             or "sgemm" in n or "cutlass" in n or "xmma" in n)]
    if not eng:
        return "NO_ENGINE", None, ev[:3]
    top = eng[0]
    tl = top.lower()
    if "winograd" in tl:
        return "WINOGRAD", top, ev[:3]
    if "tf32" in tl or "tensorop" in tl or "1688" in tl:
        return "TF32_TENSOROP", top, ev[:3]
    if "sgemm" in tl or "simt" in tl:
        return "FP32_SIMT", top, ev[:3]
    return "OTHER_ENGINE", top, ev[:3]

def profile(fn):
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
    return [(e.key, e.self_device_time_total) for e in prof.key_averages()]

torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)
rows = []
SHAPES = [(1, 4, 4, 16, 16), (1, 4, 4, 32, 32), (1, 4, 4, 64, 64), (1, 4, 4, 256, 256)]
for (N, H, W, C, CO) in SHAPES:
    x = torch.randn(N, C, H, W, device="cuda")
    w = torch.randn(CO, C, 3, 3, device="cuda")
    fn = lambda: F.conv2d(x, w, padding=1)
    fn()  # warm
    ev = profile(fn)
    cls, top, head = classify(ev)
    rows.append({"shape": [N, H, W, C, CO], "class": cls, "top1": top,
                 "n_events": len(ev), "events_head": head})
    print(json.dumps(rows[-1])[:400], flush=True)
    del x, w
    torch.cuda.empty_cache()

json.dump({"date": "2026-11-16", "extension_of": "s117", "post_hoc": True,
           "flags": {"cudnn_tf32": True, "matmul_tf32": False},
           "device": torch.cuda.get_device_name(0), "rows": rows}, open(OUT, "w"), indent=1)
print("WROTE", OUT)
