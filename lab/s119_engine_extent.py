#!/usr/bin/env python3
"""s119 — engine class on every distinct (H,W,C,CO) tuple of the 56 s115 conv rows.
Removes the s117c borrow (one extent per C_in). Prereg: lab/s119_prereg.md, frozen pre-run.
Profiler only, no timing claimed. Writes lab/results/s119_engine_extent.json"""
import json, os, sys, collections, hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "s119_engine_extent.json")
SRC = os.path.join(RES, "r1_conv_gated.jsonl")

import torch, torch.nn.functional as F

ENG_TOK = ("implicit_gemm", "implicit_convolve", "winograd", "sgemm", "cutlass", "xmma")

def classify(events):
    """events: list of (name, self_dev_time). Engine-restricted, no bare 'cudnn'."""
    eng = [(n, t) for n, t in events if any(tok in n for tok in ENG_TOK)]
    total = sum(t for _, t in events) or 1.0
    if not eng:
        return "NO_ENGINE", None, 0.0
    eng.sort(key=lambda x: -x[1])
    top, tt = eng[0]
    tl = top.lower()
    if "winograd" in tl:
        cls = "WINOGRAD"
    elif "tf32" in tl or "tensorop" in tl or "1688" in tl:
        cls = "TF32_TENSOROP"
    elif "sgemm" in tl or "simt" in tl:
        cls = "FP32_SIMT"
    else:
        cls = "OTHER_ENGINE"
    return cls, top, tt / total

def profile(fn):
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
    ev = []
    for e in prof.key_averages():
        if e.self_device_time_total and e.self_device_time_total > 0:
            ev.append((e.key, float(e.self_device_time_total)))
    return ev

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = False
assert torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32

rows = [json.loads(l) for l in open(SRC)]
tuples = sorted({(r["H"], r["W"], r["C"], r["CO"]) for r in rows})
print("source rows", len(rows), "distinct tuples", len(tuples), flush=True)

def run_tuple(H, W, C, CO, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(1, C, H, W, device="cuda")
    w = torch.randn(CO, C, 3, 3, device="cuda")
    fn = lambda: F.conv2d(x, w, padding=1)
    fn()
    ev = profile(fn)
    cls, top, share = classify(ev)
    ev_sorted = sorted(ev, key=lambda x: -x[1])
    total = sum(t for _, t in ev_sorted) or 1.0
    rec = {"tuple": [H, W, C, CO], "class": cls, "engine_top": top, "engine_share": share,
           "n_events": len(ev_sorted),
           "top1": ev_sorted[0][0] if ev_sorted else None,
           "top1_share": (ev_sorted[0][1] / total) if ev_sorted else 0.0,
           "events": [{"name": n, "ms_total": t, "share": t / total} for n, t in ev_sorted[:12]]}
    del x, w
    torch.cuda.empty_cache()
    return rec

out = []
for (H, W, C, CO) in tuples:
    try:
        rec = run_tuple(H, W, C, CO)
    except Exception as e:
        rec = {"tuple": [H, W, C, CO], "class": "ERROR", "engine_top": None,
               "engine_share": 0.0, "n_events": 0, "error": repr(e)[:300], "events": []}
    out.append(rec)
    print(json.dumps(rec)[:260], flush=True)

# K1 repeat on three tuples
REP = [(4, 4, 16, 16), (10, 10, 64, 64), (28, 28, 256, 256)]
k1 = []
for (H, W, C, CO) in REP:
    try:
        rec = run_tuple(H, W, C, CO)
        base = next((r for r in out if tuple(r["tuple"]) == (H, W, C, CO)), None)
        k1.append({"tuple": [H, W, C, CO], "class_repeat": rec["class"],
                   "class_first": base["class"] if base else None,
                   "match": bool(base and rec["class"] == base["class"])})
    except Exception as e:
        k1.append({"tuple": [H, W, C, CO], "class_repeat": "ERROR", "match": False})
    print("K1", json.dumps(k1[-1]), flush=True)

# Q1 coded rule: per C_in with >=3 extents, count distinct classes
groups = collections.defaultdict(list)
for r in out:
    groups[r["tuple"][2]].append((r["tuple"][0], r["class"]))
q1 = {}
for C, lst in sorted(groups.items()):
    if len(lst) >= 3:
        q1[str(C)] = {"extents": sorted(h for h, _ in lst), "classes": sorted({c for _, c in lst}),
                      "n_distinct": len({c for _, c in lst})}
keyed = any(v["n_distinct"] >= 2 for v in q1.values())
branch_q1 = "BRANCH_CLASS_EXTENT_KEYED" if keyed else "BRANCH_CLASS_EXTENT_STABLE"

tieout = []
probe_path = os.path.join(RES, "s117b_engine_probe.json")
if os.path.exists(probe_path):
    probe = json.load(open(probe_path))
    for pr in probe.get("rows", []):
        N, H, W, C, CO = pr["shape"]
        mine = next((r for r in out if tuple(r["tuple"]) == (H, W, C, CO)), None)
        tieout.append({"tuple": [H, W, C, CO], "s117b": pr["class"],
                       "s119": mine["class"] if mine else None,
                       "match": bool(mine and mine["class"] == pr["class"])})
tie_ok = bool(tieout) and all(t["match"] for t in tieout)

noeng = sum(1 for r in out if r["class"] == "NO_ENGINE")
res = {"date": "2026-11-17", "prereg": "lab/s119_prereg.md", "leg": "s119",
       "source": "results/r1_conv_gated.jsonl", "source_sha256": sha256(SRC),
       "n_source_rows": len(rows), "n_tuples": len(tuples),
       "flags": {"cudnn_tf32": True, "matmul_tf32": False},
       "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
       "rows": out, "K1": k1, "K1_ok": all(x.get("match") for x in k1),
       "tieout_s117b": tieout, "tieout_ok": tie_ok,
       "q1_groups": q1, "branch_q1": branch_q1,
       "n_no_engine": noeng,
       "coverage": "PARTIAL" if noeng >= 3 else "FULL",
       "invalid": (not tie_ok) or noeng >= 3,
       "non_claims": ["one draw per tuple", "reference path only", "no timing claimed",
                      "conv 3x3 s1 p1 fp32 only", "covers the 56 s115 rows, not the benchmark"]}
json.dump(res, open(OUT, "w"), indent=1)
print("WROTE", OUT)
print("Q1", branch_q1, "tieout_ok", tie_ok, "no_engine", noeng)
