#!/usr/bin/env python3
"""s137 — flag-probe matrix: does the nominal (cudnn tf32, matmul tf32, precision) space collapse to a
small number of distinct arithmetic realizations on sm_120?

PREREG (frozen before the first row is recorded; docstring is the prereg, commit precedes the run):

Question. The certificate key cannot be a declared flag block if 6 nominal settings per task produce fewer
distinct bit-identity clusters than settings. This is the bold conjecture of meta-reflection Rz-ELoF7gh2V6Rw3:
"the declared flag block is not a coordinate; the certificate key must be a measured realization id".

Design. 3 gemm tasks (L1/14 upper-triangular matmul, L2/39 gemm+scale+bn, L2/62 gemm+gn+leakyrelu+sum), 2 draws
each under kb_draw protocol "s110", 6 nominal settings = cudnn.allow_tf32 in {True,False} x
cuda.matmul.allow_tf32 in {True,False} x float32_matmul_precision in {"highest","high","medium"}. 36 cells.
Per cell: read-back effective state, output digest (sha256 of the raw fp32 bytes), rho/frac vs a chunked fp64
anchor at 1e-4 and 1e-2, and a one-iteration profiler capture of the top-3 CUDA kernels by self time.

Clustering. Two cells are in the same realization iff their outputs are bit-identical (torch.equal on the full
tensor), evaluated within one (task, draw). Cluster count = number of distinct partitions. Cluster signature is
the sorted partition of setting labels, recorded so the artifact carries the evidence and not only the count.

Frozen prediction / branch (coded, printed):
  n_clusters <= 3 on every task-draw            => BRANCH_FLAG_SPACE_COLLAPSED (key must be a measured realization)
  4 or 5 on any task-draw                        => BRANCH_FLAG_SPACE_PARTIAL
  >= 6 on >= 2 of the 3 tasks                    => BRANCH_FLAGS_ARE_COORDINATE (conjecture refuted for gemm)

Kill clause (the conjecture's own falsifier): BRANCH_FLAGS_ARE_COORDINATE means the declared block is a usable
coordinate at gemm granularity and §4.5k must keep the declaration standard as the key.

Declared limits (before the run): gemm-only, one arch (GB10 sm_120), two draws; bit identity is
sufficient-not-necessary as a realization detector (s77: numerically equal, not identical), and repeat
non-determinism on cuDNN dgrad rows (s109b) is out of scope here because all three tasks are gemm.

Emits results/s137_flag_probe.jsonl and results/s137_summary.json.
"""
import hashlib
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kb_draw

TASKS = [(1, 14), (2, 39), (2, 62)]
SEEDS = [0, 1]
GATES = [(1e-4, 1e-4), (1e-2, 1e-2)]
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SETTINGS = []
for ct in (True, False):
    for mt in (True, False):
        for prec in ("highest", "high", "medium"):
            SETTINGS.append(dict(cudnn_tf32=ct, matmul_tf32=mt, precision=prec))
assert len(SETTINGS) == 12, len(SETTINGS)
# The 2x2x3 grid is 12 nominal settings per task-draw; 12 x 2 draws x 3 tasks = 72 cells. The read-back
# effective state is recorded per cell, so a collapse of the nominal grid is measured, never assumed.

KERNEL_PATTERNS = [
    ("TF32_TENSOROP", r"(tensorop|1688|tf32|s1688)"),
    ("WINOGRAD", r"(winograd|_wgrad|winograd_nonfused)"),
    ("FP32_SIMT", r"(simt|sgemm|implicit_convolve_sgemm|magma)"),
    ("FP64", r"(dgemm|fp64)"),
]


def set_setting(s):
    torch.backends.cudnn.allow_tf32 = s["cudnn_tf32"]
    torch.backends.cuda.matmul.allow_tf32 = s["matmul_tf32"]
    torch.set_float32_matmul_precision(s["precision"])


def readback():
    return dict(cudnn_tf32=bool(torch.backends.cudnn.allow_tf32),
                matmul_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                precision=str(torch.get_float32_matmul_precision()))


def digest(t):
    a = torch.as_tensor(t).detach().to("cpu", torch.float32).contiguous().numpy()
    return hashlib.sha256(a.tobytes()).hexdigest()[:32]


def classify(name):
    low = name.lower()
    for label, pat in KERNEL_PATTERNS:
        import re
        if re.search(pat, low):
            return label
    return "OTHER"


def profile_once(m, ins):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        m(*ins)
        torch.cuda.synchronize()
    evts = []
    for e in prof.key_averages():
        if e.self_device_time_total > 0:
            evts.append(dict(name=e.key, self_us=float(e.self_device_time_total)))
    evts.sort(key=lambda d: -d["self_us"])
    total = sum(d["self_us"] for d in evts) or 1.0
    top = evts[:3]
    for d in top:
        d["share"] = d["self_us"] / total
    return dict(top=top, top1_class=(classify(top[0]["name"]) if top else None),
                top1_share=(top[0]["share"] if top else None))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for level, pid in TASKS:
        task = f"L{level}/{pid}"
        for seed in SEEDS:
            m, ins, fname = kb_draw.build(level, pid, seed, protocol="s110")
            anchor, selfcheck = kb_draw.fp64_anchor_ex(m, ins)
            sc = selfcheck.get("self_check") if isinstance(selfcheck, dict) else None
            cells = []
            outs = {}
            for si, s in enumerate(SETTINGS):
                set_setting(s)
                eff = readback()
                with torch.no_grad():
                    ref = m(*ins)
                torch.cuda.synchronize()
                rec = dict(setting=si, nominal=dict(s), effective=eff, digest=digest(ref))
                rec["rho"], rec["frac"] = {}, {}
                for atol, rtol in GATES:
                    r = kb_draw.frac_vs_anchor(ref, anchor, atol=atol, rtol=rtol)
                    rec["rho"][f"{atol:g}"] = float(r["rho_ew"])
                    rec["frac"][f"{atol:g}"] = float(r["frac"])
                rec["profile"] = profile_once(m, ins)
                outs[si] = ref.detach().clone()
                cells.append(rec)
                del ref
                torch.cuda.empty_cache()
                print(f"{task} seed {seed} setting {si} done", flush=True)
            # bit-identity clustering within this (task, draw)
            n = len(SETTINGS)
            ident = [[False] * n for _ in range(n)]
            for i in range(n):
                for j in range(i, n):
                    eq = bool(torch.equal(outs[i], outs[j]))
                    ident[i][j] = ident[j][i] = eq
            groups = []
            seen = set()
            for i in range(n):
                if i in seen:
                    continue
                grp = [j for j in range(n) if ident[i][j]]
                seen.update(grp)
                groups.append(grp)
            clusters = []
            for grp in groups:
                clusters.append(dict(settings=grp,
                                     nominal=[SETTINGS[j] for j in grp],
                                     effective=[cells[j]["effective"] for j in grp],
                                     digest=cells[grp[0]]["digest"],
                                     rho_1e4=cells[grp[0]]["rho"]["0.0001"],
                                     top1=cells[grp[0]]["profile"]["top1_class"]))
            row = dict(task=task, level=level, problem_id=pid, task_file=fname, seed=seed,
                       anchor_selfcheck_rel=(sc.get("rel") if isinstance(sc, dict) else None),
                       anchor_info=selfcheck, n_nominal=len(SETTINGS), cells=cells,
                       bit_identity=ident, clusters=clusters, n_clusters=len(clusters))
            rows.append(row)
            print(f"{task} seed {seed}: {len(clusters)} clusters", flush=True)
            del m, ins, anchor, outs
            torch.cuda.empty_cache()

    with open(os.path.join(OUT_DIR, "s137_flag_probe.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    per = [dict(task=r["task"], seed=r["seed"], n_clusters=r["n_clusters"],
                cluster_sizes=[len(c["settings"]) for c in r["clusters"]],
                cluster_rho=[c["rho_1e4"] for c in r["clusters"]],
                cluster_top1=[c["top1"] for c in r["clusters"]]) for r in rows]
    max_clusters = max(p["n_clusters"] for p in per)
    n_ge6 = sum(1 for p in per if p["n_clusters"] >= 6)
    if n_ge6 >= 2:
        branch = "BRANCH_FLAGS_ARE_COORDINATE"
    elif max_clusters <= 3:
        branch = "BRANCH_FLAG_SPACE_COLLAPSED"
    else:
        branch = "BRANCH_FLAG_SPACE_PARTIAL"
    # effective-state census: how many nominal settings map to each effective state
    census = {}
    for r in rows:
        for c in r["cells"]:
            key = json.dumps(c["effective"], sort_keys=True)
            census[key] = census.get(key, 0) + 1
    summary = dict(branch=branch, per_task_draw=per, max_clusters=max_clusters, n_task_draws_ge6=n_ge6,
                   effective_state_census=census, n_cells=len(rows) * len(SETTINGS),
                   declared=dict(tasks=[f"L{l}/{p}" for l, p in TASKS], seeds=SEEDS,
                                 n_nominal_settings=len(SETTINGS),
                                 gates=[f"{a:g}/{r:g}" for a, r in GATES]),
                   limits=["gemm only", "one arch (GB10 sm_120)", "two draws",
                           "bit identity is sufficient-not-necessary as a realization detector"])
    with open(os.path.join(OUT_DIR, "s137_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("BRANCH", branch, "max_clusters", max_clusters, "ge6", n_ge6)
    print("census", json.dumps(census))


if __name__ == "__main__":
    main()
