#!/usr/bin/env python3
"""s139 — conv-family flag-probe grid: does the nominal (cudnn tf32, matmul tf32, precision) space
collapse on conv tuples the way it collapsed on gemm (s137), or does conv's extent-keyed dispatch
(s117b) split it into more realizations?

PREREG (frozen before the first row is recorded; docstring is the prereg, commit precedes the run):

Question. s137 measured 12 nominal settings -> 6 effective read-back states -> 2 bit-identity clusters
on 3 gemm tasks, with an identical partition on all six task-draws, both booleans inert at every
precision, and the split following the precision setting. Its predeclared family test is this run:
s137's grid on a conv tuple where the cudnn flag is NOT inert. Frozen kill (from s137 and PLAN):
>=4 clusters on >=2 tasks => the collapse is gemm-specific and the certificate key must be
family-scoped.

Design. 3 conv tasks (L1/66 conv_standard_3D asymmetric, L1/62 conv_standard_2D square input
asymmetric kernel, L1/67 conv_standard_1D), 2 draws each under kb_draw protocol "s110", the same 12
nominal settings as s137: cudnn.allow_tf32 in {True,False} x cuda.matmul.allow_tf32 in {True,False} x
float32_matmul_precision in {"highest","high","medium"}. 72 cells. Per cell: read-back effective
state, sha256 digest of the raw fp32 bytes, rho/frac vs a chunked fp64 anchor at 1e-4 and 1e-2, and a
one-iteration profiler capture of the top-3 CUDA kernels by self time.

Bit identity is measured by digest equality on the full tensor (sha256 over the raw fp32 bytes), not
torch.equal on retained tensors; collision probability is negligible and this keeps peak memory at
one output tensor per cell instead of twelve. Declared as a substitution for s137's torch.equal.

Frozen predictions / branches (coded, printed):
  n_clusters <= 3 on every task-draw            => BRANCH_CONV_SPACE_COLLAPSED
  4 or 5 on any task-draw                       => BRANCH_CONV_SPACE_PARTIAL
  >= 6 clusters on >= 2 of the 3 tasks          => BRANCH_CONV_FLAGS_ARE_COORDINATE

Secondary predeclared tests (reported, no kill):
  (a) which declared label predicts the partition: the partition is tested against cudnn_tf32,
      matmul_tf32 and precision separately; LABEL_PREDICTS_PARTITION names the one that reproduces it
      exactly on every task-draw, else NO_SINGLE_LABEL_PREDICTS.
  (b) engine-class sufficiency: ENGINE_CLASS_SEPARATES iff no two cells in different clusters share
      the same top-1 class label on any task-draw; otherwise ENGINE_CLASS_NOT_SUFFICIENT (the
      practical question: can the certificate be keyed on a profiled engine class instead of a hash).

Kill clause: >=4 clusters on >=2 tasks means the collapse is gemm-specific and the certificate key
must be family-scoped (the PLAN's open question).

Declared limits (before the run): three tuples, one arch (GB10 sm_120), two draws; conv only;
digest-based identity; the top-1 profiler label is a dominance observation, not a dispatch record.

Emits results/s139_conv_grid.jsonl and results/s139_summary.json.
"""
import hashlib
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kb_draw

TASKS = [(1, 66), (1, 62), (1, 67)]
SEEDS = [0, 1]
GATES = [(1e-4, 1e-4), (1e-2, 1e-2)]
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SETTINGS = []
for ct in (True, False):
    for mt in (True, False):
        for prec in ("highest", "high", "medium"):
            SETTINGS.append(dict(cudnn_tf32=ct, matmul_tf32=mt, precision=prec))
assert len(SETTINGS) == 12, len(SETTINGS)

KERNEL_PATTERNS = [
    ("TF32_TENSOROP", r"(tensorop|1688|tf32|s1688)"),
    ("WINOGRAD", r"(winograd|_wgrad|winograd_nonfused)"),
    ("FP32_SIMT", r"(simt|sgemm|implicit_convolve_sgemm|magma|xmma_fprop_implicit_gemm)"),
    ("FP64", r"(dgemm|fp64|double)"),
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
    h = hashlib.sha256(a.tobytes()).hexdigest()
    del a
    return h


def classify(name):
    low = name.lower()
    for label, pat in KERNEL_PATTERNS:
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


def partition_of(labels, n):
    groups = []
    seen = set()
    for i in range(n):
        if i in seen:
            continue
        grp = [j for j in range(n) if labels[i] == labels[j]]
        seen.update(grp)
        groups.append(grp)
    return groups


def label_partition(key, n):
    vals = []
    for s in SETTINGS:
        vals.append(json.dumps(s[key]))
    return partition_of(vals, n)


def same_partition(a, b):
    sa = {frozenset(g) for g in a}
    sb = {frozenset(g) for g in b}
    return sa == sb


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
                cells.append(rec)
                del ref
                torch.cuda.empty_cache()
                print(f"{task} seed {seed} setting {si} {rec['profile']['top1_class']} "
                      f"rho1e4={rec['rho']['0.0001']:.4g}", flush=True)
            n = len(SETTINGS)
            groups = partition_of([c["digest"] for c in cells], n)
            clusters = []
            for grp in groups:
                clusters.append(dict(settings=grp,
                                     nominal=[SETTINGS[j] for j in grp],
                                     effective=[cells[j]["effective"] for j in grp],
                                     digest=cells[grp[0]]["digest"],
                                     rho_1e4=cells[grp[0]]["rho"]["0.0001"],
                                     frac_1e4=cells[grp[0]]["frac"]["0.0001"],
                                     top1_classes=sorted({cells[j]["profile"]["top1_class"] for j in grp})))
            # label-prediction tests
            pred = {}
            for key in ("cudnn_tf32", "matmul_tf32", "precision"):
                lp = label_partition(key, n)
                pred[key] = bool(same_partition(lp, groups))
            # engine-class sufficiency: cells in different clusters sharing a class
            cls = [c["profile"]["top1_class"] for c in cells]
            shared = []
            for i in range(n):
                for j in range(i + 1, n):
                    if cls[i] == cls[j] and cells[i]["digest"] != cells[j]["digest"]:
                        shared.append([i, j, cls[i]])
            row = dict(task=task, level=level, problem_id=pid, task_file=fname, seed=seed,
                       anchor_selfcheck_rel=(sc.get("rel") if isinstance(sc, dict) else None),
                       anchor_info=selfcheck, n_nominal=n, cells=cells, clusters=clusters,
                       n_clusters=len(clusters), label_prediction=pred,
                       engine_class_shared_across_clusters=shared,
                       engine_class_separates=(len(shared) == 0))
            rows.append(row)
            print(f"{task} seed {seed}: {len(clusters)} clusters pred={pred} sep={len(shared) == 0}", flush=True)
            del m, ins, anchor
            torch.cuda.empty_cache()

    with open(os.path.join(OUT_DIR, "s139_conv_grid.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    per = [dict(task=r["task"], seed=r["seed"], n_clusters=r["n_clusters"],
                cluster_sizes=[len(c["settings"]) for c in r["clusters"]],
                cluster_rho=[c["rho_1e4"] for c in r["clusters"]],
                cluster_frac=[c["frac_1e4"] for c in r["clusters"]],
                cluster_top1=[c["top1_classes"] for c in r["clusters"]],
                label_prediction=r["label_prediction"],
                engine_class_separates=r["engine_class_separates"]) for r in rows]
    max_clusters = max(p["n_clusters"] for p in per)
    n_ge6 = sum(1 for p in per if p["n_clusters"] >= 6)
    if n_ge6 >= 2:
        branch = "BRANCH_CONV_FLAGS_ARE_COORDINATE"
    elif max_clusters <= 3:
        branch = "BRANCH_CONV_SPACE_COLLAPSED"
    else:
        branch = "BRANCH_CONV_SPACE_PARTIAL"
    census = {}
    for r in rows:
        for c in r["cells"]:
            key = json.dumps(c["effective"], sort_keys=True)
            census[key] = census.get(key, 0) + 1
    labels = {}
    for k in ("cudnn_tf32", "matmul_tf32", "precision"):
        labels[k] = sum(1 for r in rows if r["label_prediction"][k])
    sep = sum(1 for r in rows if r["engine_class_separates"])
    summary = dict(branch=branch, per_task_draw=per, max_clusters=max_clusters, n_task_draws_ge6=n_ge6,
                   effective_state_census=census, n_cells=len(rows) * len(SETTINGS),
                   label_predicts_partition_task_draws=labels,
                   engine_class_separates_task_draws=sep, n_task_draws=len(rows),
                   declared=dict(tasks=[f"L{l}/{p}" for l, p in TASKS], seeds=SEEDS,
                                 n_nominal_settings=len(SETTINGS),
                                 gates=[f"{a:g}/{r:g}" for a, r in GATES]),
                   limits=["conv only", "one arch (GB10 sm_120)", "two draws",
                           "digest-based bit identity (not torch.equal)",
                           "top-1 profiler label is a dominance observation"])
    with open(os.path.join(OUT_DIR, "s139_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("BRANCH", branch, "max_clusters", max_clusters, "ge6", n_ge6)
    print("label_pred", json.dumps(labels), "engine_sep", sep, "/", len(rows))
    print("census", json.dumps(census))


if __name__ == "__main__":
    main()
