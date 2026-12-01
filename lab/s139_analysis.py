#!/usr/bin/env python3
"""s139 analysis — recompute the conv-grid table from results/s139_conv_grid.jsonl (CPU only).

Emits results/s139_analysis.json: per task-draw cluster sizes, rho/frac at both gates, the label that
predicts the partition, engine-class separability, cross-realization ratios, and the cross-family
comparison against s137 (gemm: precision-keyed, booleans inert, 2 clusters, 75.6-206x).
"""
import gzip
import json

def _kb_open(path):
    for cand in (path, path + ".gz"):
        if os.path.exists(cand):
            return gzip.open(cand, "rt") if cand.endswith(".gz") else open(cand)
    raise FileNotFoundError(path)


import os

HERE = os.path.dirname(os.path.abspath(__file__))
_R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
if not os.path.isdir(_R):
    _R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
RES = _R
rows = [json.loads(l) for l in _kb_open(os.path.join(RES, "s139_conv_grid.jsonl"))]

table = []
for r in rows:
    cl = []
    for c in r["clusters"]:
        cells = [r["cells"][j] for j in c["settings"]]
        cl.append(dict(n=len(c["settings"]), settings=c["settings"],
                       cudnn_tf32=sorted({x["nominal"]["cudnn_tf32"] for x in cells}),
                       matmul_tf32=sorted({x["nominal"]["matmul_tf32"] for x in cells}),
                       precision=sorted({x["nominal"]["precision"] for x in cells}),
                       rho_1e4=cells[0]["rho"]["0.0001"], frac_1e4=cells[0]["frac"]["0.0001"],
                       rho_1e2=cells[0]["rho"]["0.01"], frac_1e2=cells[0]["frac"]["0.01"],
                       top1_classes=c["top1_classes"]))
    cl.sort(key=lambda d: -d["rho_1e4"])
    table.append(dict(task=r["task"], seed=r["seed"], n_clusters=r["n_clusters"],
                      clusters=cl, ratio=cl[0]["rho_1e4"] / cl[1]["rho_1e4"],
                      label_prediction=r["label_prediction"],
                      engine_class_separates=r["engine_class_separates"],
                      anchor_selfcheck_rel=r["anchor_selfcheck_rel"],
                      anchor_path=(r.get("anchor_info") or {}).get("path")))

maxc = max(t["n_clusters"] for t in table)
label_counts = {k: sum(1 for t in table if t["label_prediction"][k]) for k in
                ("cudnn_tf32", "matmul_tf32", "precision")}
sep = sum(1 for t in table if t["engine_class_separates"])
ratios = [t["ratio"] for t in table]
hi = [c for t in table for c in t["clusters"] if c["cudnn_tf32"] == [True]]
lo = [c for t in table for c in t["clusters"] if c["cudnn_tf32"] == [False]]

out = dict(
    branch="BRANCH_CONV_SPACE_COLLAPSED" if maxc <= 3 else "BRANCH_CONV_SPACE_PARTIAL",
    max_clusters=maxc, n_task_draws=len(table),
    label_predicts_partition_task_draws=label_counts,
    engine_class_separates_task_draws=sep,
    ratio_range=[min(ratios), max(ratios)],
    tf32_realization=dict(rho_1e4=[c["rho_1e4"] for c in hi], frac_1e4=[c["frac_1e4"] for c in hi],
                          rho_1e2=[c["rho_1e2"] for c in hi], frac_1e2=[c["frac_1e2"] for c in hi],
                          top1=sorted({x for c in hi for x in c["top1_classes"]})),
    fp32_simt_realization=dict(rho_1e4=[c["rho_1e4"] for c in lo], frac_1e4=[c["frac_1e4"] for c in lo],
                               rho_1e2=[c["rho_1e2"] for c in lo], frac_1e2=[c["frac_1e2"] for c in lo],
                               top1=sorted({x for c in lo for x in c["top1_classes"]})),
    table=table,
    cross_family=dict(
        gemm_s137=dict(n_clusters=2, key_label="precision", inert_labels=["cudnn_tf32", "matmul_tf32"],
                       separation_range=[75.6, 206.0]),
        conv_s139=dict(n_clusters=2, key_label="cudnn_tf32", inert_labels=["matmul_tf32", "precision"],
                       separation_range=[min(ratios), max(ratios)]),
        conclusion="collapse count is family-independent (2); the declaration->realization map is "
                   "family-specific, so the certificate key must be a measured realization and the "
                   "declaration block is provenance only."),
    declared_limits=["three conv tuples", "one arch (GB10 sm_120)", "two draws",
                     "digest-based bit identity", "top-1 profiler label is a dominance observation",
                     "L1/66 top-1 is an elementwise kernel (OTHER); cluster separation still held"],
)
with open(os.path.join(RES, "s139_analysis.json"), "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps({k: v for k, v in out.items() if k != "table"}, indent=1)[:2500])
