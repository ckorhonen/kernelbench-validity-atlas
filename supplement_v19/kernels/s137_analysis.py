#!/usr/bin/env python3
"""s137_analysis — CPU recomputation of the s137 flag-probe artifact (no thresholds invented here).

Prereg (frozen before run): recompute the cluster partition from the stored per-cell digests, independently of
s137's stored bit_identity matrix; report (a) cluster count per task-draw from digests, (b) whether the
partition is identical across draws and tasks, (c) whether each boolean is inert at every precision level,
(d) the rho/frac separation between clusters, (e) the nominal -> effective-state -> realization census, and
(f) the branch recomputed from the frozen clause. Any disagreement with s137_summary.json is reported, not repaired.

Emits results/s137_analysis.json.
"""
import gzip
import json
import os

def _kb_open(path):
    for cand in (path, path + ".gz"):
        if os.path.exists(cand):
            return gzip.open(cand, "rt") if cand.endswith(".gz") else open(cand)
    raise FileNotFoundError(path)


_R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
if not os.path.isdir(_R):
    _R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
OUT_DIR = _R


def load(name):
    with open(os.path.join(OUT_DIR, name)) as f:
        return json.load(f)


def main():
    rows = [json.loads(l) for l in _kb_open(os.path.join(OUT_DIR, "s137_flag_probe.jsonl"))]
    res = dict(n_rows=len(rows), n_cells=sum(r["n_nominal"] for r in rows), tasks=[], checks={})
    per_task = {}
    for r in rows:
        groups = {}
        for c in r["cells"]:
            groups.setdefault(c["digest"], []).append(c["setting"])
        sig = frozenset(frozenset(v) for v in groups.values())
        per_task.setdefault(r["task"], []).append(dict(seed=r["seed"], n_clusters_digest=len(groups),
                                                       sizes=sorted(len(v) for v in groups.values()),
                                                       signature=sig))
        # boolean inertness at fixed precision: digests identical across the 4 boolean combos
        by_prec = {}
        for c in r["cells"]:
            by_prec.setdefault(c["nominal"]["precision"], {}).setdefault(
                (c["nominal"]["cudnn_tf32"], c["nominal"]["matmul_tf32"]), set()).add(c["digest"])
        inert = {}
        for prec, d in by_prec.items():
            digests = set().union(*d.values())
            inert[prec] = dict(n_distinct_digests=len(digests), n_boolean_combos=len(d),
                               booleans_inert=(len(digests) == 1))
        rho = {}
        for g in groups.values():
            cell = next(c for c in r["cells"] if c["setting"] == g[0])
            rho[tuple(sorted(g))] = dict(rho_1e4=cell["rho"]["0.0001"], frac_1e4=cell["frac"]["0.0001"],
                                         top1=cell["profile"]["top1_class"],
                                         top1_name=(cell["profile"]["top"][0]["name"] if cell["profile"]["top"] else None))
        res["tasks"].append(dict(task=r["task"], seed=r["seed"], n_clusters_digest=len(groups),
                                 sizes=sorted(len(v) for v in groups.values()),
                                 clusters=[dict(settings=sorted(k), **v) for k, v in rho.items()],
                                 boolean_inertness=inert))
    # cross-draw / cross-task stability of the partition
    sigs = {t: {s["signature"] for s in v} for t, v in per_task.items()}
    all_sigs = set().union(*sigs.values())
    res["checks"]["partition_stable_across_draws"] = all(len(v) == 1 for v in sigs.values())
    res["checks"]["partition_stable_across_tasks"] = (len(all_sigs) == 1)
    res["checks"]["booleans_inert_everywhere"] = all(
        all(v["booleans_inert"] for v in t["boolean_inertness"].values()) for t in res["tasks"])
    res["checks"]["max_clusters"] = max(t["n_clusters_digest"] for t in res["tasks"])
    res["checks"]["min_clusters"] = min(t["n_clusters_digest"] for t in res["tasks"])
    # separation between the two clusters, per task-draw
    sep = []
    for t in res["tasks"]:
        cl = sorted(t["clusters"], key=lambda c: c["rho_1e4"])
        if len(cl) == 2:
            sep.append(dict(task=t["task"], seed=t["seed"], rho_lo=cl[0]["rho_1e4"], rho_hi=cl[1]["rho_1e4"],
                            ratio=cl[1]["rho_1e4"] / cl[0]["rho_1e4"],
                            top1_lo=cl[0]["top1"], top1_hi=cl[1]["top1"],
                            top1_name_lo=cl[0]["top1_name"], top1_name_hi=cl[1]["top1_name"]))
    res["separation"] = sep
    # nominal -> effective -> realization census
    eff = {}
    for r in rows:
        for c in r["cells"]:
            eff.setdefault(json.dumps(c["effective"], sort_keys=True), set()).add(c["digest"])
    res["census"] = dict(n_nominal_settings=rows[0]["n_nominal"],
                         n_effective_readback_states=len(eff),
                         n_realizations_per_task_draw=res["checks"]["max_clusters"],
                         n_distinct_outputs=len(set().union(*eff.values())),
                         states={k: len(v) for k, v in eff.items()})
    summary = load("s137_summary.json")
    max_c = res["checks"]["max_clusters"]
    n_ge6 = sum(1 for t in res["tasks"] if t["n_clusters_digest"] >= 6)
    branch = ("BRANCH_FLAGS_ARE_COORDINATE" if n_ge6 >= 2 else
              "BRANCH_FLAG_SPACE_COLLAPSED" if max_c <= 3 else "BRANCH_FLAG_SPACE_PARTIAL")
    res["branch_recomputed"] = branch
    res["branch_matches_summary"] = (branch == summary.get("branch"))
    res["summary_n_cells"] = summary.get("n_cells")
    res["summary_max_clusters"] = summary.get("max_clusters")
    with open(os.path.join(OUT_DIR, "s137_analysis.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: res[k] for k in ("n_rows", "n_cells", "checks", "branch_recomputed",
                                          "branch_matches_summary", "census")}, indent=1))
    print("separation", json.dumps(sep, indent=1)[:1200])


if __name__ == "__main__":
    main()
