#!/usr/bin/env python3
"""s134 analysis — procedure-keyed variance decomposition on L2/39 and L2/62 (CPU, committed rows)."""
import gzip
import json

def _kb_open(path):
    for cand in (path, path + ".gz"):
        if os.path.exists(cand):
            return gzip.open(cand, "rt") if cand.endswith(".gz") else open(cand)
    raise FileNotFoundError(path)


import math
import os
import random

BASE = os.path.dirname(os.path.abspath(__file__))
_R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
if not os.path.isdir(_R):
    _R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
SRC = os.path.join(_R, "s134_procedure_decomp.jsonl")


def eta2(cells, seeds, arms):
    grand = sum(cells.values()) / len(cells)
    ss_tot = sum((v - grand) ** 2 for v in cells.values())
    ss_bet = sum(len(seeds) * (sum(cells[(s, a)] for s in seeds) / len(seeds) - grand) ** 2 for a in arms)
    return ss_bet / ss_tot if ss_tot > 0 else float("nan")


rows = [json.loads(l) for l in _kb_open(SRC)]
by_task = {}
for r in rows:
    by_task.setdefault(r["task"], []).append(r)

out = {"source": "results/s134_procedure_decomp.jsonl", "prereg": "lab/s134_prereg.md",
       "tasks": {}, "declared": []}
all_cells = {}
for task, rs in sorted(by_task.items()):
    seeds = [r["seed"] for r in rs]
    arms = sorted(rs[0]["arms"].keys())
    cells = {}
    per_arm = {a: {"rho": [], "frac4": [], "frac2": []} for a in arms}
    for r in rs:
        for a in arms:
            v = r["arms"][a]
            cells[(r["seed"], a)] = math.log(max(v["rho"]["0.0001"], 1e-30))
            per_arm[a]["rho"].append(v["rho"]["0.0001"])
            per_arm[a]["frac4"].append(v["frac"]["0.0001"])
            per_arm[a]["frac2"].append(v["frac"]["0.01"])
            all_cells[(task, r["seed"], a)] = cells[(r["seed"], a)]
    e = eta2(cells, seeds, arms)
    random.seed(0)
    boot = []
    for _ in range(2000):
        bs = [random.choice(seeds) for _ in seeds]
        c = {(i, a): cells[(s, a)] for i, s in enumerate(bs) for a in arms}
        g = sum(c.values()) / len(c)
        tot = sum((v - g) ** 2 for v in c.values())
        bet = sum(len(bs) * (sum(c[(i, a)] for i in range(len(bs))) / len(bs) - g) ** 2 for a in arms)
        boot.append(bet / tot if tot > 0 else float("nan"))
    boot.sort()
    arm_stats = {}
    for a in arms:
        rr = sorted(per_arm[a]["rho"])
        arm_stats[a] = {
            "rho_med": rr[len(rr) // 2], "rho_min": rr[0], "rho_max": rr[-1],
            "frac4_mean": sum(per_arm[a]["frac4"]) / len(per_arm[a]["frac4"]),
            "frac2_mean": sum(per_arm[a]["frac2"]) / len(per_arm[a]["frac2"]),
            "exceed4_draws": sum(1 for f in per_arm[a]["frac4"] if f > 0),
            "exceed2_draws": sum(1 for f in per_arm[a]["frac2"] if f > 0),
        }
    out["tasks"][task] = {
        "task_file": rs[0]["task_file"], "n_draws": len(seeds), "arms": arms,
        "eta2_procedure": e, "eta2_ci95": [boot[int(0.025 * len(boot))], boot[int(0.975 * len(boot))]],
        "per_arm": arm_stats,
        "K0_cudnn_inert": rs[0].get("K0_cudnn_inert"),
        "K1_repeat": rs[0].get("K1_repeat"),
        "anchor_selfcheck_rels": [r.get("anchor_selfcheck_rel") for r in rs],
        "anchor_paths": [ (r.get("anchor_info") or {}).get("path") for r in rs ],
    }

# combined decomposition across tasks (task treated as a block)
seeds_all = sorted({s for (_, s, _) in all_cells})
arms_all = sorted({a for (_, _, a) in all_cells})
grand = sum(all_cells.values()) / len(all_cells)
ss_tot = sum((v - grand) ** 2 for v in all_cells.values())
# procedure share within task (removes task mean)
ss_bet_proc = 0.0
ss_bet_task = 0.0
for task in by_task:
    vals = [v for (t, s, a), v in all_cells.items() if t == task]
    mt = sum(vals) / len(vals)
    ss_bet_task += len(vals) * (mt - grand) ** 2
    for a in arms_all:
        va = [v for (t, s, aa), v in all_cells.items() if t == task and aa == a]
        ss_bet_proc += len(va) * (sum(va) / len(va) - mt) ** 2
out["combined"] = {"eta2_task": ss_bet_task / ss_tot, "eta2_procedure_within_task": ss_bet_proc / ss_tot}
pred = all(t["eta2_procedure"] >= 0.90 for t in out["tasks"].values())
kill = all(t["eta2_procedure"] < 0.10 for t in out["tasks"].values())
out["branch"] = "PROCEDURE_IS_A_COORDINATE" if not kill else "PROCEDURE_NOT_A_COORDINATE"
out["prediction_eta2_ge_0.90"] = pred
out["kill_fired"] = kill
out["declared"].append("two tuples, one arch; draw term measured on these tuples only")
json.dump(out, open(os.path.join(_R, "s134_summary.json"), "w"), indent=1)
print(json.dumps(out, indent=1)[:4000])
