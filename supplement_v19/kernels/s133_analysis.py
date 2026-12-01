#!/usr/bin/env python3
"""s133 analysis — procedure-keyed variance decomposition (CPU, committed rows only)."""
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
SRC = os.path.join(_R, "s133_procedure_decomp_v1.jsonl")


def eta2(cells, arms):
    # cells: {(seed, arm): log_rho}
    grand = sum(cells.values()) / len(cells)
    ss_tot = sum((v - grand) ** 2 for v in cells.values())
    means = {a: sum(cells[(s, a)] for s in seeds) / len(seeds) for a in arms for seeds in [SEEDS]}
    ss_bet = sum(len(SEEDS) * (means[a] - grand) ** 2 for a in arms)
    return ss_bet / ss_tot if ss_tot > 0 else float("nan")


rows = [json.loads(l) for l in _kb_open(SRC)]
SEEDS = [r["seed"] for r in rows]
arms = sorted(rows[0]["arms"].keys())
cells = {}
per_arm = {a: {"rho": [], "frac4": [], "frac2": []} for a in arms}
for r in rows:
    for a in arms:
        v = r["arms"][a]
        cells[(r["seed"], a)] = math.log(max(v["rho"]["0.0001"], 1e-30))
        per_arm[a]["rho"].append(v["rho"]["0.0001"])
        per_arm[a]["frac4"].append(v["frac"]["0.0001"])
        per_arm[a]["frac2"].append(v["frac"]["0.01"])

e = eta2(cells, arms)
random.seed(0)
boot = []
for _ in range(2000):
    bs = [random.choice(SEEDS) for _ in SEEDS]
    c = {(i, a): cells[(s, a)] for i, s in enumerate(bs) for a in arms}
    g = sum(c.values()) / len(c)
    tot = sum((v - g) ** 2 for v in c.values())
    bet = 0.0
    for a in arms:
        m = sum(c[(i, a)] for i in range(len(bs))) / len(bs)
        bet += len(bs) * (m - g) ** 2
    boot.append(bet / tot if tot > 0 else float("nan"))
boot.sort()
summary = {
    "task": "L1/14",
    "prereg": "lab/s133_prereg.md (amendment 1 declared pre-v1)",
    "source": "results/s133_procedure_decomp_v1.jsonl",
    "n_draws": len(SEEDS),
    "arms": arms,
    "eta2_procedure": e,
    "eta2_ci95": [boot[int(0.025 * len(boot))], boot[int(0.975 * len(boot))]],
    "per_arm": {a: {"rho_med": sorted(per_arm[a]["rho"])[len(per_arm[a]["rho"]) // 2],
                    "rho_min": min(per_arm[a]["rho"]), "rho_max": max(per_arm[a]["rho"]),
                    "frac4_mean": sum(per_arm[a]["frac4"]) / len(per_arm[a]["frac4"]),
                    "frac2_mean": sum(per_arm[a]["frac2"]) / len(per_arm[a]["frac2"]),
                    "frac4_exceed_draws": sum(1 for f in per_arm[a]["frac4"] if f > 0)}
                for a in arms},
    "branch": ("PROCEDURE_IS_A_COORDINATE" if e >= 0.10 else "PROCEDURE_NOT_A_COORDINATE"),
    "kill_fired": e < 0.10,
    "declared": [
        "v0 (kept) measured P_B == P_A because precision 'highest' disables matmul tf32 regardless of the flag; amendment 1 defined arms by precision setting",
        "P_M ('medium', bf16) reproduced P_B ('high', tf32) to 4 decimals on 8/8 draws - recorded as an observation, not a claim about bf16 routing",
        "anchor took the whole-model fp64 path (square-operand slicing ambiguity, s130 debt) so no self-check row; whole-model fp64 is exact by construction",
        "one tuple = mechanism test, not a population statement; mantissa and dispatch co-vary across arms by construction",
    ],
}
out = os.path.join(_R, "s133_summary.json")
json.dump(summary, open(out, "w"), indent=1)
print(json.dumps(summary, indent=1))
