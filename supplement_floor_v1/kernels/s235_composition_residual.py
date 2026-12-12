"""s235 — composition-structure grouping of the >=10.4x dgrad residual.

Prereg: lab/s235_prereg.md @ bf2d868 (frozen before this file existed).
CPU only, committed records. No GPU, no service touched.
"""
import ast, json, os, re, math, statistics
from pathlib import Path

LAB = Path(__file__).resolve().parent
RES = LAB / "results"
OUT = RES / "s235_composition_residual.json"

# ---------- population ----------
s229 = json.load(open(RES / "s229_dgrad_sampling_summary.json"))
tasks = s229["tasks"]
assert len(tasks) == 17, len(tasks)
# K1: census span reproduced
census_rhos = [v["census_rho"] for v in tasks.values()]
span = max(census_rhos) / min(census_rhos)
print("K1 n_tasks", len(tasks), "census_span %.6f" % span, "recorded", s229["census_span"])

# ---------- source resolution (exact filename; L?/79 -> level1) ----------
def resolve(name):
    for lv in ("level1", "level2", "level3", "level4"):
        p = LAB / "tasks" / lv / name
        if p.exists():
            return p
    return None

# ---------- stage classification ----------
NORM_TOK = re.compile(r"(BatchNorm|LayerNorm|GroupNorm|InstanceNorm|logsumexp|LogSumExp|softmax|Softmax|avg_pool|AvgPool|\.mean\(|Mean\()", re.I)
GEMM_TOK = re.compile(r"(matmul|@|linear|Linear|Gemm|gemm|einsum)", re.I)
EW_TOK = re.compile(r"(add|Add|sub|Sub|mul|Mul|div|Div|clamp|Clamp|min\(|max\(|relu|ReLU|gelu|GELU|silu|SiLU|hardswish|HardSwish|tanh|Tanh|Scaling|scaling|\+|\-|\*|/)", re.I)

def classify(path):
    src = open(path).read()
    tree = ast.parse(src)
    fwd = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "forward":
            fwd = node
            break
    if fwd is None:
        return None
    stmts = [n for n in fwd.body if isinstance(n, (ast.Assign, ast.AugAssign, ast.Return, ast.Expr))]
    stages = []
    conv_idx = None
    for i, n in enumerate(stmts):
        seg = ast.get_source_segment(src, n) or ""
        kind = "OTHER"
        if re.search(r"(conv_transpose|ConvTranspose|nn\.Conv\d*d|conv\d*d\b|F\.conv)", seg, re.I):
            kind = "CONV"
        elif GEMM_TOK.search(seg):
            kind = "GEMM"
        elif NORM_TOK.search(seg):
            kind = "NORM"
        elif EW_TOK.search(seg):
            kind = "ELEMENTWISE"
        stages.append({"i": i, "kind": kind, "text": seg.strip()[:120]})
        if kind in ("CONV", "GEMM") and conv_idx is None:
            conv_idx = i
    return stages, conv_idx

def group_of(stages, conv_idx):
    if conv_idx is None:
        return "G4"
    after = stages[conv_idx + 1:]
    n_nonconv = len(after)
    has_norm = any(s["kind"] == "NORM" for s in after)
    if stages[conv_idx]["kind"] == "GEMM":
        return "G4"
    if has_norm:
        return "G2"
    if n_nonconv <= 1:
        return "G1"
    if n_nonconv >= 3:
        return "G3"
    return "G4"

rows = []
for key, v in sorted(tasks.items()):
    path = resolve(v["name"])
    if path is None:
        rows.append({"task": key, "name": v["name"], "group": "G4", "note": "unresolved"})
        continue
    stages, ci = classify(path)
    g = group_of(stages, ci) if stages else "G4"
    rows.append({
        "task": key, "name": v["name"], "group": g,
        "n_stages": len(stages) if stages else 0,
        "conv_idx": ci,
        "stage_kinds": [s["kind"] for s in stages] if stages else [],
        "census_rho": v["census_rho"], "rho_median": v["rho_median"],
        "rho_min": v["rho_min"], "rho_max": v["rho_max"], "spread": v["spread"],
    })

# K2: independent regex pass on raw source for a coarse stage count agreement
def regex_stage_count(path):
    src = open(path).read()
    m = re.search(r"def forward\(.*?\n(.*?)(?=\ndef |\Z)", src, re.S)
    body = m.group(1) if m else ""
    lines = [l.strip() for l in body.splitlines() if l.strip() and not l.strip().startswith("#")]
    return len(lines)

k2 = []
for r in rows:
    if "stage_kinds" not in r or r["n_stages"] == 0:
        continue
    path = resolve(r["name"])
    rc = regex_stage_count(path)
    k2.append((r["task"], r["n_stages"], rc, abs(r["n_stages"] - rc)))
print("K2 stage-count agreement (ast vs regex lines):", sum(1 for x in k2 if x[3] == 0), "/", len(k2))
for x in k2:
    print("   ", x)

# ---------- group statistics ----------
by_g = {}
for r in rows:
    if "census_rho" not in r:
        continue
    by_g.setdefault(r["group"], []).append(r)

pop_med = statistics.median([r["census_rho"] for r in rows if "census_rho" in r])
all_log = [math.log10(r["census_rho"]) for r in rows if "census_rho" in r]
grand = statistics.mean(all_log)
ss_tot = sum((x - grand) ** 2 for x in all_log)
ss_between = 0.0
group_stats = {}
for g, rs in sorted(by_g.items()):
    logs = [math.log10(r["census_rho"]) for r in rs]
    gm = statistics.mean(logs)
    ss_between += len(logs) * (gm - grand) ** 2
    group_stats[g] = {
        "n": len(rs),
        "median_census_rho": statistics.median([r["census_rho"] for r in rs]),
        "max_census_rho": max(r["census_rho"] for r in rs),
        "min_census_rho": min(r["census_rho"] for r in rs),
        "median_spread": statistics.median([r["spread"] for r in rs]),
        "tasks": [r["task"] for r in rs],
    }
eta2 = ss_between / ss_tot if ss_tot > 0 else 0.0
pairwise = {}
gs = sorted(group_stats)
for i in range(len(gs)):
    for j in range(i + 1, len(gs)):
        a, b = group_stats[gs[i]]["median_census_rho"], group_stats[gs[j]]["median_census_rho"]
        pairwise[f"{gs[i]}|{gs[j]}"] = max(a, b) / min(a, b)
print("eta2 %.4f" % eta2, "pop_med %.4f" % pop_med)
print(json.dumps(group_stats, indent=1))
print("pairwise median ratios", json.dumps(pairwise))

# ---------- frozen rule ----------
within2x = all(abs(math.log10(v["median_census_rho"] / pop_med)) < math.log10(2.0) for v in group_stats.values())
max_pair = max(pairwise.values()) if pairwise else 1.0
if eta2 < 0.30 and within2x:
    verdict, reason = "BRANCH_COMPOSITION_FLAT", "eta2 < 0.30 and all group medians within 2x of population median"
elif eta2 >= 0.30 and max_pair >= 3.0:
    verdict, reason = "BRANCH_COMPOSITION_SPLITS", "eta2 >= 0.30 and a pair of groups differs >= 3x in median"
else:
    verdict, reason = "BRANCH_PARTIAL", "neither clause fired"
print("VERDICT", verdict, "|", reason)
print("max_pair %.3f within2x %s" % (max_pair, within2x))

out = {
    "prereg": "lab/s235_prereg.md @ bf2d868 (frozen before script)",
    "k1": {"n_tasks": len(tasks), "census_span_recomputed": span, "recorded": s229["census_span"]},
    "k2_stage_count": {"agree_exact": sum(1 for x in k2 if x[3] == 0), "n": len(k2), "rows": k2},
    "rows": rows,
    "group_stats": group_stats,
    "eta2": eta2,
    "pairwise_median_ratios": pairwise,
    "population_median_census_rho": pop_med,
    "verdict": verdict,
    "verdict_reason": reason,
}
json.dump(out, open(OUT, "w"), indent=1)
print("wrote", OUT)
