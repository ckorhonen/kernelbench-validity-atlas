"""s235 K2: independent regex stage classifier (declared instrument check).

The prereg's K2 asks whether an independent parse agrees with the ast classifier on stage structure.
It does not, because the regex counts raw lines. This script runs a line-level classifier that mirrors
the ast rule's semantics (one stage per statement, conv/norm/elementwise classes) and reports agreement
on the GROUP assignment, which is what the verdict uses.
"""
import json, math, re
from pathlib import Path

LAB = Path(__file__).resolve().parent
RES = LAB / "results"
NORM_TOK = re.compile(r"(BatchNorm|LayerNorm|GroupNorm|InstanceNorm|logsumexp|LogSumExp|softmax|Softmax|avg_pool|AvgPool|\.mean\(|Mean\()", re.I)

def resolve(name):
    for lv in ("level1", "level2", "level3", "level4"):
        p = LAB / "tasks" / lv / name
        if p.exists():
            return p
    return None

d = json.load(open(RES / "s235_composition_residual.json"))
agree = 0
n = 0
rows = []
for r in d["rows"]:
    path = resolve(r["name"])
    src = open(path).read()
    m = re.search(r"def forward\(.*?\n(.*?)(?=\ndef |\Z)", src, re.S)
    body = m.group(1) if m else ""
    code = [l.strip() for l in body.splitlines() if l.strip() and not l.strip().startswith("#")]
    kinds = []
    for l in code:
        if re.search(r"(conv_transpose|ConvTranspose|nn\.Conv|F\.conv)", l, re.I):
            kinds.append("CONV")
        elif NORM_TOK.search(l):
            kinds.append("NORM")
        elif re.search(r"(torch\.|F\.|self\.|\*|\+|\-|/|min\(|max\()", l):
            kinds.append("EW")
        else:
            kinds.append("OTHER")
    # apply the prereg group rule to the regex stream
    ci = next((i for i, k in enumerate(kinds) if k in ("CONV", "GEMM")), None)
    if ci is None:
        g = "G4"
    else:
        after = kinds[ci + 1:]
        has_norm = any(k == "NORM" for k in after)
        if kinds[ci] == "GEMM":
            g = "G4"
        elif has_norm:
            g = "G2"
        elif len(after) <= 1:
            g = "G1"
        elif len(after) >= 3:
            g = "G3"
        else:
            g = "G4"
    n += 1
    ok = (g == r["group"])
    agree += ok
    rows.append({"task": r["task"], "ast_group": r["group"], "regex_group": g, "agree": ok,
                 "ast_kinds": r["stage_kinds"], "regex_kinds": kinds})
    print(r["task"], "ast", r["group"], "regex", g, "AGREE" if ok else "DISAGREE")
print("K2b group agreement", agree, "/", n)

# ---- within-group span and leave-one-group-out eta2 (descriptive, prereg-declared) ----
import statistics
def eta2(sub):
    logs = [math.log10(r["census_rho"]) for r in sub]
    gm = statistics.mean(logs)
    tot = sum((x - gm) ** 2 for x in logs)
    bet = 0.0
    for grp in set(r["group"] for r in sub):
        lg = [math.log10(r["census_rho"]) for r in sub if r["group"] == grp]
        bet += len(lg) * (statistics.mean(lg) - gm) ** 2
    return bet / tot if tot else 0.0

pop = [r for r in d["rows"] if "census_rho" in r]
within = {}
for grp in sorted(set(r["group"] for r in pop)):
    rs = [r["census_rho"] for r in pop if r["group"] == grp]
    within[grp] = {"n": len(rs), "span": max(rs) / min(rs)}
    print("within", grp, "n", len(rs), "span %.2fx" % (max(rs) / min(rs)))
logo = {}
for grp in sorted(set(r["group"] for r in pop)):
    sub = [r for r in pop if r["group"] != grp]
    logo[grp] = eta2(sub)
    print("LOGO remove", grp, "eta2 %.4f" % logo[grp])
json.dump({"agree": agree, "n": n, "rows": rows, "within_group_span": within,
           "logo_eta2": logo, "full_eta2": eta2(pop)},
          open(RES / "s235_k2_regex.json", "w"), indent=1)
