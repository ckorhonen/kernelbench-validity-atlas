"""s145b — authoritative table recomputation (round-21 F2). Declared extension of s145 (post-hoc leg:
no new measurement, recomputes from the same committed records so every cell in the repair table has a
producer). Written after s145's per-policy rows were recorded; it changes no s145 verdict.

Cells produced, per reference realization (def = benchmark-default flags, ieee = cudnn tf32 off,
64 = fp64 anchor), over the 56 r1 rows:
  - pass counts for the baseline arms (torch eager, torch_cmp compiled) and the hand pool,
  - per-arm verdict flips def->ieee (engine-class swap) and def->64 (anchor swap), with totals,
  - delivered-arm changes and full admissible-set changes under both policies,
  - hand-pool emptiness per reference (the reviewer's 37/4),
  - class-cell counts (distinct candidate-scaled budget-ratio classes) as recorded in s60/s62 convention.

Outputs lab/results/s145b_authoritative_table.json.
"""
import json, os, collections

def _kb_res_dir(here):
    for cand in (os.path.join(here, "results"), os.path.join(os.path.dirname(here), "results")):
        if os.path.isdir(cand):
            return cand
    return os.path.join(here, "results")


HERE = os.path.dirname(os.path.abspath(__file__))
RES = _kb_res_dir(HERE)
os.makedirs(RES, exist_ok=True)
import gzip
_gs = os.path.join(RES, "gate_stability.jsonl")
if not os.path.exists(_gs) and os.path.exists(_gs + ".gz"):
    _gs = _gs + ".gz"
rows = [json.loads(l) for l in (gzip.open(_gs, "rt") if _gs.endswith(".gz") else open(_gs))]
import gzip as _g
_tp = os.path.join(HERE, "r1_times.json")
times = json.load(_g.open(_tp + ".gz", "rt") if not os.path.exists(_tp) else open(_tp))

ARMS = [k for k in times[next(iter(times))] if True]
ARMS = sorted(set(ARMS))
PRECS = ["ieee", "tf32"]

out = {}
for ref, pk in (("def", "pass_def"), ("ieee", "pass_ieee"), ("64", "pass_64")):
    pass_counts = {a: sum(bool(r[pk].get(a)) for r in rows) for a in ARMS}
    hand = [a for a in ARMS if a.startswith("imp_")]
    hand_empty = sum(1 for r in rows if not any(r[pk].get(a) for a in hand))
    all_empty = sum(1 for r in rows if not any(r[pk].get(a) for a in ARMS))
    out[ref] = dict(pass_counts=pass_counts, hand_pool_empty=hand_empty, all_pool_empty=all_empty)

flips = {}
for ref in ("ieee", "64"):
    per_arm = {a: sum(bool(r["pass_def"].get(a)) != bool(r[f"pass_{ref}"].get(a)) for r in rows) for a in ARMS}
    flips[ref] = dict(per_arm=per_arm, total=sum(per_arm.values()),
                      n_rows_with_any_flip=sum(1 for r in rows
                                               if any(bool(r["pass_def"].get(a)) != bool(r[f"pass_{ref}"].get(a)) for a in ARMS)))
out["flips_def_to"] = flips

# delivered / admissible-set changes under the restricted policy (recorded gate_* fields)
def adm(r, ref):
    return sorted(r[f"gate_{ref}"]["admissible"])

out["delivery_under_restricted"] = {
    ref: dict(delivered_change=sum(r[f"gate_def"]["arm"] != r[f"gate_{ref}"]["arm"] for r in rows),
              admissible_set_change=sum(adm(r, "def") != adm(r, ref) for r in rows))
    for ref in ("ieee", "64")}

# distinct candidate-scaled ratio classes per reference (s60/s62 convention: 4-sig-fig on the ratio)
def classes(r, ref):
    vals = set()
    for a in ARMS:
        if not a.startswith("imp_"):
            continue
        rec = r["pass_" + ref].get(a)
        if rec is None:
            continue
        vals.add(a.split("[")[1].rstrip("]"))
    return len(vals)

out["ratio_class_tiles"] = {ref: sorted({a.split("[")[1].rstrip("]") for a in ARMS if a.startswith("imp_")})
                            for ref in ("def", "ieee", "64")}

json.dump(out, open(os.path.join(RES, "s145b_authoritative_table.json"), "w"), indent=1)
print(json.dumps(out, indent=1)[:4000])
