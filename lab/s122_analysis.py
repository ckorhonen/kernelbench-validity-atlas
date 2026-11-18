#!/usr/bin/env python3
"""s122 analysis: summarise v0 (harness-default flags), s122b (map protocol), s122c (3 draws) into
one artifact. CPU only, no GPU, reads committed results.
"""
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
ATOL = RTOL = 1e-4

MAP = {(2, 95): 2.3113489151000977e-3, (2, 25): 4.5240715481430964e-4,
       (2, 81): 1.6009807586669922e-4, (2, 77): 3.125e-2}
S120 = {(2, 95): 0.0485, (2, 25): 3.6e-7, (2, 77): 0.0078, (2, 81): None}

v0 = json.load(open(os.path.join(R, "s122_fp64_anchor.json")))
b = json.load(open(os.path.join(R, "s122b_fp64_anchor.json")))
c = json.load(open(os.path.join(R, "s122c_engine_draw.json")))

by_row = {}
for r in b:
    key = (r["level"], r["pid"])
    if r.get("status") != "ok":
        continue
    by_row[key] = dict(
        pid=r["pid"], K=r.get("K"), cfg=r.get("cfg"), verdict=r.get("verdict"),
        frac_ref=r["frac_ref_over_gate"], map_frac=MAP[key],
        frac_ratio=r.get("frac_ratio_to_map"), bits_eff=r.get("bits_eff_raw"),
        d_acc=r.get("d_acc"), d_tf32=r.get("d_tf32"),
        spearman_rel_cond=r.get("spearman_rel_cond"),
        K1=r.get("K1_pass"), K2=r.get("K2_rel"),
        s120_pred=S120.get(key),
    )

draws = {}
for r in c:
    if r.get("status") != "ok":
        continue
    draws.setdefault((r["level"], r["pid"]), []).append(
        dict(draw=r["draw"], frac=r["frac"], n_over=r["n_over"], rho=r["rho_ew"],
             engine_class=r["engine_class"], engine=r.get("engine_name", "")[:120]))

out = dict(note="s122 analysis: reference-vs-chunked-fp64-anchor under two flag protocols and three draws",
           rows={f"L{k[0]}/{k[1]}": v for k, v in by_row.items()},
           draws={f"L{k[0]}/{k[1]}": v for k, v in draws.items()},
           v0_flags=[dict(pid=r["pid"], flags=r.get("flags"), frac=r.get("frac_ref_over_gate"),
                          status=r.get("status")) for r in v0])

# derived: draw swing per row, engine stability, and whether the map frac sits inside the draw range
summary = []
for key, ds in draws.items():
    fr = [d["frac"] for d in ds]
    eng = {d["engine"] for d in ds}
    mf = MAP[key]
    summary.append(dict(
        pid=key[1], n_draws=len(ds), frac_min=min(fr), frac_max=max(fr),
        swing=max(fr) / max(min(fr), 1e-12), n_distinct_engine=len(eng),
        engine_class=ds[0]["engine_class"],
        map_frac=mf, map_inside_draw_range=min(fr) <= mf <= max(fr),
        map_over_max=max(fr) > 0 and mf / max(fr),
        fracs=fr,
    ))
out["summary"] = summary

json.dump(out, open(os.path.join(R, "s122_analysis.json"), "w"), indent=1, default=str)
for s in summary:
    print(json.dumps(s, default=str))
print("\nrows:")
for k, v in by_row.items():
    print(json.dumps(v, default=str))
