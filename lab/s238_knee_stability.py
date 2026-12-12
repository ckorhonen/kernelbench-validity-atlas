#!/usr/bin/env python3
"""s238 — realization-conditioned knee STABILITY: how many within-process draw repeats a knee needs
before its location stops moving, per realization arm.

Prereg: lab/s238_prereg.md (committed BEFORE this script existed: cfee67c). CPU reanalysis of committed
s221 rows only; no new measurement. Rule reused verbatim from s222 (fractions read from its shipped
rule object). Seed 20261212, 200 draws per (arm,k), k in {1,2,3,7}, sampling without replacement.
"""
import json, os, random, hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SRC = os.path.join(RES, "s221_e1_realization_boundary.jsonl")
S222 = os.path.join(RES, "s222_knee_analysis.json")
OUT = os.path.join(RES, "s238_knee_stability.json")
SEED = 20261212
DRAWS = 200
KS = [1, 2, 3, 7]
MODAL_BAR = 0.90


def knee_for_set(pts, knee_frac, step_frac):
    """pts: [(n, bw)] sorted by n. Rule verbatim from s222: peak computed inside the set."""
    if not pts:
        return None
    peak = max(bw for _, bw in pts)
    for i in range(1, len(pts)):
        n, bw = pts[i]
        prev_bw = pts[i - 1][1]
        if bw >= knee_frac * peak and bw >= step_frac * prev_bw:
            return (pts[i - 1][0], n)
    return None


def main():
    rule = json.load(open(S222))["rule"]
    knee_frac = rule["knee_frac_of_peak"]
    step_frac = rule["step_frac"]
    rows = [json.loads(l) for l in open(SRC)]
    cells = {}
    for r in rows:
        if "bw_gbs" not in r or "arm" not in r:
            continue
        cells.setdefault(r["arm"], {}).setdefault(r["n"], []).append(r["bw_gbs"])
    out = {"prereg": "lab/s238_prereg.md@cfee67c", "seed": SEED, "draws": DRAWS, "ks": KS,
           "modal_bar": MODAL_BAR, "rule_source": "results/s222_knee_analysis.json", "arms": {},
           "instrument": {}}

    # K1: k=7 full-set knee must reproduce s222 exactly
    s222 = json.load(open(S222))["arms"]
    k1 = {}
    for arm in sorted(cells):
        pts = sorted((n, sum(v) / len(v)) for n, v in cells[arm].items())
        got = knee_for_set(pts, knee_frac, step_frac)
        want = s222.get(arm, {}).get("knee_interval")
        k1[arm] = {"got": list(got) if got else None, "s222": want,
                   "match": (list(got) if got else None) == want}
    out["instrument"]["K1_s222_tieout"] = k1
    out["instrument"]["K1_pass"] = all(v["match"] for v in k1.values())

    # K2: resampler must never emit duplicate rep indices — checked inline while drawing
    k2_violations = 0
    rng = random.Random(SEED)
    for arm in sorted(cells):
        arm_out = {}
        for k in KS:
            counts = {}
            for _ in range(DRAWS):
                setpts = []
                for n in sorted(cells[arm]):
                    reps = cells[arm][n]
                    idx = rng.sample(range(len(reps)), min(k, len(reps)))
                    if len(set(idx)) != len(idx):
                        k2_violations += 1
                    setpts.append((n, sum(reps[i] for i in idx) / len(idx)))
                kk = knee_for_set(setpts, knee_frac, step_frac)
                key = "null" if kk is None else "%d-%d" % kk
                counts[key] = counts.get(key, 0) + 1
            modal = max(counts.items(), key=lambda kv: (kv[1], kv[0]))
            arm_out[str(k)] = {"distinct_intervals": len(counts),
                               "modal": modal[0], "modal_share": round(modal[1] / DRAWS, 4),
                               "top3": sorted(counts.items(), key=lambda kv: -kv[1])[:3],
                               "null_share": round(counts.get("null", 0) / DRAWS, 4)}
        arms = arm_out
        req = None
        for k in KS:
            if arms[str(k)]["modal_share"] >= MODAL_BAR:
                req = k
                break
        arms["required_k_for_modal_bar"] = req
        out["arms"][arm] = arms
    out["instrument"]["K2_duplicate_violations"] = k2_violations
    out["instrument"]["K2_pass"] = k2_violations == 0
    out["instrument"]["K3_rule_from_s222"] = {"knee_frac_of_peak": knee_frac, "step_frac": step_frac}

    if not (out["instrument"]["K1_pass"] and out["instrument"]["K2_pass"]):
        out["branch"] = "INSTRUMENT_FAILED"
    else:
        shares7 = [out["arms"][a]["7"]["modal_share"] for a in out["arms"]]
        shares3 = [out["arms"][a]["3"]["modal_share"] for a in out["arms"]]
        if min(shares7) < MODAL_BAR:
            out["branch"] = "KILL_STABILITY_NEEDS_MORE_REPS"
        elif min(shares3) >= MODAL_BAR:
            out["branch"] = "BRANCH_KNEE_STABLE_WITHIN_PROCESS"
        else:
            out["branch"] = "REPORT_PARTIAL"
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["instrument"], indent=1))
    for a in out["arms"]:
        print(a, {k: out["arms"][a][k]["modal_share"] for k in ("1", "2", "3", "7")},
              out["arms"][a]["required_k_for_modal_bar"])
    print("branch:", out["branch"])


if __name__ == "__main__":
    main()
