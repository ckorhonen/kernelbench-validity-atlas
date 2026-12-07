"""S187 — pre-prose audit for the follow-up manuscript (paper/FOLLOWUP_MANUSCRIPT.md).

Conventions frozen in this docstring BEFORE the run (P1/P3, same discipline as s50/s51):
each check names its artifact and field, regenerates the number from the committed rows, and asserts
that the manuscript cites that number. A check that cannot find its source is FAIL, not skipped. Exit
nonzero on any FAIL. CPU only; no GPU, no network.

Fixed check list (no post-hoc additions after the run):
 A01 census population: s183b population_n 53, n_ok 53; duplicate ids 74/79 repaired by s184/s184b.
 A02 distinct tasks 51 = 53 - 2; rate 27/51 = 0.5294; Wilson 95% [.3952, .6595].
 A03 s183b d1: 27 per-element exceedances, 26 proxy, verdict DEFINITION_ROBUST.
 A04 s183b p1: spread median 1.000, max 1.034907, 0 moves >1.5x, 0 verdict flips.
 A05 s183 env fingerprint: torch 2.14.1+cu130, CUDA 13.0, cuDNN 92400, driver 580.159.03, sm 12.1.
 A06 s183 b1: task 54 4.655214 -> 0.004137, spread 1125.315, one moving row.
 A07 s183 d1: deterministic mode moves 0/10.
 A08 s181: alignment inert 0/8 flip rows, engine varies 0; workspace pressure 6/6 inert; r1 9/10.
 A09 s185: workspace ceiling 0/8 engine changes, 0 verdict flips, spread max 1.0.
 A10 s182: CTRL 54 global proxy 1.9345441561522443 (bit-exact); four FLIP rows fp32-scale (<0.06).
 A11 s180 counts 27/0/0/0 at gates 1e-4/1e-3/1e-2/1e-1; population_n 55; s180b n_exceeding 55.
 A12 s180b: class separation 0.3471, within-class TF32 spread 0.8846, K2 fired.
 A13 s174 T1: 19.778839% frac_over, overlap 0.999960659, alpha 8.620199e-5, A1 alpha 1.0.
 A14 s174b T3: 17.931113% frac_over, overlap 0.999957390, cudnn-disabled fallback arm.
 A15 s179: 8/8 draws both tasks; ref frac medians .195515/.199296; a2 overlap >= .99995.
 A16 s186: 225 rows ok; per-cell R^2 and c* (conv-25 .4321/.561860, conv-32 .999922/.049182,
     gemm-95 .9999995/.013622, convT-77 1.0/.000602); gemm-40 A=0 degenerate.
 A17 s186 invariance: sigma/rms_C at c=1 w1 vs w025 ratios 1.000/1.000/0.965/1.000 (conv-25 2.60).
 A18 s186 conv-25: absolute sigma 1.531041e-5 -> 1.637722e-5 (1.07x), rms_C floor 0.0825.
 A19 s186 c_star_spread: within 2.435732, between 3.719549, ratio 1.53, G1_FAMILY_SEPARATION false.
 A20 s186 frozen verdict: W1_count 1, W2_count 0, W3_MIXED true (the declared frozen miss).
 A21 every results/ path cited in the manuscript resolves (plain or .gz).
"""
import gzip
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(HERE, "results")
if not os.path.isdir(RES):
    RES = os.path.join(ROOT, "results")
MS = os.path.join(ROOT, "paper", "FOLLOWUP_MANUSCRIPT.md")
OUT = os.path.join(RES, "s187_followup_audit.json")


def jload(name):
    p = os.path.join(RES, name)
    if os.path.exists(p):
        return json.load(open(p))
    if os.path.exists(p + ".gz"):
        return json.load(gzip.open(p + ".gz", "rt"))
    raise FileNotFoundError(name)


def jrows(name):
    p = os.path.join(RES, name)
    op = gzip.open if not os.path.exists(p) and os.path.exists(p + ".gz") else open
    path = p if os.path.exists(p) else p + ".gz"
    with op(path, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def wilson(k, n, z=1.959963984540054):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def close(a, b, tol=1e-6):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


ms = open(MS).read()
_ms_norm = re.sub(r"\s+", " ", ms)
checks = []


def add(cid, ok, detail, cite=None):
    cited = True if cite is None else (re.sub(r"\s+", " ", cite) in _ms_norm)
    checks.append(dict(id=cid, pass_=bool(ok), cited=cited, detail=detail))


# A01
s183b = jload("s183b_definition_count_summary.json")
s184b = jload("s184b_dupid_score.json")
add("A01", s183b["population_n"] == 53 and s183b["n_ok"] == 53
    and s184b["clauses"]["d1"]["74"]["duplicate"] and s184b["clauses"]["d1"]["79"]["duplicate"],
    f"population_n={s183b['population_n']} n_ok={s183b['n_ok']} dup74/79=True", "53 task cells")

# A02
p, lo, hi = wilson(27, 51)
add("A02", close(p, 0.5294, 1e-4) and abs(lo - 0.3952) < 5e-4 and abs(hi - 0.6595) < 5e-4,
    f"rate={p:.4f} wilson=[{lo:.4f},{hi:.4f}]", "[.3952, .6595]")

# A03
add("A03", s183b["d1_n_pe_exceed"] == 27 and s183b["d1_n_proxy_exceed"] == 26
    and s183b["d1_verdict"] == "DEFINITION_ROBUST",
    f"pe={s183b['d1_n_pe_exceed']} proxy={s183b['d1_n_proxy_exceed']} {s183b['d1_verdict']}",
    "27 cells exceed on the per-element statistic and 26")

# A04
add("A04", close(s183b["p1_spread_median"], 1.0) and abs(s183b["p1_spread_max"] - 1.0349074566) < 1e-8
    and s183b["p1_n_move_1p5"] == 0 and s183b["p1_n_verdict_flip"] == 0,
    f"median={s183b['p1_spread_median']} max={s183b['p1_spread_max']}",
    "spread median 1.000, maximum 1.035")

# A05
s183 = jload("s183_benchmark_discriminator_summary.json")
env = s183["env"]
add("A05", env["torch"] == "2.14.1+cu130" and env["cuda"] == "13.0" and env["cudnn"] == 92400
    and env["driver"] == "580.159.03" and env["sm"] == "12.1",
    json.dumps(env), "cuDNN 92400, driver\n580.159.03")

# A06
b54 = s183["b1_benchmark"]["54"]
add("A06", close(b54["rho_a"], 4.655213627744845) and abs(b54["rho_b"] - 0.0041368088) < 1e-9
    and abs(b54["spread"] - 1125.315152) < 1e-5 and b54["verdict_flip"] and s183["b1_moving_n"] == 1,
    f"rho_a={b54['rho_a']} rho_b={b54['rho_b']} spread={b54['spread']}",
    "from rho 4.655214 to 0.004137, a 1125.3x move")

# A07
add("A07", s183["d1_moving_n"] == 0 and s183["d1_verdict"] == "DETERMINISTIC_INERT",
    f"d1_moving_n={s183['d1_moving_n']}", "deterministic mode (0/10)")

# A08
s181 = jload("s181_alignment_controlled_summary.json")
add("A08", s181["a1_FLIP_moving"] == 0 and s181["a2_engine_varies"] == 0
    and s181["m1_verdict"] == "WORKSPACE_INERT" and s181["r1_pass_n"] == 9,
    f"a1={s181['a1_FLIP_moving']}/{s181['a1_FLIP_n']} engine_varies={s181['a2_engine_varies']} "
    f"r1={s181['r1_pass_n']}/10", "9 of 10 manipulation rows")

# A09
s185 = jload("s185_workspace_axis_summary.json")
add("A09", s185["w1_engine_changes"] == 0 and s185["w2_verdict_flips"] == 0
    and close(s185["w2_spread_max"], 1.0) and s185["n_ok"] == 24,
    f"engine_changes={s185['w1_engine_changes']} flips={s185['w2_verdict_flips']}", "0/8 engine changes")

# A10
rows = jrows("s182_protocol_replay.jsonl")
ctrl = [r for r in rows if r["kind"] == "CTRL"]
flip = [r for r in rows if r["kind"] == "FLIP"]
add("A10", len(ctrl) == 1 and ctrl[0]["problem_id"] == 54
    and ctrl[0]["global_proxy"] == 1.9345441561522443
    and all(r["global_proxy"] < 0.06 for r in flip),
    f"ctrl_proxy={ctrl[0]['global_proxy']} flips={[round(r['global_proxy'],4) for r in flip]}",
    "one control reproduces its recorded proxy")

# A11
s180 = jload("s180_gate_count_summary.json")
s180b = jload("s180b_gate_cpu.json")
cnt = s180["counts_on_this_draw"]
add("A11", [cnt["0.0001"], cnt["0.001"], cnt["0.01"], cnt["0.1"]] == [27, 0, 0, 0]
    and s180["population_n"] == 55 and s180b["label_integrity"]["n_exceeding"] == 55,
    f"counts={cnt} pop={s180['population_n']} oct_exceed={s180b['label_integrity']['n_exceeding']}",
    "**27 / 0 / 0 / 0**")

# A12
add("A12", abs(s180b["class_separation"] - 0.3471) < 5e-5
    and abs(s180b["within_class_family_spread"]["TF32_TENSOROP"] - 0.8846) < 5e-5
    and s180b["kills"]["K2_LABEL_NOT_KEY"] is True,
    f"sep={s180b['class_separation']} spread={s180b['within_class_family_spread']['TF32_TENSOROP']}",
    "class separation 0.347 is below the within-class family spread of 0.885")

# A13
s174 = jload("s174_pair_coordinate_summary.json")
t1 = [r for r in s174["rows"] if r["task"] == "T1"][0]
a2 = t1["arms"]["A2"]
add("A13", t1["n_total"] == 533729280 and abs(a2["1e-4"]["frac_over"] - 0.197788390024246) < 1e-9
    and abs(a2["1e-4"]["tail_overlap"] - 0.9999606594789934) < 1e-9
    and abs(a2["alpha"] - 8.620198887047789e-05) < 1e-12
    and close(t1["arms"]["A1"]["alpha"], 1.0, 1e-3),
    f"n={t1['n_total']} frac={a2['1e-4']['frac_over']} overlap={a2['1e-4']['tail_overlap']}",
    "19.78% of 533.7M elements")

# A14
s174b = jload("s174b_pair_coordinate_ext_summary.json")
t3 = [r for r in s174b["rows"] if r["task"] == "T3"][0]
a2b = t3["arms"]["A2"]
add("A14", abs(a2b["1e-4"]["frac_over"] - 0.17931113404670573) < 1e-9
    and abs(a2b["1e-4"]["tail_overlap"] - 0.9999573897185798) < 1e-9
    and t3["a3_construction"] == "cudnn_disabled_fallback",
    f"frac={a2b['1e-4']['frac_over']} overlap={a2b['1e-4']['tail_overlap']} a3={t3['a3_construction']}",
    "17.93% failing set\nat an overlap of 0.99962")

# A15
s179 = jload("s179_analysis.json")
t1a = s179["tasks"]["T1"]
t3a = s179["tasks"]["T3"]
add("A15", t1a["n_draws"] == 8 and t3a["n_draws"] == 8 and t1a["n_ref_exceed"] == 8
    and t3a["n_ref_exceed"] == 8
    and abs(t1a["ref_frac_over_1e-4"]["median"] - 0.19551497530733186) < 1e-9
    and abs(t3a["ref_frac_over_1e-4"]["median"] - 0.19929609937257523) < 1e-9
    and t1a["a2"]["overlap_min"] >= 0.99995 and t3a["a2"]["overlap_min"] >= 0.99995,
    f"T1 med={t1a['ref_frac_over_1e-4']['median']:.5f} T3 med={t3a['ref_frac_over_1e-4']['median']:.5f}",
    "8 of 8 draws on both conv-55 and\nconvT-57")

# A16
s186 = jload("s186_summary.json")
fits = {}
for c in s186["cells"]:
    fits[c["pid"]] = c["arms"]["w1"]["fit"]
ok16 = (s186["n_rows"] == 225 and s186["n_ok"] == 225
        and abs(fits[25]["r2"] - 0.4320980929) < 1e-6
        and abs(fits[32]["r2"] - 0.9999215591) < 1e-6
        and abs(fits[95]["r2"] - 0.9999995111) < 1e-6
        and abs(fits[77]["r2"] - 1.0) < 1e-6
        and fits[40]["A"] == 0.0
        and abs(fits[25]["c_star"] - 0.5618599540) < 1e-9
        and abs(fits[32]["c_star"] - 0.0491816523) < 1e-9
        and abs(fits[95]["c_star"] - 0.0136222418) < 1e-9
        and abs(fits[77]["c_star"] - 0.0006018685) < 1e-9)
add("A16", ok16, f"n_rows={s186['n_rows']} r2={{25:{fits[25]['r2']:.4f},32:{fits[32]['r2']:.6f}}}",
    "0.9999-1.000 in four of five cells")

# A17
def ratio(pid):
    a = [c for c in s186["cells"] if c["pid"] == pid][0]["arms"]
    w1 = a["w1"]["per_scale"]["1"]
    w025 = a["w025"]["per_scale"]["1"]
    return (w025["sigma"] / w025["rms_C"]) / (w1["sigma"] / w1["rms_C"])
ratios = {pid: ratio(pid) for pid in (25, 32, 40, 95, 77)}
add("A17", abs(ratios[32] - 1.0) < 1e-3 and abs(ratios[40] - 1.0) < 1e-3
    and abs(ratios[95] - 0.965) < 2e-3 and abs(ratios[77] - 1.0) < 1e-3
    and abs(ratios[25] - 2.60) < 0.02,
    "ratios=" + json.dumps({k: round(v, 4) for k, v in ratios.items()}),
    "1.000,\n1.000, 0.965 and 1.000")

# A18
c25 = [c for c in s186["cells"] if c["pid"] == 25][0]["arms"]
s1 = c25["w1"]["per_scale"]["1"]["sigma"]
s2 = c25["w025"]["per_scale"]["1"]["sigma"]
floor = min(v["rms_C"] for v in c25["w1"]["per_scale"].values())
add("A18", abs(s1 - 1.5310406293e-05) < 1e-12 and abs(s2 - 1.6377218095e-05) < 1e-12
    and abs(s2 / s1 - 1.07) < 0.01 and abs(floor - 0.0825) < 1e-3,
    f"sigma {s1:.6e}->{s2:.6e} ratio={s2/s1:.3f} rms_C floor={floor:.4f}",
    "1.531e-5 to 1.638e-5")

# A19
sp = s186["c_star_spread"]
add("A19", abs(sp["within_median"] - 2.435732) < 1e-5 and abs(sp["between_median"] - 3.719549) < 1e-5
    and abs(sp["between_median"] / sp["within_median"] - 1.527) < 0.01
    and s186["verdict"]["G1_FAMILY_SEPARATION"] is False,
    f"within={sp['within_median']} between={sp['between_median']} G1={s186['verdict']['G1_FAMILY_SEPARATION']}",
    "within-family spread is 2.44 log-units against a\nbetween-family spread of 3.72")

# A20
v = s186["verdict"]
add("A20", v["W1_count"] == 1 and v["W2_count"] == 0 and v["W3_MIXED"] is True
    and v["B1_count"] == 0 and v["R1_count"] == 2,
    json.dumps(v), "W1 1/5, W2 0/5, verdict W3_MIXED")

# A21
cited = sorted(set(re.findall(r"results/[A-Za-z0-9_.\-]+\.(?:jsonl|json|csv|tar\.gz)(?![A-Za-z])", ms)))
missing = [c for c in cited if not (os.path.exists(os.path.join(RES, c.split("results/")[-1]))
                                   or os.path.exists(os.path.join(RES, c.split("results/")[-1] + ".gz")))]
add("A21", not missing, f"cited={len(cited)} missing={missing}", "results/s186_weight_condition.jsonl")

passed = sum(1 for c in checks if c["pass_"] and c["cited"])
failed = [c for c in checks if not (c["pass_"] and c["cited"])]
summary = dict(script="lab/s187_followup_audit.py", n_checks=len(checks), n_pass=passed,
               n_fail=len(failed), checks=checks)
json.dump(summary, open(OUT, "w"), indent=1)
for c in checks:
    print(c["id"], "PASS" if c["pass_"] and c["cited"] else "FAIL",
          "" if c["pass_"] else "regen-mismatch", "" if c["cited"] else "uncited", c["detail"])
print("TOTAL", passed, "/", len(checks))
sys.exit(0 if not failed else 1)
