"""S201 — pre-submission audit for paper/FOLLOWUP_MANUSCRIPT_V3.md (repair round for Hz6gJbv7P1bUAR1K).

Conventions frozen in this docstring BEFORE the run (P1/P3, same discipline as s195/s187): every check names
its artifact and field, RECOMPUTES the number from committed rows, and asserts the manuscript cites that
number. A check that cannot find its source is FAIL, not skipped. Exit nonzero on any FAIL. CPU only.

Fixed check list (no post-hoc additions after the run). C01-C20 carry over from s195 against the V3 text;
C21 is the new floor-band recomputation; C22-C25 are the repair-round additions (F1 ladder relabelling,
F2 operand formula, F5 resolver claim, checkout recipe).
 C01 s193 summary: census_n 55, valid_n 55, exceed_1e-4 55, rate 1.0.
 C02 s193 scored rows: ratio median 1.000937, min 0.647892, max 1.292512, 52 within 25%.
 C03 s193 summary gate_vector 55/6/0/0.
 C04 Wilson 55/200 = 0.275 [0.2178, 0.3407].
 C05 s193 identity manifest: 55 rows, 0 errors, 0 filename mismatches.
 C06 the six 1e-3 rows' element counts (s193 jsonl, s191 jsonl, s184 jsonl).
 C07 five statistic-divergence rows with their rho_pe/rho_proxy pairs; L2/14 611x and 5 of 1024 elements.
 C08 s194 M3 A vs s186 variance-space A: ratios 8.8x .. 84x.
 C09 s194 M3 pred_over_meas_bottom: 15/15 within 10%, 13/15 within 5%.
 C10 s194 variance-space over-prediction at c=2^-8: 8/15 >2x; 9.13x, 3.54x, 22.89x, 30.13x.
 C11 s194b conv-25 deep subrange: slope 0.977, r2 0.9996, sigma/c spread 1.16, deepest 2.01e-8, 381x.
 C12 s194b gemm-95 fit: A 2.17e-8, RMS 0.00475, pred 1.01x.
 C13 s186 c_star values 0.56186 / 0.04918 / 0.01362 / 0.000602.
 C14 s186 invariance ratios 1.000/1.000/1.000/0.965 and conv-25 2.60x.
 C15 s186 conv-25 absolute sigma 1.531e-5 -> 1.638e-5 (1.07x), deepest-rung rms_C 0.08296.
 C16 s174 T1: 19.78% over, 105,565,531 elements, overlap 0.9999607, A2 alpha 8.62e-5, A1 alpha 1.0.
 C17 s174b T3: 17.93%, overlap 0.9999574, fallback overlap 0.99962.
 C18 s179: 8/8 draws exceed, frac medians 0.195515/0.199296, A2 overlap min >= 0.99995.
 C19 s180b: class separation 0.347, within-class spread 0.885.
 C20 s183 b1: task 54 4.655214 -> 0.004137, one of ten rows moving.
 C21 s200 F4: the gemm-95 A moved by -0.5% refits B to RMS 0.00320 < 0.00475 (defect confirmed), the
     stored A profile is degenerate (hi-lo <= 1e-18), and the manuscript states "0.00320", "0.00475",
     "0.00643" and "grid band", not a confidence interval.
 C22 F1: s186_weight_condition.py's make_input multiplies the INPUT tensor by the ladder scale while
     build_weights fixes parameters per arm; the manuscript says so ("input-scale experiment", "the inputs",
     wscale in {1, 0.25}) and the ladder paragraph no longer calls c a parameter-scale coordinate.
 C23 F2: the manuscript's rho formula names operand O with O_X=anchor and O_R=reference, cites the three
     producer lines, states eval.py scales on the candidate, and carries the s199 invariance numbers
     (55/55, 55/6/0/0, 0.0031, 5.4e-5, 0.985-1.316, ratio 1.0005).
 C24 F5: Section 6 no longer claims the producers share a resolver: it names the hard-coded-home-path
     producers explicitly, says the resolver covers row-streams, and carries a checkout recipe
     (repo URL, commit, torch 2.14.1+cu130, task sources at 423217d).
 C25 F4/F5 language: no unsupported "confidence interval"/"universal floor"/"per-family" claim; the
     manuscript says "in-sample", "band", "cell-specific".
 C26 every results/ path cited in the manuscript resolves (plain or .gz).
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
MS = os.path.join(ROOT, "paper", "FOLLOWUP_MANUSCRIPT_V3.md")
OUT = os.path.join(RES, "s201_v3_audit.json")


def jload(name):
    p = os.path.join(RES, name)
    if os.path.exists(p):
        return json.load(open(p))
    if os.path.exists(p + ".gz"):
        return json.load(gzip.open(p + ".gz", "rt"))
    raise FileNotFoundError(name)


def jrows(name):
    p = os.path.join(RES, name)
    if os.path.exists(p):
        op, path = open, p
    else:
        op, path = gzip.open, p + ".gz"
    with op(path, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def wilson(k, n, z=1.959963984540054):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


ms = open(MS).read()
_norm = re.sub(r"\s+", " ", ms)
checks = []


def ck(cid, cond, detail):
    checks.append(dict(id=cid, ok=bool(cond), detail=detail))
    print(("PASS " if cond else "FAIL ") + cid + " " + detail)


def has(token):
    return token in _norm


# C01
s193 = jload("s193_level_census_summary.json")
ck("C01", s193["census_n"] == 55 and s193["valid_n"] == 55 and s193["exceed_1e-4"] == 55
   and has("55 of 55 still exceed"),
   f"census_n={s193['census_n']} valid={s193['valid_n']} exceed={s193['exceed_1e-4']}")

# C02
rows = s193["scored"]
rat = sorted(r["rho_proxy"] / r["oct_rho_strict"] for r in rows)
n25 = sum(1 for x in rat if abs(x - 1) <= 0.25)
med = rat[len(rat) // 2] if len(rat) % 2 else 0.5 * (rat[len(rat) // 2 - 1] + rat[len(rat) // 2])
ck("C02", abs(med - 1.000937) < 1e-4 and abs(rat[0] - 0.647892) < 1e-4
   and abs(rat[-1] - 1.292512) < 1e-4 and n25 == 52
   and has("1.0009") and has("0.6479") and has("1.2925") and has("52 of 55"),
   f"median={med:.6f} min={rat[0]:.6f} max={rat[-1]:.6f} within25={n25}")

# C03
gv = s193["gate_vector"]
ck("C03", gv["0.0001"] == 55 and gv["0.001"] == 6 and gv["0.01"] == 0 and gv["0.1"] == 0
   and has("55/6/0/0"), f"gate_vector={gv}")

# C04
p, lo, hi = wilson(55, 200)
ck("C04", abs(p - 0.275) < 1e-9 and abs(lo - 0.2178) < 1e-4 and abs(hi - 0.3407) < 1e-4
   and has("55/200 = 0.275") and has("[0.218, 0.341]"),
   f"{p:.4f} [{lo:.4f},{hi:.4f}]")

# C05
man = jload("s193_identity_manifest.json")
if isinstance(man, dict):
    mrows = man.get("rows", man.get("manifest", []))
    merr = man.get("errors", man.get("n_errors", 0))
else:
    mrows, merr = man, 0
ck("C05", len(mrows) == 55 and merr == 0 and has("0 errors, 0 filename mismatches"),
   f"manifest_rows={len(mrows)} errors={merr}")

# C06 — element counts at 1e-3 for the six named level-2 rows
want = {(2, 11): 5188, (2, 19): 319784, (2, 34): 24166, (2, 61): 292118, (2, 17): 60, (2, 79): 754}
found = {}
for name in ("s193_level_census.jsonl", "s191_level_identity.jsonl", "s184_dupid_repair.jsonl"):
    for r in jrows(name):
        k = (r.get("level"), r.get("problem_id"))
        if k in want and isinstance(r.get("gates"), dict):
            g = r["gates"].get("0.001", {})
            if "n_over_pe" in g:
                found[k] = g["n_over_pe"]
ok6 = all(found.get(k) == v for k, v in want.items())
toks = ["5,188", "319,784", "24,166", "292,118", "754"]
ck("C06", ok6 and all(has(t) for t in toks), f"found={found}")

# C07 — statistic divergence rows
div = [(r["level"], r["problem_id"], r["rho_pe"], r["rho_proxy"]) for r in rows
       if r["rho_pe"] >= 1 and r["rho_proxy"] < 1]
d14 = [r for r in rows if r["level"] == 2 and r["problem_id"] == 14][0]
l214 = [r for r in jrows("s193_level_census.jsonl") if r["level"] == 2 and r["problem_id"] == 14]
n_over_14 = l214[0]["gates"]["0.0001"]["n_over_pe"] if l214 else None
ratio14 = d14["rho_pe"] / d14["rho_proxy"]
pairs = ["1.2898", "0.96485", "1.0464", "0.81705", "9.7905", "0.01603",
         "1.1911", "0.99103", "1.0817", "0.80915"]
ck("C07", len(div) == 5 and abs(ratio14 - 611) < 1 and n_over_14 == 5
   and all(has(t) for t in pairs) and has("611x") and has("5 of its 1024 elements"),
   f"n_div={len(div)} ratio14={ratio14:.1f} n_over_14={n_over_14}")

# C08 — log-space vs variance-space intercept
s194 = jload("s194_log_refit.json")
s186 = jload("s186_summary.json")
varA = {}
for c in s186["cells"]:
    for arm, v in c["arms"].items():
        varA[(c["pid"], arm)] = v.get("fit", {}).get("A")
ratios = []
for cell in s194["cells"]:
    a = cell["M3"].get("A")
    va = varA.get((cell["pid"], cell["arm"]))
    if a and va:
        ratios.append(va / a)
ck("C08", abs(min(ratios) - 8.8) < 0.15 and abs(max(ratios) - 84.4) < 0.5
   and has("8.8x") and has("84x"), f"min={min(ratios):.1f} max={max(ratios):.1f} n={len(ratios)}")

# C09 — bottom-rung prediction
pred = [cell["M3"]["pred_over_meas_bottom"] for cell in s194["cells"]]
w10 = sum(1 for x in pred if abs(x - 1) <= 0.10)
w5 = sum(1 for x in pred if abs(x - 1) <= 0.05)
ck("C09", len(pred) == 15 and w10 == 15 and w5 == 13 and has("all 15 cell-arms") and has("13 of them"),
   f"n={len(pred)} w10={w10} w5={w5}")

# C10 — variance-space over-prediction at c=2^-8
over = []
for cell in s194["cells"]:
    v = None
    for c in s186["cells"]:
        if c["pid"] == cell["pid"]:
            v = c["arms"][cell["arm"]]
            break
    fit = v.get("fit", {})
    A, B = fit.get("A"), fit.get("B")
    meas = v["per_scale"].get(str(2 ** -8), {}).get("sigma")
    if A is None or B is None or not meas:
        continue
    over.append((cell["pid"], cell["arm"], math.sqrt(A * A + (B * 2 ** -8) ** 2) / meas))
n2 = sum(1 for x in over if x[2] > 2)
vals = {round(x[2], 2) for x in over}
ck("C10", n2 == 8 and has("8 of the 15") and has("9.13x") and has("3.54x")
   and has("22.89x") and has("30.13x"), f"n2={n2} of {len(over)} max={max(x[2] for x in over):.2f}")

# C11 — conv-25 deep subrange recomputation
b = jload("s194b_deep_floor.json")
h25 = [x for x in b["H1_H3"] if x["pid"] == 25][0]
sub = [(c, s) for c, s in zip(h25["scales"], h25["sigma"]) if 2 ** -12 <= c <= 2 ** -4]
xs = [math.log10(c) for c, _ in sub]
ys = [math.log10(s) for _, s in sub]
n = len(xs)
mx, my = sum(xs) / n, sum(ys) / n
slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
inter = my - slope * mx
ss_res = sum((y - (inter + slope * x)) ** 2 for x, y in zip(xs, ys))
ss_tot = sum((y - my) ** 2 for y in ys)
r2 = 1 - ss_res / ss_tot
spread = max(s / c for c, s in sub) / min(s / c for c, s in sub)
deep = h25["deepest_sigma"]
A25 = varA[(25, "w1")]
ck("C11", abs(slope - 0.977) < 2e-3 and abs(r2 - 0.9996) < 5e-4 and abs(spread - 1.16) < 0.01
   and abs(deep - 2.013e-8) / 2.013e-8 < 1e-2 and abs(A25 / deep - 381) < 2
   and has("0.977") and has("0.9996") and has("1.16") and has("2.01e-8") and has("381x"),
   f"slope={slope:.4f} r2={r2:.5f} spread={spread:.3f} deep={deep:.3e} ratio={A25/deep:.1f}")

# C12 — gemm-95 floor
h95 = [x for x in b["H2_deep_refit"] if x["pid"] == 95][0]
ck("C12", abs(h95["A"] - 2.17e-8) / 2.17e-8 < 0.01 and abs(h95["rms_all"] - 0.005) < 3e-4
   and abs(h95["pred_over_meas_bottom"] - 1.01) < 0.01
   and has("2.17\\times10^{-8}") and has("1.01x"),
   f"A={h95['A']:.3e} rms={h95['rms_all']:.5f} pred={h95['pred_over_meas_bottom']:.3f}")

# C13 — c_star
cs = {}
for c in s186["cells"]:
    for arm, v in c["arms"].items():
        if arm == "w1":
            cs[c["pid"]] = v.get("fit", {}).get("c_star")
ck("C13", abs(cs[25] - 0.56186) < 1e-4 and abs(cs[32] - 0.04918) < 1e-4
   and abs(cs[95] - 0.01362) < 1e-4 and abs(cs[77] - 0.000602) < 1e-6
   and all(has(t) for t in ("0.56186", "0.04918", "0.01362", "0.000602")),
   f"c_star={cs}")

# C14 — invariance ratios
inv = {}
for c in s186["cells"]:
    w1 = c["arms"]["w1"]["per_scale"]["1"]
    w025 = c["arms"]["w025"]["per_scale"]["1"]
    inv[c["pid"]] = (w025["sigma"] / w025["rms_C"]) / (w1["sigma"] / w1["rms_C"])
ck("C14", abs(inv[32] - 1.000) < 2e-3 and abs(inv[40] - 1.000) < 2e-3
   and abs(inv[77] - 1.000) < 2e-3 and abs(inv[95] - 0.965) < 2e-3 and abs(inv[25] - 2.60) < 0.01
   and has("1.000, 1.000, 1.000") and has("0.965") and has("2.60x"),
   f"ratios={ {k: round(v,3) for k,v in inv.items()} }")

# C15 — conv-25 absolute sigma and deepest rms_C
c25 = [c for c in s186["cells"] if c["pid"] == 25][0]
s_w1 = c25["arms"]["w1"]["per_scale"]["1"]["sigma"]
s_w025 = c25["arms"]["w025"]["per_scale"]["1"]["sigma"]
floor = min(v["rms_C"] for v in c25["arms"]["w1"]["per_scale"].values())
ck("C15", abs(s_w1 - 1.531e-5) / 1.531e-5 < 2e-3 and abs(s_w025 - 1.638e-5) / 1.638e-5 < 2e-3
   and abs(s_w025 / s_w1 - 1.07) < 0.01 and abs(floor - 0.08296) < 2e-4
   and has("1.531e-5") and has("1.638e-5") and has("1.07x") and has("0.08296"),
   f"w1={s_w1:.4e} w025={s_w025:.4e} ratio={s_w025/s_w1:.3f} floor={floor:.5f}")

# C16 — T1 inheritance
t1 = jload("s174_pair_coordinate_summary.json")["rows"][0]
a2 = t1["arms"]["A2"]["1e-4"]
a1 = t1["arms"]["A1"]
ck("C16", abs(a2["frac_over"] - 0.19778839) < 1e-6 and a2["n_ref_over"] == 105565531
   and abs(a2["tail_overlap"] - 0.999960659) < 1e-7
   and abs(t1["arms"]["A2"]["alpha"] - 8.620199e-5) / 8.620199e-5 < 1e-3
   and abs(a1["alpha"] - 1.00007) < 1e-3
   and has("19.78%") and has("105,565,531") and has("0.9999607")
   and has("8.62\\times10^{-5}") and has("1.00007"),
   f"frac={a2['frac_over']:.6f} n_ref={a2['n_ref_over']} overlap={a2['tail_overlap']:.7f}")

# C17 — T3 inheritance
t3 = jload("s174b_pair_coordinate_ext_summary.json")["rows"][0]
a2t3 = t3["arms"]["A2"]["1e-4"]
fb = t3["arms"].get("A3", {}).get("1e-4", {})
ck("C17", abs(a2t3["frac_over"] - 0.17931113) < 1e-6
   and abs(a2t3["tail_overlap"] - 0.999957390) < 1e-7
   and abs(fb.get("tail_overlap", 0) - 0.99962) < 1e-4
   and has("17.93%") and has("0.9999574") and has("0.99962"),
   f"frac={a2t3['frac_over']:.6f} overlap={a2t3['tail_overlap']:.7f} fb={fb.get('tail_overlap')}")

# C18 — draw inheritance
s179 = jload("s179_analysis.json")["tasks"]
ck("C18", s179["T1"]["n_ref_exceed"] == 8 and s179["T3"]["n_ref_exceed"] == 8
   and abs(s179["T1"]["ref_frac_over_1e-4"]["median"] - 0.195515) < 1e-4
   and abs(s179["T3"]["ref_frac_over_1e-4"]["median"] - 0.199296) < 1e-4
   and min(s179["T1"]["a2"]["overlap_min"], s179["T3"]["a2"]["overlap_min"]) >= 0.99995
   and has("0.195515") and has("0.199296") and has("0.99995"),
   f"T1={s179['T1']['n_ref_exceed']}/8 T3={s179['T3']['n_ref_exceed']}/8 "
   f"medians={s179['T1']['ref_frac_over_1e-4']['median']:.6f}/{s179['T3']['ref_frac_over_1e-4']['median']:.6f}")

# C19 — class separation
s180b = jload("s180b_gate_cpu.json")
sep = s180b["class_separation"]
spread = s180b["within_class_family_spread"]
sepv = sep if isinstance(sep, (int, float)) else sep.get("value", sep.get("separation"))
spv = spread if isinstance(spread, (int, float)) else spread.get("TF32_TENSOROP")
ck("C19", abs(sepv - 0.347) < 5e-3 and abs(spv - 0.885) < 5e-3
   and has("0.347") and has("0.885"), f"sep={sepv} spread={spv}")

# C20 — benchmark-mode movement
s183 = jload("s183_benchmark_discriminator_summary.json")
b1 = s183["b1_benchmark"]
m54 = b1.get("54") or b1.get(54)
ck("C20", s183["b1_moving_n"] == 1 and m54 is not None and m54.get("moves") is True
   and abs(m54.get("rho_a", 0) - 4.655214) < 1e-5
   and abs(m54.get("rho_b", 0) - 0.004137) < 1e-5
   and has("4.655214 to 0.004137"),
   f"moving={s183['b1_moving_n']} m54={m54}")

# C21 — cited paths resolve
cited = sorted(set(re.findall(r"results/[A-Za-z0-9_.\-]+\.(?:jsonl|json|csv|tar\.gz)(?![A-Za-z])", ms)))
missing = [c for c in cited if not (os.path.exists(os.path.join(RES, c.split("results/")[-1]))
                                    or os.path.exists(os.path.join(RES, c.split("results/")[-1] + ".gz")))]
ck("C26", not missing, f"cited={len(cited)} missing={missing}")


# C21 — F4 floor check (s200)
s200 = jload("s200_f4_floor_check.json")
v2 = s200["V2_A_0995"]
v3 = s200["V3_A_1005"]
v4 = s200["V4_profile"]
ck("C21", s200["verdict"] == "FLOOR_NOT_IDENTIFIED_BY_OBJECTIVE" and v2["defect_confirmed"] is True
   and abs(v2["rms"] - 0.003202) < 2e-6 and abs(s200["V1_reproduce"]["rms"] - 0.0047474) < 2e-6
   and abs(v3["rms"] - 0.0064277) < 2e-6 and v4["degenerate"] is True
   and has("0.00320") and has("0.00475") and has("0.00643") and has("grid band"),
   f"v2_rms={v2['rms']:.6f} v1_rms={s200['V1_reproduce']['rms']:.6f} degenerate={v4['degenerate']}")

# C22 — F1 ladder relabelling, verified from the producer source
wsrc = open(os.path.join(HERE, "s186_weight_condition.py")).read() if os.path.exists(
    os.path.join(HERE, "s186_weight_condition.py")) else open(os.path.join(ROOT, "kernels",
    "s186_weight_condition.py")).read()
ck("C22", "torch.rand(*shp)" in wsrc and "torch.rand(*shp) * scale" in wsrc and "def make_input" in wsrc
   and "def build_weights" in wsrc and "wscale" in wsrc
   and has("input-scale experiment") and has("multiplies **the inputs**")
   and has("{1, 0.25}") and "global parameter-scale" not in _norm,
   "producer scales inputs; manuscript relabelled")

# C23 — F2 operand formula + s199 invariance
s199 = jload("s199_orientation_census_summary.json")
s199b = jload("s199b_tieout.json")
ck("C23", s199["verdict"] == "ORIENTATION_INERT" and s199["n_ok"] == 55
   and s199["gate_vector_X"] == s199["gate_vector_R"]
   and abs(s199b["tieout"]["max_rel_rho_R"] - 2.354e-13) < 1e-15
   and s199b["arg_dev_ratio"]["over_1p5"] == 0
   and abs(s199b["arg_dev_ratio"]["min"] - 0.9854) < 1e-3
   and abs(s199b["arg_dev_ratio"]["max"] - 1.3162) < 1e-3
   and has("O_X") and has("O_R") and has("s193_level_census.py:131") and has("s183_arm.py:125")
   and has("s184_arm.py:121") and has("allclose") and has("0.0031") and has("5.4e-5")
   and has("0.985") and has("1.316") and has("1.0005"),
   f"verdict={s199['verdict']} n={s199['n_ok']} ratio=[{s199b['arg_dev_ratio']['min']:.4f},"
   f"{s199b['arg_dev_ratio']['max']:.4f}]")

# C24 — F5 resolver claim + checkout recipe
ck("C24", has("hard-coded home-directory paths") and has("not as in-package reruns")
   and has("the resolver covers the row-streams") and has("Checkout recipe")
   and has("kernelbench-validity-atlas") and has("torch 2.14.1+cu130") and has("423217d")
   and "regenerates every number" not in _norm,
   "Section 6 scoped to producers/row-streams with recipe")

# C25 — F4/F5 language
withdrawn = "Three claims from the previous version are withdrawn here by measurement rather than argument:"
c25_ok = (has("not an identified intercept") and has("in-sample") and has("cell-specific")
          and _norm.lower().count("confidence interval") == 1
          and _norm.count("universal error floor") <= 1
          and ("universal error floor" not in _norm or withdrawn in _norm or "universal error floor\" is a flat objective" in _norm)
          and "no family-level separation" in _norm)
ck("C25", c25_ok, "no interval/universal-floor/per-family overclaim")

# C26 — cited paths resolve
cited = sorted(set(re.findall(r"results/[A-Za-z0-9_.\-]+\.(?:jsonl|json|csv|tar\.gz)(?![A-Za-z])", ms)))
missing = [c for c in cited if not (os.path.exists(os.path.join(RES, c.split("results/")[-1]))
                                    or os.path.exists(os.path.join(RES, c.split("results/")[-1] + ".gz")))]
ck("C26", not missing, f"cited={len(cited)} missing={missing}")

n_pass = sum(1 for c in checks if c["ok"])
json.dump(dict(checks=checks, n_pass=n_pass, n_checks=len(checks),
               manuscript=os.path.basename(MS)), open(OUT, "w"), indent=1)
print(f"AUDIT {n_pass}/{len(checks)}")
sys.exit(0 if n_pass == len(checks) else 1)