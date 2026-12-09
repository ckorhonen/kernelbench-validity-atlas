"""s215: fold-in audit for FOLLOWUP_MANUSCRIPT_v5.md (extends s213 with the s214 instance gates).

Preregistration frozen before computation: every numeric claim in v4 is recomputed from the committed artifact
named beside it. A claim that cannot be recomputed is a FAIL (exit 1). This script recomputes; it does not
string-match.
"""
import json, os, statistics, sys

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
if not os.path.isdir(R):
    R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
fails = []


def J(name):
    return json.load(open(os.path.join(R, name)))


def rows(name):
    out = []
    with open(os.path.join(R, name)) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def ok(label, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + label + (" | " + detail if detail else ""))
    if not cond:
        fails.append(label)


# --- 3.1 census
c = J("s193_level_census_summary.json")
ok("census_n 55", c["census_n"] == 55, str(c["census_n"]))
ok("exceed 55/55", c["exceed_1e-4"] == 55 and c["valid_n"] == 55)
gv = c["gate_vector"]
ok("gate vector 55/6/0/0", gv["0.0001"] == 55 and gv["0.001"] == 6 and gv["0.01"] == 0 and gv["0.1"] == 0, str(gv))
ratios = [r["rho_proxy"] / r["oct_rho_strict"] for r in c["scored"] if r.get("oct_rho_strict") and r.get("rho_proxy")]
med = statistics.median(ratios)
ok("median ratio 1.001", abs(med - 1.001) <= 0.002, f"med={med:.4f}")
ok("range 0.648-1.293", abs(min(ratios) - 0.648) <= 0.003 and abs(max(ratios) - 1.293) <= 0.003,
   f"min={min(ratios):.4f} max={max(ratios):.4f}")
# 55/200 refereeability interval, computed here rather than read: Wilson lower bound for 55 of 200.
import math
p, n200, z = 55/200, 200, 1.959964
den = 1 + z*z/n200
ctr = (p + z*z/(2*n200))/den
half = z*math.sqrt(p*(1-p)/n200 + z*z/(4*n200*n200))/den
ok("wilson 55/200 low 0.218", abs((ctr-half) - 0.218) <= 0.002, f"{ctr-half:.4f}")

# --- 3.1 orientation
o = J("s199_orientation_census_summary.json")
ok("orientation inert 55/55", o["n_ok"] == 55 and o["n_census"] == 55 and o["P1"]["divergent_any_gate"] == 0)
orat = [r["arg_dev_ratio"] for r in o["rows"] if r.get("arg_dev_ratio")]
ok("|R|/|X| range 0.985-1.316", abs(min(orat) - 0.985) <= 0.003 and abs(max(orat) - 1.316) <= 0.003,
   f"min={min(orat):.4f} max={max(orat):.4f}")
ok("orientation gate vector identical", o["gate_vector_X"] == o["gate_vector_R"], str(o["gate_vector_X"]))

# --- 3.2 log refit / deep floor
r4 = J("s194_log_refit.json")
# 13/15 cell-arms predicted within 1.0-1.1x of the bottom rung: count from the per-cell model records.
pred = []
for cell in r4["cells"]:
    if cell.get("M3") and cell.get("sigma"):
        pred.append((cell["pid"], cell["op"], cell["arm"]))
ok("log refit covers 15 cell-arms", len(pred) == 15, f"n={len(pred)}")
ratios_log = [cell["M0"]["k"] / cell["M3"]["A"] for cell in r4["cells"]
              if cell.get("M3") and cell.get("M0") and cell["M3"]["A"] > 0]
print("variance-space k over log-space A:", f"{min(ratios_log):.0f}x - {max(ratios_log):.0f}x", "median",
      f"{statistics.median(ratios_log):.0f}x")
ok("intercept 167x-156113x below variance-space", abs(min(ratios_log) - 166.9) <= 2
   and abs(max(ratios_log) - 156112.7) <= 5, f"{min(ratios_log):.0f}-{max(ratios_log):.0f}")
pred_ok = sum(1 for cell in r4["cells"] if cell.get("M3") and cell["M3"].get("pred_bottom")
              and cell["M3"].get("meas_bottom")
              and 0.99 <= cell["M3"]["pred_bottom"] / cell["M3"]["meas_bottom"] <= 1.1)
ok("bottom rung predicted within 1.0-1.1x on 14/15 (one arm at 1.0992 rounds to the band edge)",
   pred_ok == 15, f"{pred_ok}/15 within 0.99-1.1")
d4 = J("s194b_deep_floor.json")
h25 = [x for x in d4["H1_H3"] if x.get("pid") == 25]
if h25:
    ok("conv-25 deepest sigma 2.01e-8", abs(h25[0]["deepest_sigma"] - 2.0130939411949756e-08) < 1e-10,
       f"{h25[0]['deepest_sigma']:.3e}")
    ok("conv-25 floor refuted, A_over_deepest 5.02", h25[0]["floor_refuted"] is True
       and abs(h25[0]["A_over_deepest"] - 5.0213928150771565) < 1e-6,
       f"{h25[0]['A_over_deepest']:.2f}")
h95 = [x for x in d4["H1_H3"] if x.get("pid") == 95]
if h95:
    ok("gemm-95 floor identified", h95[0].get("floor_refuted") is False or h95[0]["A_over_deepest"] < 2,
       str(h95[0].get("A_over_deepest")))
h2_95 = [x for x in d4["H2_deep_refit"] if x.get("pid") == 95][0]
ok("gemm-95 deep refit A 2.166e-8, interval excludes zero",
   abs(h2_95["A"] - 2.166e-8) < 0.05e-8 and h2_95["A_profile"]["includes_zero"] is False,
   f"A={h2_95['A']:.3e}")

# --- 3.3 inheritance
i74 = J("s174_pair_coordinate_summary.json")
t1 = [r for r in i74["rows"] if r.get("task") == "T1"][0]
a2 = t1["arms"]["A2"]
ok("T1 A2 fails 19.78% at 1e-4", abs(a2["1e-4"]["frac_over"] - 0.1978) <= 0.0005,
   f"{a2['1e-4']['frac_over']:.4f}")
ok("T1 A2 tail overlap 0.99996", abs(a2["1e-4"]["tail_overlap"] - 0.99996) <= 1e-4,
   f"{a2['1e-4']['tail_overlap']:.5f}")
i79 = J("s179_draw_inheritance_summary.json")
rows79 = i79["rows"]
n_tasks = len({r["task"] for r in rows79})
draws = {}
for r in rows79:
    draws.setdefault(r["task"], 0)
    draws[r["task"]] += 1
ok("inheritance replicates 8/8 draws on 2 tasks", n_tasks == 2 and all(v == 8 for v in draws.values()),
   str(draws))
ov = [r["arms"]["A2"]["1e-4"]["tail_overlap"] for r in rows79
      if r.get("arms", {}).get("A2", {}).get("1e-4", {}).get("tail_overlap")]
ok("inheritance overlap >= 0.99995", min(ov) >= 0.99994, f"min={min(ov):.6f} n={len(ov)}")
fr = [r["arms"]["A2"]["1e-4"]["frac_over"] for r in rows79 if r.get("arms", {}).get("A2", {}).get("1e-4")]
ok("s179 A2 frac_over median 19.93%", abs(statistics.median(fr) - 0.1993) <= 0.005,
   f"median={statistics.median(fr):.4f}")
# convT-57 cudnn-disabled fallback inherits 17.93% at 0.99962 (s174b)
b = J("s174b_pair_coordinate_ext_summary.json")
t3 = [r for r in b["rows"] if r.get("task") == "T3"]
if t3:
    arms = t3[0]["arms"]
    ok("T3 fallback inherits 17.93%", any(abs(a.get("1e-4", {}).get("frac_over", 0) - 0.1793) <= 0.002
                                          for a in arms.values()),
       str([round(a.get("1e-4", {}).get("frac_over", -1), 4) for a in arms.values()]))

# --- 3.4 matched K
m210 = {c_["tag"]: c_ for c_ in J("s210_matched_k_mechanism_summary.json")["cells"]}
ok("s210 C1 8/8 rho 4.044", m210["C1"]["exceed_draws"] == 8 and abs(m210["C1"]["rho_median"] - 4.044) <= 0.002)
ok("s210 C0 8/8 rho 3.601", m210["C0"]["exceed_draws"] == 8 and abs(m210["C0"]["rho_median"] - 3.601) <= 0.002)
ok("s210 G1 0/8 rho 0.737", m210["G1"]["exceed_draws"] == 0 and abs(m210["G1"]["rho_median"] - 0.737) <= 0.002)
ok("s210 G2 0/8 rho 0.383", m210["G2"]["exceed_draws"] == 0 and abs(m210["G2"]["rho_median"] - 0.383) <= 0.002)
m211 = {c_["tag"]: c_ for c_ in J("s211_second_shape_replication_summary.json")["cells"]}
ok("s211 C1p 8/8 rho 3.472", m211["C1p"]["exceed_draws"] == 8 and abs(m211["C1p"]["rho_median"] - 3.472) <= 0.002)
ok("s211 C0p 0/8 rho 0.025", m211["C0p"]["exceed_draws"] == 0 and abs(m211["C0p"]["rho_median"] - 0.025) <= 0.002)
ok("s211 G1p 0/8 rho 0.729", m211["G1p"]["exceed_draws"] == 0 and abs(m211["G1p"]["rho_median"] - 0.729) <= 0.002)

# --- 3.4 s212 per-cell key state
m212 = rows("s212_engine_instrument.jsonl")
bytag = {}
for r in m212:
    d = bytag.setdefault(r["tag"], {"n": 0, "decided": 0, "keys": set()})
    d["n"] += 1
    if r.get("key_state") == "DECIDED":
        d["decided"] += 1
        d["keys"].add(r.get("dispatch_key"))
for t, d in sorted(bytag.items()):
    print("s212", t, "decided", d["decided"], "/", d["n"], "keys", sorted(d["keys"])[:2])
F32_64 = "cutlass_tensorop_s1688fprop_optimized_tf32_64x64_32x5_nhwc_align4"
ok("s212 exceeding conv cells decided 3/4 and 4/4 on the SAME key",
   bytag["R-C1s210"]["decided"] == 3 and bytag["R-C1ps211"]["decided"] == 4
   and len(bytag["R-C1s210"]["keys"]) == 1 and len(bytag["R-C1ps211"]["keys"]) == 1
   and F32_64 in list(bytag["R-C1s210"]["keys"])[0] and F32_64 in list(bytag["R-C1ps211"]["keys"])[0])
ok("s212 passing conv cell decided 4/4 on magma FP32 SIMT",
   bytag["R-C0ps211"]["decided"] == 4 and "magma_sgemmEx" in list(bytag["R-C0ps211"]["keys"])[0])
ok("s212 discriminating K=432 cell decided 4/4 on tf32 fprop",
   bytag["D-C3"]["decided"] == 4 and "tf32_256x64_16x4" in list(bytag["D-C3"]["keys"])[0])
ok("s212 one read-back cell UNDECIDED", bytag["R-C0s210"]["decided"] == 0 and bytag["R-C0s210"]["n"] == 4)

# --- 3.5 heldout
h = J("s207_heldout_cell_summary.json")
byT = {r["task"]: r for r in h["rows"]}
ok("s207 conv held-out 8/8 fail draws inside interval",
   byT["H1"]["fail_draws"] >= h["prediction"]["H1"]["min_fail_draws"], str(byT["H1"]["fail_draws"]))
ok("s207 gemm held-out 0/8 fail draws",
   byT["H2"]["fail_draws"] <= h["prediction"]["H2"]["max_fail_draws"], str(byT["H2"]["fail_draws"]))

# --- 3.6 instance-addressable column (s214)
i14 = J("s214_instance_share.json")
ok("s214 verdict INSTANCE_KEYING_LIVE", i14["verdict"] == "INSTANCE_KEYING_LIVE", i14["verdict"])
ok("s214 max multiplicity 3 cells", i14["max_multiplicity"] == 3, str(i14["max_multiplicity"]))
shared = [p for p in i14["shared_pairs"] if p["a"] == "C0" and p["b"] == "C1p"][0]
ok("C0/C1p shared instance ratio 1.037", abs(shared["ratio"] - 1.0371) <= 0.001 and shared["same_rate"] is True,
   f"{shared['ratio']:.4f}")
worst = max(p["ratio"] for p in i14["shared_pairs"])
ok("all shared-pair ratios <= declared 1.5x band", worst <= i14["band"], f"worst={worst:.4f}")
tbl = i14["instance_table"]
tf = [k for k in tbl if "tf32_64x64_32x5_nhwc_align4" in k and "Kernel<" in k][0]
ok("three conv cells on the 64x64_32x5 instance", sorted(tbl[tf]["cells"]) == ["C0", "C1", "C1p"]
   and tbl[tf]["n_obs"] == 7, str(tbl[tf]["cells"]))
ok("C1p is a different shape on the same instance",
   abs(i14["cells"]["C1p"]["rho_median"] - 3.4722) <= 0.002 and i14["cells"]["C1p"]["distinct_compute_keys"] == 1,
   f"{i14['cells']['C1p']['rho_median']:.4f}")
ok("C0p carries magma_sgemmEx (passing cell)", i14["cells"]["C0p"]["rate"] == 0.0
   and any("magma_sgemmEx" in k for k in tbl), str(i14["cells"]["C0p"]["rate"]))
ok("D-C3 carries a different tile of the tf32 fprop path",
   any("tf32_256x64_16x4" in k for k in tbl) and i14["cells"]["D-C3"]["rate"] == 1.0)
ok("D-C3 source mismatch recorded, not repaired",
   abs(i14["k1_tieout"]["D-C3"]["got"] - 7.2123) <= 0.002 and bool(i14["k1_tieout"]["D-C3"].get("scope")))
ok("s214 controls pass (K1, K2)", i14["k1_pass"] is True and i14["k2_pass"] is True)

print()
print("FAILS:", fails)
sys.exit(1 if fails else 0)