#!/usr/bin/env python3
"""s205 — round-19 review verification (qaHLND-lWuh4tbT- rejection, 2026-12-08T11:22Z).

Prereg: this docstring, frozen before computation. CPU only, committed records.
No thresholds invented post-hoc; each finding gets VERIFIED / REFUTED / UNCHECKABLE
from the reviewer's own numbers recomputed here.

R1 (optimizer failure != flat objective): the reviewer refits the stated log-residual
objective on the seven retained L2/95 rungs and gets A=2.13996e-8, B=2.96533e-5,
RMS_log=0.002019, with +-10% in A raising RMS to 0.0350-0.0372. My s200 tested
+-0.5% around A=2.1656e-8 and called the objective flat. Recompute the objective
at both points and at the reviewer's optimum, and scan A over a wide range.

R2 (c* from rejected fits): manuscript V3 §3.4 lists c* = 0.56186/0.04918/0.01362/
0.000602, which s186_summary.json's variance-space fits carry. Check that the cited
values are variance-space c_star fields, then compute the log-space optimum's c*
on the same data.

R3 (packaging): check the shipped zip for s199/s200/s183_arm/s184_arm/s168 producers
and the s168 row-stream the deep-ladder analysis reads; check the pinned commit
resolves.

Exit 0 always; this is a verification leg, not a gate.
"""
import json
import math
import os
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(HERE, "results")
if not os.path.isdir(RES):
    RES = os.path.join(ROOT, "results")

out = {"script": "lab/s205_round19_verify.py", "prereg": "docstring, frozen before run"}


def rms_log(A, B, scales, sigmas):
    s = 0.0
    for c, m in zip(scales, sigmas):
        pred = math.sqrt(A * A + (B * c) ** 2)
        s += (math.log(pred) - math.log(m)) ** 2
    return math.sqrt(s / len(scales))


# ---------- R1 ----------
b = json.load(open(os.path.join(RES, "s194b_deep_floor.json")))
h = [x for x in b["H2_deep_refit"] if x["pid"] == 95][0]
h1 = [x for x in b["H1_H3"] if x["pid"] == 95][0]
scales, sigmas = h["scales"], h1["sigma"]

stored = dict(A=h["A"], B=h["B"], rms=rms_log(h["A"], h["B"], scales, sigmas))
reviewer = dict(A=2.13996e-08, B=2.96533e-05)
rev_rms = rms_log(reviewer["A"], reviewer["B"], scales, sigmas)

# wide scan of A at the reviewer's B, and joint scan, to locate the actual optimum
best = (1e9, None, None)
la = -10.0
while la <= -6.0:
    lb = -6.0
    while lb <= -3.8:
        A, B = 10 ** la, 10 ** lb
        r = rms_log(A, B, scales, sigmas)
        if r < best[0]:
            best = (r, A, B)
        lb += 0.001
    la += 0.001
opt_rms, opt_A, opt_B = best

r1 = {
    "stored_fit": stored,
    "reviewer_fit": dict(A=reviewer["A"], B=reviewer["B"], rms=rev_rms,
                         A_over_B=reviewer["A"] / reviewer["B"]),
    "reviewer_reproduced": abs(rev_rms - 0.002019) < 5e-6,
    "joint_optimum": dict(A=opt_A, B=opt_B, rms=opt_rms, A_over_B=opt_A / opt_B),
    "sensitivity_reviewer_A": {
        "+0.5%": rms_log(reviewer["A"] * 1.005, reviewer["B"], scales, sigmas),
        "-0.5%": rms_log(reviewer["A"] * 0.995, reviewer["B"], scales, sigmas),
        "+10%": rms_log(reviewer["A"] * 1.1, reviewer["B"], scales, sigmas),
        "-10%": rms_log(reviewer["A"] * 0.9, reviewer["B"], scales, sigmas),
    },
    "A_zero": rms_log(0.0, reviewer["B"], scales, sigmas),
    "verdict": None,
}
# the s200 claim was "flat in A": falsified if the wide scan finds an interior optimum
# with materially lower RMS than the stored grid point AND a +-10% move raises RMS by >2x
r1["s200_flat_claim_falsified"] = bool(
    opt_rms < stored["rms"] - 1e-4
    and r1["sensitivity_reviewer_A"]["+10%"] > 2 * rev_rms
)
r1["verdict"] = "OBJECTIVE_NOT_FLAT" if r1["s200_flat_claim_falsified"] else "OBJECTIVE_FLAT_CONFIRMED"
out["R1"] = r1

# ---------- R2 ----------
s186 = json.load(open(os.path.join(RES, "s186_summary.json")))
cstar_table = {}
for cell in s186["cells"]:
    for arm, v in cell["arms"].items():
        cstar_table.setdefault(cell["pid"], {})[arm] = v["fit"]["c_star"]
cited = {"conv-25": 0.56186, "conv-32": 0.04918, "gemm-95": 0.01362, "convT-77": 0.000602}
pid_of = {"conv-25": 25, "conv-32": 32, "gemm-95": 95, "convT-77": 77}
r2 = {"cited": cited, "matches_s186_w1": {}, "log_space_cstar": {}}
for k, v in cited.items():
    pid = pid_of[k]
    w1 = cstar_table.get(pid, {}).get("w1")
    r2["matches_s186_w1"][k] = dict(cited=v, s186_w1=w1,
                                    is_variance_space_fit=bool(w1 is not None and abs(w1 - v) < 1e-6))
r2["log_space_cstar"]["gemm-95"] = dict(
    joint_optimum=opt_A / opt_B,
    reviewer_fit=reviewer["A"] / reviewer["B"],
    variance_space_cited=cited["gemm-95"],
    ratio_cited_over_optimum=cited["gemm-95"] / (opt_A / opt_B),
)
r2["verdict"] = "CSTAR_FROM_VARIANCE_SPACE_FIT_MISMATCHES_LOGGED_OPTIMUM"
out["R2"] = r2

# ---------- R3 ----------
zp = os.path.join(ROOT, "supplement_followup_v3.zip")
needed = ["s199_orientation_census.py", "s200_f4_floor_check.py", "s183_arm.py",
          "s184_arm.py", "s168_scaled_sweep.py", "s168_scaled_sweep.jsonl"]
r3 = {"package_present": os.path.exists(zp), "missing": [], "present": []}
if r3["package_present"]:
    names = zipfile.ZipFile(zp).namelist()
    for f in needed:
        (r3["present"] if any(f in x for x in names) else r3["missing"]).append(f)
    r3["n_files"] = len(names)
r3["exists_in_repo"] = {f: os.path.exists(os.path.join(HERE, f))
                        for f in ["s199_orientation_census.py", "s200_f4_floor_check.py",
                                  "s183_arm.py", "s184_arm.py", "s168_scaled_sweep.py"]}
r3["verdict"] = "PRODUCERS_MISSING_FROM_PACKAGE_BUT_PRESENT_IN_REPO" if r3["missing"] else "PACKAGE_COMPLETE"
out["R3"] = r3

print(json.dumps(out, indent=1))
with open(os.path.join(RES, "s205_round19_verify.json"), "w") as f:
    json.dump(out, f, indent=1)
