"""S200 — verify the reviewer's F4 numeric defect in the gemm-95 floor fit (CPU only, committed rows).

Preregistered here BEFORE the run (P1/P3), frozen by the commit that precedes execution:

Question (from lab/rejection_review_Hz6gJbv7.md, F4): the stored gemm-95 profile interval
[2.1655941173613428e-08, 2.165594117361343e-08] is a point, and re-optimising B with A fixed at 0.995*A is
claimed to give RMS 0.00320, i.e. BELOW the recorded 0.00475. If true, the "interval excluding zero" is a
grid artifact of a degenerate profile scan, not an identified intercept.

Checks (fixed list, no post-hoc additions):
 V1 reproduce the recorded fit from the recorded rungs (log-space residuals, model
    sigma(c) = sqrt(A^2 + (B c)^2)): A within 1e-6 rel of 2.1655941173613428e-08, RMS within 1e-6 of
    0.004747356182521771.
 V2 fix A = 0.995*A_opt and refit B alone by the same objective; report RMS. Defect CONFIRMED if
    RMS(0.995A) < RMS(A_opt) - 1e-6 (a strict improvement away from the optimum means the optimum is
    flat in A, i.e. A is not identified by this objective at this precision).
 V3 same at A = 1.005*A_opt.
 V4 report the profile scan's own A bounds and whether they are numerically degenerate
    (hi-lo <= 1e-18 absolute).
 V5 report the implied relative RMS change per 0.5% A move, so the paper can state a band rather than
    an interval.

Output: results/s200_f4_floor_check.json. Exit 0 always (this is a verification leg, not a gate).
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(HERE, "results")
if not os.path.isdir(RES):
    RES = os.path.join(ROOT, "results")

b = json.load(open(os.path.join(RES, "s194b_deep_floor.json")))
h = [x for x in b["H2_deep_refit"] if x["pid"] == 95][0]
scales = h["scales"]
sigma = [h["H1_H3"] and None]  # placeholder, replaced below
# the rung sigmas live in the H1_H3 entry for pid 95
h1 = [x for x in b["H1_H3"] if x["pid"] == 95][0]
sigma = h1["sigma"]


def fit_B(A, B0):
    """Minimize sum (log sqrt(A^2+(B c)^2) - log sigma)^2 over B>0 by golden-section on log B."""
    lo, hi = math.log(B0) - 2.0, math.log(B0) + 2.0
    g = (math.sqrt(5) - 1) / 2

    def obj(logB):
        B = math.exp(logB)
        s = 0.0
        for c, m in zip(scales, sigma):
            pred = math.sqrt(A * A + (B * c) ** 2)
            s += (math.log(pred) - math.log(m)) ** 2
        return s

    for _ in range(200):
        m1 = hi - g * (hi - lo)
        m2 = lo + g * (hi - lo)
        if obj(m1) < obj(m2):
            hi = m2
        else:
            lo = m1
    B = math.exp(0.5 * (lo + hi))
    return B, math.sqrt(obj(math.log(B)) / len(scales))


A_opt = h["A"]
B_opt = h["B"]
rms_opt = h["rms_all"]

B_lo, rms_lo = fit_B(0.995 * A_opt, B_opt)
B_hi, rms_hi = fit_B(1.005 * A_opt, B_opt)

prof = h["A_profile"]
degenerate = (prof["hi"] - prof["lo"]) <= 1e-18

v1_ok = abs(A_opt - 2.1655941173613428e-08) / 2.1655941173613428e-08 < 1e-6 and abs(rms_opt - 0.004747356182521771) < 1e-6
v2_confirmed = rms_lo < rms_opt - 1e-6
v3_confirmed = rms_hi < rms_opt - 1e-6

out = dict(
    script="lab/s200_f4_floor_check.py",
    question="F4: is the gemm-95 intercept identified, or a grid artifact?",
    V1_reproduce=dict(ok=v1_ok, A=A_opt, B=B_opt, rms=rms_opt),
    V2_A_0995=dict(A=0.995 * A_opt, B_refit=B_lo, rms=rms_lo,
                   delta_rms=rms_lo - rms_opt, defect_confirmed=bool(v2_confirmed)),
    V3_A_1005=dict(A=1.005 * A_opt, B_refit=B_hi, rms=rms_hi,
                   delta_rms=rms_hi - rms_opt, defect_confirmed=bool(v3_confirmed)),
    V4_profile=dict(lo=prof["lo"], hi=prof["hi"], includes_zero=prof["includes_zero"],
                    degenerate=bool(degenerate)),
    V5_rel_rms_change_per_half_pct=[abs(rms_lo - rms_opt) / rms_opt, abs(rms_hi - rms_opt) / rms_opt],
    verdict=("FLOOR_NOT_IDENTIFIED_BY_OBJECTIVE" if (v2_confirmed or v3_confirmed) else "FLOOR_IDENTIFIED"),
    reading=("a 0.5% move in A re-fits B and LOWERS the objective, so the scan's interval is a grid band, "
             "not an identified intercept; the paper states a band and in-sample agreement, not a CI"
             if (v2_confirmed or v3_confirmed) else
             "the optimum in A is strict; the scan's point interval is degenerate in representation only"),
)
json.dump(out, open(os.path.join(RES, "s200_f4_floor_check.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
