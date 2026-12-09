#!/usr/bin/env python3
"""s208c — within-cell dispatch decomposition, the question s208/s208b could not answer.

Prereg frozen here before the run. CPU only. Motivation: s208 gave CELL_DOMINATES, s208b found the
dispatch key is NOT nested (17/26 keys nested, 9 cross-cell) but its M4 singleton test was degenerate
(only 7 singleton rows, 6 groups => eta^2 meaningless) and returned UNDETERMINED. The real question is
within-cell: inside a cell that carries an effect (conv|TF32 23/26 exceed, gemm|TF32 1/46), does the
dispatch key separate the rows, or do exceeding and non-exceeding rows share the same realized kernel?

Predeclared measurements (declared before run):
 D1 per-cell verdict separation by key: for every recorded cell with >=2 rows and >=1 exceed and >=1
    non-exceed, report the exceed rate per dispatch key and the key that maximizes the verdict separation.
    Separation statistic = 2x2 exact Fisher one-sided p for the best 2-key split (best key vs rest),
    computed from counts only. Report per cell; no multiplicity correction, stated as exploratory.
 D2 the decisive within-cell ANOVA: restrict to cells with >=8 rows, and within each such cell decompose
    log10 rho by dispatch key. Report eta^2_within_cell and the number of keys with n>=2. A cell where the
    key explains >=0.5 of ITS OWN variance is dispatch-carried; <0.2 is not.
 D3 the same rows under the coarse engine-class key within family (family|prec): does the tile/algo
    distinction add anything over precision alone inside a cell? eta^2 for the family|prec key on the
    same restricted rows.
 D4 s207 consistency: the s207 gemm leg (L1 task 13) dispatched FP32 SIMT while the gemm|TF32 cell was
    predicted. Report, from the committed s105b rows, whether any gemm|TF32 row's realized kernel is
    FP32 (sgemm/simt) - if yes, the cell's engine label is a declared configuration, not a realized one.

Frozen verdict rules, in order (applied to D2 on cells with n>=8):
 WITHIN_DISPATCH if the row-weighted eta^2_within_cell >= 0.5 AND D4 shows >=1 engine-label/realized
    mismatch => the grammar must be restated on realized dispatch identity.
 WITHIN_SHAPE if the row-weighted eta^2_within_cell < 0.2 => dispatch identity does not separate rows
    inside a cell; the cell effect is a property of the family x engine configuration, and the s206 cell
    grammar stands as written.
 WITHIN_MIXED otherwise.

Output: results/s208c_within_cell.json. Exit 0 always.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
if not os.path.isdir(RES):
    RES = os.path.join(os.path.dirname(HERE), "results")

import s208_dispatch_key as S

recs = S.recs


def fisher_one_sided(a, b, c, d):
    """P(X >= a) for the 2x2 table [[a,b],[c,d]] under fixed margins (hypergeometric)."""
    n = a + b + c + d
    r1 = a + b
    c1 = a + c
    tot = 0.0
    for x in range(a, min(r1, c1) + 1):
        tot += math.comb(r1, x) * math.comb(n - r1, c1 - x) / math.comb(n, c1)
    return tot


cells = {}
for x in recs:
    cells.setdefault("|".join([x["op_class"], x["engine_class"]]), []).append(x)

d1 = {}
d2 = {}
w_num = 0.0
w_den = 0.0
for c, rs in cells.items():
    n_ex = sum(1 for x in rs if x["exceed"])
    n_ne = len(rs) - n_ex
    by_key = {}
    for x in rs:
        by_key.setdefault(x["key"], []).append(x)
    if len(rs) >= 2 and n_ex > 0 and n_ne > 0:
        best = None
        for k, g in by_key.items():
            ke = sum(1 for x in g if x["exceed"])
            kn = len(g) - ke
            a, b = ke, kn
            cc, dd = n_ex - ke, n_ne - kn
            p = fisher_one_sided(a, b, cc, dd) if a >= 0 else 1.0
            if best is None or p < best["p"]:
                best = dict(key=k, n=len(g), exceed=ke, rate=ke / len(g), p=p)
        d1[c] = dict(n=len(rs), exceed=n_ex, n_keys=len(by_key),
                     key_rates={k: dict(n=len(g), exceed=sum(1 for x in g if x["exceed"])) for k, g in by_key.items()},
                     best_split=best)
    if len(rs) >= 8:
        dec = S.decompose([x["log"] for x in rs], [x["key"] for x in rs], c + "_key_within")
        prec_key = ["|".join([S.family_of(x["pick"]), S.prec_of(x["pick"])]) for x in rs]
        dec_prec = S.decompose([x["log"] for x in rs], prec_key, c + "_family_prec_within")
        d2[c] = dict(n=len(rs), key_within=dec, family_prec_within=dec_prec)
        if dec.get("eta2") is not None:
            w_num += dec["eta2"] * dec["ss_tot"]
            w_den += dec["ss_tot"]
weighted_eta = (w_num / w_den) if w_den > 0 else None

# D4 engine-label vs realized mismatch inside the TF32 cells
d4 = {}
for c, rs in cells.items():
    if "TF32" not in c:
        continue
    mism = [dict(pid=x["pid"], level=x["level"], name=x["name"], pick=x["pick"][:90],
                 key=x["key"], exceed=x["exceed"])
            for x in rs if S.prec_of(x["pick"]) in ("fp32", "fp64") or "simt" in x["pick"].lower()]
    d4[c] = dict(n=len(rs), n_realized_not_tf32=len(mism), examples=mism[:6])

n_mismatch = sum(v["n_realized_not_tf32"] for v in d4.values())

if weighted_eta is not None and weighted_eta >= 0.5 and n_mismatch >= 1:
    verdict = "WITHIN_DISPATCH"
elif weighted_eta is not None and weighted_eta < 0.2:
    verdict = "WITHIN_SHAPE"
else:
    verdict = "WITHIN_MIXED"

out = dict(script="lab/s208c_within_cell.py", prereg="docstring, frozen before run",
           D1_verdict_separation=d1, D2_within_cell_anova=d2,
           D2_weighted_eta_within=weighted_eta, D3_note="family_prec_within reported per cell in D2",
           D4_label_realization=d4, D4_n_mismatch=n_mismatch, verdict=verdict)
print(json.dumps(out, indent=1)[:12000])
with open(os.path.join(RES, "s208c_within_cell.json"), "w") as f:
    json.dump(out, f, indent=1)
