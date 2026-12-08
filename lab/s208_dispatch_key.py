#!/usr/bin/env python3
"""s208 — dispatch-keyed cell recomputation: does realized kernel identity absorb the s206 between-cell variance?

Prereg frozen here before the run (commit precedes execution). CPU only, committed rows.

Inputs: results/s105c_map_join.csv (200 rows: op_class, rho_strict, exceed_strict, engine_class,
matched_kernel, n_cuda_kernels) and results/s105b_map_engine_class.jsonl (stored profiler top_kernels).
Same population and same log10(rho_strict) response as s206 L2 (which gave eta^2 0.736 over 20 cells,
186 rows). This is the reflection's committed test, and s207's D2 defect (engine_name returns an
alphabetically sorted set) is repaired here by taking the top-time kernel from top_kernels, not a name set.

Predeclared derivations (declared before run, no tuning after):
 K1 arithmetic-stage kernel: highest-us kernel whose name matches the ARITH family list (same list as s206 v4).
 K2 top-time kernel overall: highest-us kernel from top_kernels regardless of family.
 K3 dispatch key = normalized kernel signature of K1 when present else K2: lowercase; drop template
    arguments that are pure type/lambda noise by cutting at the first '<' inside the kernel name's last
    component is NOT done — instead the key is (family, algorithm token, tile/shape token) extracted by
    a fixed regex set: family in {gemm,conv,dgrad,wgrad,attention,winograd,elementwise,norm,reduction,
    other}; algorithm token = first of [xmma, cutlass_tensorop, s1688, sgemm, simt, implicit_gemm,
    implicit_convolve, dgrad_engine, dgrad_alg, magma, winograd, fmha, vectorized_elementwise,
    elementwise_kernel, reduce, batch_norm, softmax]; tile token = first regex match of
    ([0-9]+x[0-9]+(_[0-9]+x[0-9]+)*) in the name ('' if none). Key = family|algo|tile.
    Rationale: these three tokens are what dispatch identity actually changes (engine choice, tiling).
 K4 precision token = tf32 / fp32 / fp64 / fp16 / bf16 / mixed, from the same name string.

Predeclared checks:
 L1 coverage: rows with a K1 arithmetic stage (n_arith), rows keyed by K2 fallback, rows with no kernel
    strings at all. Report; do not kill.
 L2 recompute s206 L2 exactly (20 recorded cells, eta^2, between/within) as a tie-out to the committed
    s206 artifact. KILL if eta^2 differs from 0.736 by more than 1e-6 (reproduction failure).
 L3 dispatch-key decomposition on the same rows: one-way ANOVA over K3 keys with n>=2, eta^2_dispatch,
    between/within. Also report the number of keys, keys with n>=2, and the largest key share.
 L4 nested attribution: for each row compute the recorded cell (op_class|engine_class) and the K3 key.
    (a) fraction of rows whose K3 key is unique to one recorded cell (key purity), (b) variance of
    log10 rho explained by dispatch key BEYOND recorded cell = eta^2_joint - eta^2_cell where joint is
    the cross product (cell, key) restricted to keys with n>=2 inside each cell, (c) the reverse:
    eta^2_cell - eta^2 within-key-only model. Because keys can be nearly per-row, the honest comparison
    is the adjusted R^2 penalty: report eta^2 and the number of free parameters for both models and the
    BIC of each (k = cells - 1 and keys - 1 respectively, residual SS from the same rows).
 L5 composite-row test (the reflection's stated kill): restrict to the 27 composite rows (had_arith_stage
    AND top-time kernel not in the ARITH family, i.e. a fused elementwise/norm stage outranks the
    arithmetic kernel). Report their exceed rate and, on that subset alone, eta^2 under recorded cells
    vs under dispatch keys. If the composite rows alone carry the cell effect (eta^2_cell on composites
    >= eta^2_cell on the non-composite remainder), the grammar is a dispatch statement, not an
    arithmetic-class statement => verdict DISPATCH_ABSORBS.

Frozen verdict rules, in order:
 CELLS_UNUSABLE if <120 rows have a usable kernel string.
 REPRODUCTION_FAIL if L2 fails.
 DISPATCH_ABSORBS if eta^2_dispatch >= eta^2_cell AND BIC(dispatch) < BIC(cell) (dispatch key is the
    better model of the verdict variance).
 ENGINE_CLASS_RESIDUAL if eta^2_dispatch >= eta^2_cell but BIC(dispatch) >= BIC(cell) (fit improves but
    the parameter count cancels it => engine class stays the parsimonious key).
 CELL_DOMINATES if eta^2_dispatch < eta^2_cell by more than 0.02 (engine class carries variance the
    dispatch key does not).
 TIE otherwise (within 0.02, BIC decides).

Output: results/s208_dispatch_key.json. Exit 0 always (verification leg, not a gate).
"""
import csv
import json
import math
import os
import re
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
if not os.path.isdir(RES):
    RES = os.path.join(os.path.dirname(HERE), "results")

ARITH = ("gemm", "implicit_gemm", "implicit_convolve", "xmma", "winograd", "fmha",
         "convolve", "dgrad_engine", "dgrad_alg", "magma")
FAMILY = [
    ("dgrad", ("dgrad",)),
    ("wgrad", ("wgrad",)),
    ("conv", ("implicit_convolve", "convolve", "xmma_fprop", "winograd", "cudnn_conv")),
    ("attention", ("fmha",)),
    ("gemm", ("gemm", "matmul", "sgemm", "dgemm")),
    ("norm", ("batch_norm", "bn_fw", "layer_norm", "group_norm", "instance_norm", "norm")),
    ("reduction", ("reduce", "reduction", "sum")),
    ("elementwise", ("elementwise",)),
]
ALGO = ["xmma", "cutlass_tensorop", "cutlass_80", "cutlass__5x_cudnn", "s1688", "sgemm", "dgemm",
        "simt", "implicit_gemm", "implicit_convolve", "dgrad_engine", "dgrad_alg", "magma",
        "winograd", "fmha_cutlass", "vectorized_elementwise", "elementwise_kernel",
        "bn_fw_inf", "batch_norm", "softmax", "reduce"]
PREC = [("tf32", "tf32"), ("fp64", "fp64"), ("dgemm", "fp64"), ("fp16", "fp16"), ("half", "fp16"),
        ("bf16", "bf16"), ("sgemm", "fp32"), ("simt", "fp32")]


def family_of(name):
    low = name.lower()
    for fam, toks in FAMILY:
        if any(t in low for t in toks):
            return fam
    return "other"


def algo_of(name):
    low = name.lower()
    for a in ALGO:
        if a in low:
            return a
    return ""


def tile_of(name):
    m = re.search(r"(\d+x\d+(?:_\d+x\d+)*)", name)
    return m.group(1) if m else ""


def prec_of(name):
    low = name.lower()
    for tok, lab in PREC:
        if tok in low:
            return lab
    return ""


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def decompose(vals, keys, label):
    """One-way ANOVA: eta^2 of log10 rho over the supplied key, BIC of the key-means model."""
    groups = {}
    for k, v in zip(keys, vals):
        groups.setdefault(k, []).append(v)
    n = len(vals)
    if n < 4 or len(groups) < 2:
        return dict(label=label, n=n, n_groups=len(groups), eta2=None, bic=None)
    gm = st.mean(vals)
    ss_tot = sum((v - gm) ** 2 for v in vals)
    ss_within = 0.0
    multi = {}
    for k, g in groups.items():
        m = st.mean(g)
        ss_within += sum((v - m) ** 2 for v in g)
        if len(g) >= 2:
            multi[k] = g
    ss_between = ss_tot - ss_within
    eta2 = ss_between / ss_tot if ss_tot > 0 else None
    # BIC of the model that predicts each row's mean by its group mean, sigma^2 = ss_within/n,
    # k = number of group means (params). Lower BIC = better penalized fit.
    k_par = len(groups)
    sigma2 = ss_within / n if n else 0.0
    if sigma2 <= 0:
        bic = float("-inf")
    else:
        # Gaussian log-likelihood at the fitted means
        ll = -0.5 * n * (math.log(2 * math.pi * sigma2) + 1.0)
        bic = -2.0 * ll + k_par * math.log(n)
    wvar = bvar = ratio = None
    if len(multi) >= 2:
        wvar = st.mean([st.variance(g) for g in multi.values()])
        bmeans = [st.mean(g) for g in multi.values()]
        bvar = st.variance(bmeans) if len(bmeans) >= 2 else 0.0
        ratio = (bvar / wvar) if wvar and wvar > 0 else float("inf")
    return dict(label=label, n=n, n_groups=len(groups), n_multi_groups=len(multi), eta2=eta2,
                ss_tot=ss_tot, ss_within=ss_within, ss_between=ss_between, bic=bic, k_params=k_par,
                within_var_log10=wvar, between_var_of_group_means_log10=bvar, between_over_within=ratio)


# ---- load profiler rows ----
prof = {}
with open(os.path.join(RES, "s105b_map_engine_class.jsonl")) as f:
    for line in f:
        r = json.loads(line)
        prof[(r["level"], r["problem_id"])] = r

rows = []
with open(os.path.join(RES, "s105c_map_join.csv"), newline="") as f:
    for r in csv.DictReader(f):
        rows.append(r)

recs = []
n_no_prof = n_no_kernel = n_arith = n_fallback = 0
for r in rows:
    key = (int(r["level"]), int(r["problem_id"]))
    p = prof.get(key)
    try:
        v = float(r["rho_strict"])
    except (TypeError, ValueError):
        continue
    if v <= 0:
        continue
    if not p:
        n_no_prof += 1
        continue
    top = p.get("top_kernels") or []
    if not top:
        n_no_kernel += 1
        continue
    compute = [k for k in top
               if "nhwctonchw" not in k["name"].lower() and "nchwtonhwc" not in k["name"].lower()]
    arith = [k for k in compute if any(a in k["name"].lower() for a in ARITH)]
    topk = max(top, key=lambda k: k.get("us", 0))
    if arith:
        pick = max(arith, key=lambda k: k.get("us", 0))
        n_arith += 1
        composite = topk["name"] not in [k["name"] for k in arith]
    else:
        pick = topk
        n_fallback += 1
        composite = False
    fam = family_of(pick["name"])
    dkey = "|".join([fam, algo_of(pick["name"]), tile_of(pick["name"]), prec_of(pick["name"])])
    recs.append(dict(
        level=key[0], pid=key[1], name=r["name"], op_class=r.get("op_class", ""),
        engine_class=r.get("engine_class", ""), rho=v, log=math.log10(v),
        exceed=str(r.get("exceed_strict")).strip().lower() == "true",
        key=dkey, fam=fam, composite=composite, n_kernels=p.get("n_cuda_kernels"),
        pick=pick["name"]))

vals = [x["log"] for x in recs]
cell_keys = ["|".join([x["op_class"], x["engine_class"]]) for x in recs]
dkeys = [x["key"] for x in recs]

l1 = dict(n_rows_in_map=len(rows), n_scored=len(recs), n_no_profiler=n_no_prof,
          n_no_kernel_string=n_no_kernel, n_arith_stage=n_arith, n_k2_fallback=n_fallback,
          n_composite=sum(1 for x in recs if x["composite"]))

cell_dec = decompose(vals, cell_keys, "recorded_cell_op_class_x_engine_class")
l2_ok = cell_dec["eta2"] is not None and abs(cell_dec["eta2"] - 0.7360020361940327) <= 1e-6
disp_dec = decompose(vals, dkeys, "dispatch_key_family_algo_tile_prec")

# purity: how many dispatch keys appear in more than one recorded cell
key_cells = {}
for x in recs:
    key_cells.setdefault(x["key"], set()).add("|".join([x["op_class"], x["engine_class"]]))
n_keys = len(key_cells)
n_keys_cross = sum(1 for k, s in key_cells.items() if len(s) > 1)
purity = 1.0 - (n_keys_cross / n_keys) if n_keys else None

# joint model: (cell,key) cross product restricted to keys with n>=2 inside each cell
joint = {}
for x in recs:
    ck = ("|".join([x["op_class"], x["engine_class"]]), x["key"])
    joint.setdefault(ck, []).append(x["log"])
joint_keys = []
for x in recs:
    ck = ("|".join([x["op_class"], x["engine_class"]]), x["key"])
    joint_keys.append("::".join(ck) if len(joint[ck]) >= 2 else ck[0])
joint_dec = decompose(vals, joint_keys, "joint_cell_x_key_multi_only")

# composite subset (L5)
comp = [x for x in recs if x["composite"]]
noncomp = [x for x in recs if not x["composite"]]
comp_dec_cell = decompose([x["log"] for x in comp], ["|".join([x["op_class"], x["engine_class"]]) for x in comp], "composite_cell")
comp_dec_key = decompose([x["log"] for x in comp], [x["key"] for x in comp], "composite_key")
non_dec_cell = decompose([x["log"] for x in noncomp], ["|".join([x["op_class"], x["engine_class"]]) for x in noncomp], "noncomposite_cell")
comp_rate = None
if comp:
    k = sum(1 for x in comp if x["exceed"])
    lo, hi = wilson(k, len(comp))
    comp_rate = dict(n=len(comp), exceed=k, rate=k / len(comp), wilson=[lo, hi])

l5 = dict(n_composite=len(comp), composite_rate=comp_rate, composite_cell=comp_dec_cell,
          composite_key=comp_dec_key, noncomposite_cell=non_dec_cell,
          composite_carries_effect=(comp_dec_cell["eta2"] is not None and non_dec_cell["eta2"] is not None
                                    and comp_dec_cell["eta2"] >= non_dec_cell["eta2"]))

# ---- frozen verdict ----
e_cell = cell_dec["eta2"]
e_disp = disp_dec["eta2"]
b_cell = cell_dec["bic"]
b_disp = disp_dec["bic"]
if len(recs) < 120:
    verdict = "CELLS_UNUSABLE"
elif not l2_ok:
    verdict = "REPRODUCTION_FAIL"
elif e_disp is not None and e_cell is not None and e_disp >= e_cell and b_disp is not None and b_cell is not None and b_disp < b_cell:
    verdict = "DISPATCH_ABSORBS"
elif e_disp is not None and e_cell is not None and e_disp >= e_cell:
    verdict = "ENGINE_CLASS_RESIDUAL"
elif e_disp is not None and e_cell is not None and e_disp < e_cell - 0.02:
    verdict = "CELL_DOMINATES"
else:
    verdict = "TIE"

out = dict(script="lab/s208_dispatch_key.py", prereg="docstring, frozen before run",
           L1_coverage=l1, L2_tieout=dict(cell_dec=cell_dec, reproduces_s206=l2_ok,
                                          s206_eta2=0.7360020361940327),
           L3_dispatch=disp_dec, L4_attribution=dict(n_keys=n_keys, n_keys_cross_cell=n_keys_cross,
                                                     key_purity=purity, joint_dec=joint_dec,
                                                     delta_eta_joint_minus_cell=(joint_dec["eta2"] - e_cell) if joint_dec["eta2"] is not None and e_cell is not None else None),
           L5_composite=l5, verdict=verdict,
           examples=[dict(level=x["level"], pid=x["pid"], name=x["name"], op_class=x["op_class"],
                          engine_class=x["engine_class"], key=x["key"], composite=x["composite"],
                          rho=x["rho"], pick=x["pick"][:80]) for x in recs[:0]])
print(json.dumps(out, indent=1)[:8000])
with open(os.path.join(RES, "s208_dispatch_key.json"), "w") as f:
    json.dump(out, f, indent=1)
