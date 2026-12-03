#!/usr/bin/env python
"""s148 — type-aware audit of the reference engine-class labels (round-22 review finding 3).

PREREG frozen here BEFORE the artifact is written (P3: script committed first).

Review finding 3: the shipped classifier is a regex over profiler kernel names. `dgrad` matches
the FP64 pattern, so conv_transpose forward rows running cuDNN float dgrad engines are labelled
FP64 (L1/72, L1/75, L1/77, L1/78, L2/50, L2/58, L2/60, L2/72, L2/89, L2/96); and an elementwise
kernel whose enclosing lambda signature takes a `double` scalar (L1/96, L1/34) is labelled FP64.
A kernel name is an observation; the arithmetic class assigned by regex is an inference and
needs type-aware evidence.

Fixed definitions (written before the run):
- EVIDENCE SOURCE: the recorded kernel name strings only (s105b_map_engine_class.jsonl top_kernels,
  s135_reference_cards_v2 label_B + basis, s141_blind_profile compute_name). No new GPU run.
- ARITHMETIC TYPE is read from the compute kernel's own template parameters: the leading dtype
  token `<float` / `<double` / `__half` / `__nv_bfloat16`, or an explicit `tf32`/`f16`/`bf16`
  token, or a gemm-family prefix (sgemm/hgemm/dgemm, s1688/h1688/d1688, fprop/dgrad/wgrad with a
  dtype token). A dtype token that appears only inside a lambda/scalar parameter list of a
  pointwise kernel is NOT evidence of tensor arithmetic.
- ENGINE IDENTITY requires a compute kernel: a name matching a gemm/conv/tensorop family after
  excluding layout/pointwise/reduction helper families. No compute kernel => NO_COMPUTE (not OTHER
  arithmetic, not FP64).
- LABELS: TF32_TENSOROP (tensorop/tf32/f16-1688 family with an explicit tensor-op token),
  FP32_SIMT (float sgemm/fprop/implicit_gemm/simt without tensor-op token), WINOGRAD (winograd
  token; arithmetic not type-settled -> WINOGRAD_MIXED unless a dtype token says otherwise),
  FP64 (double/dgemm/dconv-double tokens), OTHER_NONCOMPUTE (helper only, no compute engine),
  UNKNOWN (compute kernel present, dtype not readable).

Frozen tests:
T1 RELABEL CENSUS: per-row comparison of the shipped label vs the audited label on the 191 cards
   and the 200 s105b rows; count of changed labels by (from, to).
T2 REVIEW EXAMPLES: the three named rows (L1/72, L1/75, L1/96) must audit to a non-FP64 class;
   L1/96 must be OTHER_NONCOMPUTE.
T3 CENSUS RECOMPUTE: the completed census (s141: 112/81/31, accuracy 0.8272, 158/191) recomputed
   under audited labels, with the same definitions otherwise.
T4 TF32-VS-REST HEADLINE: of the 83 strict-gate exceedances, the count whose audited label is
   TF32_TENSOROP; and the count of the 105 shipped-TF32 rows that stay TF32 under audit.
Frozen branch (evaluated after T1-T4):
- CLASSIFIER_AUDIT_PARTIAL if the TF32 count survives within 5 rows of 105 but the FP64 count falls;
- CLASSIFIER_AUDIT_BROKEN if the audited TF32 count differs by more than 10 rows (the binary
  TF32-vs-rest count then has to be re-derived before any class statement returns);
- CLASSIFIER_AUDIT_CONFIRMED if fewer than 5 labels change.

Outputs: lab/results/s148_label_audit.json (summary + per-row relabels), lab/results/s148_relabel.jsonl.
CPU only. No GPU, no service touched.
"""
import json
import os
import re
import collections

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
if not os.path.isdir(RES):
    RES = os.path.join(os.path.dirname(HERE), "results")
OUT = os.path.join(RES, "s148_label_audit.json")
OUTL = os.path.join(RES, "s148_relabel.jsonl")

HELPER = re.compile(
    r"elementwise_kernel|vectorized_elementwise|reduce_kernel|reduce_kernel_|Memset|Memcpy|"
    r"nhwcToNchw|nchwToNhwc|scaleTensor|setTensor|catArrayBatchedCopy|copy_|Sort|unique|thrust|"
    r"fill_|zeros|ones|Lookup|embedding|take|scatter|gather|upsample|grid_sampler|"
    r"batch_norm|group_norm|layer_norm|softmax|SoftMax|LayerNorm|BatchNorm|"
    r"cunn_SpatialSoftMax|indexSelect|indexPut|permute|transpose|view|Resize|"
    r"add_kernel|mul_kernel|div_kernel|sub_kernel|pow|clamp|relu|sigmoid|tanh|exp|log|"
    r"binary|unary|CUDAFunctor|reduce_kernel", re.I)

COMPUTE = re.compile(
    r"tf32|tensorop|1688|16816|h1688|s1688|d1688|sgemm|dgemm|hgemm|fprop|dgrad|wgrad|"
    r"winograd|implicit_gemm|implicit_convolve|convolve|gemm|mma|fmha|cutlass", re.I)

# dtype evidence: leading template dtype token of the kernel itself
DTYPE_LEAD = re.compile(r"<[^<>]{0,40}?\b(float|double|__half|half|__nv_bfloat16|bfloat16)\b", re.I)
EXPLICIT_TF32 = re.compile(r"tf32", re.I)
EXPLICIT_HALF = re.compile(r"__half|h1688|h16816|\bhalf\b", re.I)
EXPLICIT_BF16 = re.compile(r"bfloat16|__nv_bfloat16", re.I)
WINOG = re.compile(r"winograd", re.I)
TENSOROP = re.compile(r"tensorop|1688|16816", re.I)


def audit_one(name):
    """Return (label, evidence) for a single kernel name."""
    if not name:
        return "UNKNOWN", "empty"
    is_helper = bool(HELPER.search(name))
    is_compute = bool(COMPUTE.search(name)) and not is_helper
    if not is_compute:
        return "OTHER_NONCOMPUTE", "no compute engine token after helper exclusion"
    if WINOG.search(name):
        return "WINOGRAD_MIXED", "winograd token; arithmetic not type-settled by name"
    if EXPLICIT_TF32.search(name):
        return "TF32_TENSOROP", "explicit tf32 token"
    if EXPLICIT_BF16.search(name):
        return "BF16", "explicit bf16 token"
    if EXPLICIT_HALF.search(name):
        return "FP16", "explicit half token"
    m = DTYPE_LEAD.search(name)
    dtype = (m.group(1).lower() if m else None)
    if dtype in ("double",):
        return "FP64", "template dtype double"
    if dtype in ("__half", "half"):
        return "FP16", "template dtype half"
    if dtype in ("__nv_bfloat16", "bfloat16"):
        return "BF16", "template dtype bfloat16"
    if dtype == "float":
        if TENSOROP.search(name):
            return "TF32_TENSOROP", "template dtype float + tensorop token (s1688 => tf32)"
        return "FP32_SIMT", "template dtype float, no tensorop token"
    # no readable leading dtype
    if re.search(r"dgemm|d1688|dconv|_d_", name, re.I):
        return "FP64", "gemm-family prefix d*"
    if TENSOROP.search(name):
        return "TF32_TENSOROP", "tensorop token without readable dtype (s1688 default)"
    return "UNKNOWN", "compute kernel present, dtype not readable"


def _open(path):
    """Open a plain or gzipped artifact; row-streams ship gzipped in the supplement package."""
    if os.path.exists(path):
        return open(path)
    if os.path.exists(path + ".gz"):
        import gzip as _gz
        return _gz.open(path + ".gz", "rt")
    raise FileNotFoundError(path)


def classify_row(row):
    """Audit a row by scanning its recorded kernels in recorded (time) order, taking the
    highest-share compute kernel. Returns label + evidence + kernel name."""
    kerns = row.get("top_kernels") or []
    kerns = sorted(kerns, key=lambda k: -(k.get("us") or 0.0))
    for k in kerns:
        lab, ev = audit_one(k.get("name"))
        if lab not in ("OTHER_NONCOMPUTE", "UNKNOWN"):
            return lab, ev, k.get("name"), (k.get("us") or 0.0)
    # no compute engine found
    return "OTHER_NONCOMPUTE", "no compute engine in recorded top kernels", (kerns[0]["name"] if kerns else ""), (kerns[0].get("us", 0.0) if kerns else 0.0)


def main():
    rows = [json.loads(l) for l in _open(os.path.join(RES, "s105b_map_engine_class.jsonl"))]
    cards = [json.loads(l) for l in _open(os.path.join(RES, "s135_reference_cards_v2.jsonl"))]
    blind = [json.loads(l) for l in _open(os.path.join(RES, "s141_blind_profile.jsonl"))]
    base = json.load(_open(os.path.join(RES, "s105_map_base_rate.json")))
    exceed = {(r["level"], r["problem_id"]) for r in base["rows"] if r.get("exceed_strict")}

    out = {"prereg": "s148 docstring, frozen before the artifact",
           "evidence": "recorded kernel names only; no GPU run",
           "T1_relabel": {}, "T2_review_examples": {}, "T3_census": {}, "T4_headline": {}}
    trans = collections.Counter()
    relabels = []
    shipped_vs_audit = {}
    for r in rows:
        ship = r["engine_class"]
        aud, ev, kname, us = classify_row(r)
        key = (r["level"], r["problem_id"])
        shipped_vs_audit[key] = (ship, aud)
        if ship != aud:
            trans[(ship, aud)] += 1
            relabels.append(dict(task="L%d/%d" % key, name=r["name"], op_class=r["op_class"],
                                 shipped=ship, audited=aud, evidence=ev,
                                 kernel=(kname or "")[:160]))
    out["T1_relabel"] = dict(n_rows=len(rows),
                             n_changed=sum(trans.values()),
                             transitions={"%s->%s" % k: v for k, v in sorted(trans.items())},
                             shipped_census=dict(collections.Counter(r["engine_class"] for r in rows)),
                             audited_census=dict(collections.Counter(v[1] for v in shipped_vs_audit.values())))

    for key, label in (((1, 72), "L1/72"), ((1, 75), "L1/75"), ((1, 96), "L1/96")):
        row = [r for r in rows if (r["level"], r["problem_id"]) == key]
        if not row:
            out["T2_review_examples"][label] = "absent"
            continue
        ship = row[0]["engine_class"]
        aud, ev, kname, us = classify_row(row[0])
        out["T2_review_examples"][label] = dict(shipped=ship, audited=aud, evidence=ev,
                                                pass_=aud != "FP64" if label != "L1/96" else aud == "OTHER_NONCOMPUTE",
                                                kernel=(kname or "")[:160])

    # T3: recompute the s141 census under audited labels.
    # Definitions carried over from s141: class field = profiler label_B; exceed = rho_ew(B)>1 at 1e-4.
    # Under audit, label = audited class of the card's recorded compute kernel; the blind-profile rows
    # (46) supply a measured compute_name where the card's top-1 was a helper.
    blind_by = {(b["level"], b["problem_id"]): b for b in blind}
    census = collections.Counter()
    tf32_over = tf32_all = 0
    over_all = 0
    rows_c3 = []
    card_audit = {}
    for c in cards:
        key = (c["task"]["level"], c["task"]["problem_id"])
        ship = c["reference"].get("label_B")
        # card-level audit: if blind profile measured a compute kernel, audit that name;
        # else use the s105b audited label for the same task
        aud = shipped_vs_audit.get(key, (ship, "UNKNOWN"))[1]
        if key in blind_by:
            bl = blind_by[key]
            aud2, ev2 = audit_one(bl.get("compute_name"))
            if aud2 not in ("OTHER_NONCOMPUTE", "UNKNOWN") or aud == "UNKNOWN":
                aud = aud2
        census[aud] += 1
        rho = (((c.get("deviation") or {}).get("gate_1e-4") or {}).get("B") or {}).get("rho_ew")
        strict = rho is not None and rho > 1.0
        if strict:
            over_all += 1
        if aud == "TF32_TENSOROP":
            tf32_all += 1
            if strict:
                tf32_over += 1
        rows_c3.append(dict(task="L%d/%d" % key, op=c["op_class"], shipped=ship, audited=aud,
                            rho=rho, strict=strict))
        card_audit[key] = aud
    agree = 0
    for r in rows_c3:
        pred = r["audited"] == "TF32_TENSOROP"
        if pred == bool(r["strict"]):
            agree += 1
    out["T3_census"] = dict(n=len(cards), audited_census=dict(census),
                            n_strict_over=over_all,
                            tf32_rows=tf32_all, tf32_over=tf32_over,
                            tf32_over_fraction=(tf32_over / tf32_all) if tf32_all else None,
                            class_rule_accuracy_audited=(agree / len(rows_c3)) if rows_c3 else None,
                            shipped_census={"TF32_TENSOROP": 105, "OTHER": 59, "FP64": 11,
                                            "FP32_SIMT": 15, "CUTLASS": 1})

    # T4: headline survival on the shipped population: the 83/191 strict-gate exceedances measured
    # under procedure B (s107/s111), taken from the cards rather than s105's procedure-A 55/200.
    card_exceed = set()
    for c in cards:
        rho = (((c.get("deviation") or {}).get("gate_1e-4") or {}).get("B") or {}).get("rho_ew")
        if rho is not None and rho > 1.0:
            card_exceed.add((c["task"]["level"], c["task"]["problem_id"]))
    t4 = dict(n_exceed=len(card_exceed), n_exceed_s105_A=len(exceed),
              tf32_under_audit=0, non_tf32_under_audit={},
              shipped_tf32_rows=0, shipped_tf32_still_tf32=0)
    for key in card_exceed:
        aud = card_audit.get(key) or shipped_vs_audit.get(key, (None, "UNKNOWN"))[1]
        if aud == "TF32_TENSOROP":
            t4["tf32_under_audit"] += 1
        else:
            t4["non_tf32_under_audit"][aud] = t4["non_tf32_under_audit"].get(aud, 0) + 1
    for key, (ship, aud) in shipped_vs_audit.items():
        if ship == "TF32_TENSOROP":
            t4["shipped_tf32_rows"] += 1
            if aud == "TF32_TENSOROP":
                t4["shipped_tf32_still_tf32"] += 1
    out["T4_headline"] = t4

    # frozen branch
    changed = out["T1_relabel"]["n_changed"]
    tf32_delta = abs(out["T4_headline"]["shipped_tf32_rows"] - t4["shipped_tf32_still_tf32"])
    if changed < 5:
        branch = "CLASSIFIER_AUDIT_CONFIRMED"
    elif tf32_delta > 10:
        branch = "CLASSIFIER_AUDIT_BROKEN"
    else:
        branch = "CLASSIFIER_AUDIT_PARTIAL"
    out["frozen_verdict"] = branch
    out["tf32_delta"] = tf32_delta

    json.dump(out, open(OUT, "w"), indent=1)
    with open(OUTL, "w") as f:
        for r in relabels:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({k: out[k] for k in ("T1_relabel", "T2_review_examples", "T3_census", "T4_headline", "frozen_verdict")}, indent=1)[:4000])


if __name__ == "__main__":
    main()
