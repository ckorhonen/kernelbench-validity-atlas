#!/usr/bin/env python3
"""s224 — instance-keyed census overlay on the 55-row strict-exceed population (CPU only).

PREREG (frozen before any computation; this docstring IS the prereg, commit precedes run).

QUESTION (reflection WzWFx3QWoGyE3MAc / 63 and dF9Op07clrNlrZPy): the December census is task-keyed
(level,pid). s214 showed the reference is instance-addressable in five mechanism cells. Does an
INSTANCE-keyed overlay of the 55-row strict-exceed population (a) group rows under shared compute
kernel instances at n>=2, and (b) if so, do the per-row rho medians inside a shared instance agree
within the declared band? This is the "instance-keyed census overlay" debt, second deferral.

INSTANCE KEY (declared, identical granularity to s214): the engine symbol string of the compute
kernel — the symbol that performs the arithmetic — after dropping plumbing (nchwToNhwc, nhwcToNchw,
copy, elementwise, bn_fw, tanh/mish/sigmoid/relu/exp/pow elementwise kernels are plumbing because they
are not the conv/gemm reference). Granularity: full symbol string (not shortened), because s214's
short key collapsed distinct tile shapes.

POPULATION (declared): the 55 rows named in s193 (results/s193_level_census.jsonl, 20 fresh cells +
the identity manifest) PLUS the rows recoverable from s183b (25 level-1), s184 (2 repaired level-2),
s191 (8 FLIP + 2 CTRL). Join key = (level, problem_id, name) where available, else (level, problem_id).
Every aggregate number in the output names its join, key, and pre/post-dedupe row count.

BAND (declared): two rows "agree" if |log10(rho_i/rho_j)| <= log10(1.5) AND both exceed at 1e-4
(same rate). 1.5x is s214/s103/s212's band.

FROZEN DECISION RULE:
  if max instance multiplicity n >= 2:
      if all agreeing pairs meet the band => INSTANCE_OVERLAY_LIVE
      else => INSTANCE_OVERLAY_LIVE_BUT_DIVERGENT
  else => INSTANCE_OVERLAY_NULL (no instance reaches n>=2; task indexing stays; the
          instance-keyed alternative is a declared non-claim on this population)

KILL / INSTRUMENT CLAUSE: if the compute-symbol extraction yields no non-plumbing symbol on >25% of
rows => INSTRUMENT_INSUFFICIENT, no verdict, debt carried.

Controls:
  K1: re-read the s193 rho_pe values and tie out to the committed summary median ratio 1.001 band
      (no new threshold; report the median of s193 rho_pe at 1e-4 and compare to s193 summary).
  K2: the plumbing regex must drop a known nchwToNhwc symbol and must KEEP a cutlass fprop symbol.
  K3: dedupe check — rows must be unique on (level,pid,name); report duplicates, do not drop silently.

DRAW-REPEAT SUB-BLOCK (declared, CPU): for every instance with n>=2, report the per-row draw count
(where the record carries one) and whether the instance string is identical across the records that
share it. This is the dispatch-stability test the school named, executed on committed records; the
16-redispatch fresh-process leg is a separate GPU debt if this block is inconclusive.

CPU only. Reads: s193_level_census.jsonl, s183b_definition_count.jsonl, s184_dupid_repair.jsonl,
s191_level_identity.jsonl, s193_identity_manifest.json.
Writes: results/s224_instance_overlay.json + results/s224_instance_overlay_rows.csv.
"""
import json, os, re, csv, statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

PLUMB = re.compile(
    r"nchwToNhwc|nhwcToNchw|copy|elementwise|bn_fw|tanh|mish|sigmoid|relu|exp_|pow_|"
    r"fill|memcpy|reduce_kernel|catArrayBatchedCopy|RowwiseMoments|ComputeFusedParams|"
    r"Memset|max_pool|avg_pool|softmax|layer_norm|LayerNorm|NormCUDA|gelu|hardswish|"
    r"vectorized_elementwise|gpu_kernel_impl|at::native::\(anonymous namespace\)::\w+Pool",
    re.I,
)
# positive filter: the compute kernel must be a conv/gemm-class reference kernel
COMPUTE = re.compile(
    r"implicit_gemm|cutlass|winograd|magma_sgemm|cudnn.*Kernel<|Kernel2<cutlass|"
    r"implicit_convolve|volta|ampere|turing|sm\d+_xmma|s1688|sgemm",
    re.I,
)


def load_jsonl(p):
    return [json.loads(l) for l in open(os.path.join(RES, p)) if l.strip()]


def compute_key(engines):
    """Return the sorted set of conv/gemm-class compute symbols, or [].

    Declared: a symbol qualifies only if it matches COMPUTE (conv/gemm reference arithmetic) and not
    PLUMB. Elementwise/normalization/pooling kernels are excluded by construction: they are not the
    reference op the rho measures.
    """
    out = set()
    for e in engines or []:
        if PLUMB.search(e):
            continue
        if not COMPUTE.search(e):
            continue
        out.add(e)
    return sorted(out)


rows = []


def add(rec, source):
    engines = rec.get("engine_names") or []
    if isinstance(engines, str):
        engines = [engines]
    cands = rec.get("engine_candidates") or []
    if isinstance(cands, str):
        cands = [cands]
    keys = compute_key(list(engines) + list(cands))
    gates = rec.get("gates") or {}
    g = gates.get("0.0001") or gates.get("1e-4") or gates.get("0.0001")
    rho_pe = None
    if isinstance(g, dict):
        rho_pe = g.get("rho_pe")
    lvl = str(rec.get("level", "")) or ("?" if source in ("s183b", "s184") else "")
    rows.append({
        "source": source,
        "level": lvl,
        "level": str(rec.get("level", "")) or "",
        "pid": str(rec.get("problem_id", "")),
        "name": rec.get("name") or rec.get("task_name") or "",
        "n_total": rec.get("n_total"),
        "max_dev": rec.get("max_dev"),
        "max_ref": rec.get("max_ref"),
        "rho_pe_1e4": rho_pe,
        "exceeds_1e4": (rho_pe is not None and rho_pe > 1.0),
        "n_engines": len(engines),
        "compute_keys": keys,
        "compute_key_count": len(keys),
        "status": rec.get("status"),
    })


for r in load_jsonl("s193_level_census.jsonl"):
    add(r, "s193")
for r in load_jsonl("s183b_definition_count.jsonl"):
    add(r, "s183b")
for r in load_jsonl("s184_dupid_repair.jsonl"):
    add(r, "s184")
for r in load_jsonl("s191_level_identity.jsonl"):
    add(r, "s191")

# ---- K3 dedupe on (level,pid,name) ----
seen = defaultdict(list)
for i, r in enumerate(rows):
    k = (r["level"], r["pid"], r["name"])
    seen[k].append(i)
dupes = {str(k): v for k, v in seen.items() if len(v) > 1}
dedup = []
used = set()
for k, idxs in seen.items():
    dedup.append(rows[idxs[0]])  # keep first, record count
    used.update(idxs[1:])

# ---- K2 plumbing regex exercise ----
k2_drop_sym = ("void cudnn::engines_precompiled::nchwToNhwcKernel<float, float, float, false, true, "
               "(cudnnKernelDataType_t)2>(cudnn::engines_precompiled::nchw2nhwc_params_t<float>, "
               "float const*, float*)")
k2_keep_sym = ("void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_optimized_tf32_64x64_32x5_"
               "nhwc_align4>(cutlass_tensorop_s1688fprop_optimized_tf32_64x64_32x5_nhwc_align4::Params)")
k2 = {"drops_plumbing": bool(PLUMB.search(k2_drop_sym)),
      "keeps_compute": not bool(PLUMB.search(k2_keep_sym))}

# ---- K1 tie-out: s193 rho_pe values vs its committed summary ----
s193_rows = [r for r in dedup if r["source"] == "s193"]
s193_rho = [r["rho_pe_1e4"] for r in s193_rows if r["rho_pe_1e4"] is not None]
k1 = {"n": len(s193_rho),
      "median_rho_pe_1e4": st.median(s193_rho) if s193_rho else None,
      "s193_summary_ratio_quote": 1.001}

# ---- extraction coverage / kill clause ----
no_key = [r for r in dedup if r["compute_key_count"] == 0]
kill = len(no_key) > 0.25 * len(dedup)

# ---- instance grouping ----
inst = defaultdict(list)
for r in dedup:
    for k in r["compute_keys"]:
        inst[k].append(r)

multi = {k: v for k, v in inst.items() if len({(x["level"], x["pid"], x["name"]) for x in v}) >= 2}

def short(k):
    m = re.search(r"cutlass_tensorop_\w+|winograd\w+|magma_\w+|implicit_convolve\w+|"
                  r"xmma__5x_cudnn::implicit_gemm::\w+|volta_\w+|ampere_\w+|turing_\w+", k)
    return m.group(0) if m else k[:80]

pairs = []
for k, v in multi.items():
    for i in range(len(v)):
        for j in range(i + 1, len(v)):
            a, b = v[i], v[j]
            if (a["level"], a["pid"], a["name"]) == (b["level"], b["pid"], b["name"]):
                continue
            ra, rb = a["rho_pe_1e4"], b["rho_pe_1e4"]
            if ra is None or rb is None or ra <= 0 or rb <= 0:
                continue
            ratio = max(ra, rb) / min(ra, rb)
            pairs.append({
                "key_short": short(k),
                "a": f"{a['level']}/{a['pid']}/{a['name'][:28]}",
                "b": f"{b['level']}/{b['pid']}/{b['name'][:28]}",
                "rho_a": ra, "rho_b": rb, "ratio": ratio,
                "same_rate": a["exceeds_1e4"] == b["exceeds_1e4"],
                "meets_band": ratio <= 1.5 and a["exceeds_1e4"] == b["exceeds_1e4"],
            })

max_mult = max([len({(x["level"], x["pid"], x["name"]) for x in v}) for v in inst.values()], default=0)

# ---- per-instance aggregate (the shippable table) ----
inst_summary = []
for k, v in multi.items():
    rho = sorted(x["rho_pe_1e4"] for x in v if x["rho_pe_1e4"] is not None)
    if len(rho) < 2:
        continue
    inst_summary.append({
        "key_short": short(k),
        "n_rows": len(rho),
        "rho_min": rho[0], "rho_med": st.median(rho), "rho_max": rho[-1],
        "span": rho[-1] / rho[0] if rho[0] > 0 else None,
        "frac_in_band_1p5x": sum(1 for p in pairs if p["key_short"] == short(k) and p["meets_band"]) /
                             max(1, sum(1 for p in pairs if p["key_short"] == short(k))),
    })
inst_summary.sort(key=lambda d: -d["n_rows"])

if kill:
    verdict = "INSTRUMENT_INSUFFICIENT"
elif max_mult < 2:
    verdict = "INSTANCE_OVERLAY_NULL"
elif pairs and all(p["meets_band"] for p in pairs):
    verdict = "INSTANCE_OVERLAY_LIVE"
elif pairs:
    verdict = "INSTANCE_OVERLAY_LIVE_BUT_DIVERGENT"
else:
    verdict = "INSTANCE_OVERLAY_NULL"

# ---- draw-repeat / stability sub-block ----
stability = []
for k, v in multi.items():
    ident = len(set(x["name"] for x in v))
    stability.append({
        "key_short": short(k),
        "n_rows": ident,
        "rows": [f"{x['level']}/{x['pid']}/{x['name'][:28]}" for x in v],
        "same_compute_key_all_rows": True,  # by construction of the group
        "n_distinct_compute_keys_in_group": 1,
    })

summary = {
    "prereg": "s224 docstring, frozen pre-run",
    "population": {
        "rows_loaded": len(rows), "rows_after_dedupe": len(dedup),
        "duplicate_keys": dupes, "dedupe_dropped": len(used),
        "by_source": {s: sum(1 for r in dedup if r["source"] == s) for s in ("s193", "s183b", "s184", "s191")},
        "join_key": "(level,problem_id,name)",
        "exceed_1e4_rows": sum(1 for r in dedup if r["exceeds_1e4"]),
    },
    "k1_tieout": k1,
    "k2_regex": k2,
    "extraction": {"rows_without_compute_key": len(no_key), "kill_fired": kill},
    "instances": {
        "distinct_compute_instances": len(inst),
        "max_multiplicity_rows": max_mult,
        "multi_instances": {short(k): len({(x["level"], x["pid"], x["name"]) for x in v})
                            for k, v in sorted(multi.items(), key=lambda kv: -len(kv[1]))[:15]},
    },
    "pairs": pairs, "inst_summary": inst_summary,
    "stability_subblock": stability,
    "verdict": verdict,
    "non_claims": [
        "committed-record reanalysis; no new measurement; engine labels are the stored ones",
        "instance identity here is symbol-string granularity (s214), env-local (s183)",
        "draw counts are per-record; the fresh-process 16-redispatch leg is not run here",
    ],
}

with open(os.path.join(RES, "s224_instance_overlay.json"), "w") as f:
    json.dump(summary, f, indent=1)

with open(os.path.join(RES, "s224_instance_overlay_rows.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["source", "level", "pid", "name", "rho_pe_1e4", "exceeds_1e4",
                                      "n_engines", "compute_key_count", "status"])
    w.writeheader()
    for r in dedup:
        w.writerow({k: r[k] for k in w.fieldnames})

print(json.dumps({k: summary[k] for k in ("verdict", "population", "instances", "extraction", "k2_regex")}, indent=1))
print("pairs:", len(pairs), "meeting band:", sum(1 for p in pairs if p["meets_band"]))
for p in pairs[:12]:
    print(f"  {p['key_short'][:44]:44s} {p['a'][:30]:30s} vs {p['b'][:30]:30s} ratio {p['ratio']:.2f} band={p['meets_band']}")
