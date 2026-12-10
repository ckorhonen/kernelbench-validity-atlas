#!/usr/bin/env python3
"""s225 — depth-vs-extent regression at fixed dgrad instance (CPU only).

PREREG (frozen before any computation; this docstring IS the prereg, commit precedes run).

QUESTION (reflection bUeHWyJ_vF2vheze successor prompt): s224 found one compute instance
(`sm80_xmma_dgrad_implicit_gemm_indexed_*`, 17 census rows) with a 16.8x rho span. s103 attributed
order-term magnitude to accumulation depth, measured at fixed tuple while varying K. That attribution
has NEVER been tested on rows that differ simultaneously in depth (reduction K) and extent (output
element count) inside one instance.

COMPETING EXPLANATIONS (declared before measurement):
  A depth owns it: log rho rises with log K (accumulation length -> rounding tail).
  B extent owns it: log rho rises with log n_total (extremum probability grows with element count).
  C both, multiplicatively.

DISCRIMINATING TEST (declared): select census rows whose compute symbol starts with
`sm80_xmma_dgrad_implicit_gemm_indexed`. Recover depth K per row by parsing the task definition
(module-level constants: conv family depth = in_channels * kernel_size^2; matmul depth = K).
Extent = the MEASURED n_total from the census record (not re-derived). Fit OLS
log10(rho_pe_1e4) ~ a + b*log10(K) + c*log10(n_total); report coefficients, SE, R^2, LOO stability,
and a seeded bootstrap (2000 resamples, seed 20261210) CI on b and c.

FROZEN DECISION RULE (evaluated in order):
  if n_rows < 8 => INSUFFICIENT_ROWS (no verdict, debt carried).
  else if c's 95% bootstrap CI excludes 0 AND |c| >= |b| => EXTENT_COMPARABLE (census needs an extent
       coordinate beside depth; s103 does not generalize to the census).
  else if c's 95% CI includes 0 => DEPTH_ONLY (s103 generalizes; column ships c(depth) + instance
       annotation, no extent coordinate).
  else => DEPTH_DOMINANT_PARTIAL (extent detectable but smaller than depth; ship depth primary with a
       measured extent caveat).

KILL CLAUSE (declared, overrides the branch): if the two-term fit's residual SD is not smaller than
the raw SD of log10 rho by at least 20%, the 16.8x span is NOISE_INSIDE_ONE_DISPATCH and every
per-task rho in the census needs a within-instance interval. Reported as primary reading.

CONTROLS (declared):
  K1: tie-out to s224's per-instance table (n_rows 17, rho_med 2.785, span 16.825) must reproduce.
  K2: depth parsing must yield a positive integer on every selected row; unparsed rows are named and
      excluded, never silently.
  K3: report parse/measure delta between parsed extent proxies (batch*h*w*cout) and measured n_total.
  K4: the n>=5 fprop instance is run through the same regression as a replication check; disagreement
      is reported, not hidden.

NON-CLAIMS: symbol-prefix granularity (env-local); one input draw per row, so residuals include draw
noise; 17-row population is the census, not the benchmark.

CPU only. Reads: the four census jsonl sources + task .py files fetched once from spark.
Writes: lab/results/s225_depth_extent.json, paper/ATLAS_S225.md.
"""
import json, os, re, csv, math, random, statistics as st, subprocess
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
DGRAD_PREFIX = "sm80_xmma_dgrad_implicit_gemm_indexed"
FPROP_PREFIX = "sm80_xmma_fprop_implicit_gemm_tf32f32_tf32f32_f32_nhwckrsc_nchw"

PLUMB = re.compile(
    r"nchwToNhwc|nhwcToNchw|copy|elementwise|bn_fw|tanh|mish|sigmoid|relu|exp_|pow_|"
    r"fill|memcpy|reduce_kernel|catArrayBatchedCopy|RowwiseMoments|ComputeFusedParams|"
    r"Memset|max_pool|avg_pool|softmax|layer_norm|LayerNorm|NormCUDA|gelu|hardswish|"
    r"vectorized_elementwise|gpu_kernel_impl|at::native::\(anonymous namespace\)::\w+Pool",
    re.I,
)
COMPUTE = re.compile(
    r"implicit_gemm|cutlass|winograd|magma_sgemm|cudnn.*Kernel<|Kernel2<cutlass|"
    r"implicit_convolve|volta|ampere|turing|sm\d+_xmma|s1688|sgemm",
    re.I,
)

def load_jsonl(p):
    return [json.loads(l) for l in open(os.path.join(RES, p)) if l.strip()]

def compute_key(engines):
    out = set()
    for e in engines or []:
        if PLUMB.search(e):
            continue
        if not COMPUTE.search(e):
            continue
        out.add(e)
    return sorted(out)

def build_rows():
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
        g = gates.get("0.0001") or gates.get("1e-4")
        rho = g.get("rho_pe") if isinstance(g, dict) else None
        rows.append({"source": source,
                     "level": str(rec.get("level", "")),
                     "pid": str(rec.get("problem_id", "")),
                     "name": rec.get("name") or rec.get("task_name") or "",
                     "n_total": rec.get("n_total"),
                     "rho": rho,
                     "keys": keys})
    for r in load_jsonl("s193_level_census.jsonl"): add(r, "s193")
    for r in load_jsonl("s183b_definition_count.jsonl"): add(r, "s183b")
    for r in load_jsonl("s184_dupid_repair.jsonl"): add(r, "s184")
    for r in load_jsonl("s191_level_identity.jsonl"): add(r, "s191")
    # dedupe identical to s224: drop level-2 twins of pid 74/79 with empty level/name
    seen = set(); out = []
    for r in rows:
        k = (r["level"], r["pid"], r["name"])
        if k in seen:
            continue
        seen.add(k); out.append(r)
    return out

TASKDIR = os.path.join(HERE, "tasks")

def fetch_tasks(names, levels):
    """Read task definitions from a local mirror of the KernelBench task tree
    (rsynced from spark; the ssh loop truncated multi-file output)."""
    chunks = {}
    for lv, nm in zip(levels, names):
        if not nm:
            continue
        lvnum = "level1" if str(lv) == "1" else "level2"
        p = os.path.join(TASKDIR, lvnum, nm)
        if os.path.exists(p):
            chunks[nm] = open(p, encoding="utf-8", errors="replace").read()
    return chunks

def parse_geom(text, name):
    consts = dict(re.findall(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(-?\d+)", text, re.M))
    tuples = {k: [int(x) for x in v.split(",") if x.strip()] for k, v in
              re.findall(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\(([0-9,\s]+)\)", text, re.M)}
    def prod(v):
        return v[0] if isinstance(v, int) else (1 if not v else __import__("math").prod(v))
    g = lambda k: int(consts[k]) if k in consts else None
    low = name.lower()
    if "matmul" in low or "gemm" in low:
        kk = g("k") or g("in_features") or g("K")
        mm = g("m") or g("M"); nn = g("n") or g("N")
        ext = (g("batch_size") or 1) * ((mm or 0) * (nn or 0) if (mm and nn) else (mm or nn or 0))
        return {"depth": kk, "kind": "matmul_K", "extent_proxy": ext}
    cin = g("in_channels")
    ks = tuples.get("kernel_size") or g("kernel_size")
    cout = g("out_channels")
    if cin is None or ks is None:
        return {"depth": None, "kind": "unparsed", "extent_proxy": None}
    b = g("batch_size") or 1
    h = g("height") or g("h"); w = g("width") or g("w"); dd = g("depth") or 1
    kvol = prod(ks) if isinstance(ks, list) else ks * ks
    ext = b * (h or 1) * (w or 1) * (cout or 1) * (dd or 1)
    return {"depth": cin * kvol, "kind": "conv_Cin_x_kvol", "extent_proxy": ext}

def ols(y, X):
    n = len(y); p = len(X[0])
    XtX = [[sum(X[i][a]*X[i][b] for i in range(n)) for b in range(p)] for a in range(p)]
    Xty = [sum(X[i][a]*y[i] for i in range(n)) for a in range(p)]
    M = [row[:] + [1.0 if i == j else 0.0 for j in range(p)] for i, row in enumerate(XtX)]
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-14:
            return None
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        M[col] = [v/d for v in M[col]]
        for r in range(p):
            if r != col:
                f = M[r][col]
                M[r] = [M[r][k] - f*M[col][k] for k in range(2*p)]
    inv = [row[p:] for row in M]
    beta = [sum(inv[a][b]*Xty[b] for b in range(p)) for a in range(p)]
    resid = [y[i] - sum(X[i][a]*beta[a] for a in range(p)) for i in range(n)]
    ss_res = sum(e*e for e in resid)
    ybar = sum(y)/n
    ss_tot = sum((v-ybar)**2 for v in y)
    r2 = 1 - ss_res/ss_tot if ss_tot > 0 else float("nan")
    dof = max(n-p, 1)
    s2 = ss_res/dof
    se = [math.sqrt(abs(s2*inv[a][a])) for a in range(p)]
    return {"beta": beta, "se": se, "r2": r2, "resid": resid, "dof": dof, "sd_resid": math.sqrt(ss_res/n)}

def boot(y, X, seed=20261210, B=2000):
    rnd = random.Random(seed)
    n = len(y); p = len(X[0])
    bs, cs = [], []
    for _ in range(B):
        idx = [rnd.randrange(n) for _ in range(n)]
        yy = [y[i] for i in idx]; XX = [X[i] for i in idx]
        f = ols(yy, XX)
        if not f:
            continue
        bs.append(f["beta"][1]); cs.append(f["beta"][2])
    q = lambda a: (sorted(a)[int(0.025*len(a))], sorted(a)[int(0.975*len(a))]) if a else (None, None)
    return {"b_ci": q(bs), "c_ci": q(cs), "n_boot": len(bs)}

def main():
    rows = build_rows()
    out = {"prereg": "s225 docstring, frozen pre-run", "population_rows_after_dedupe": len(rows)}
    groups = defaultdict(list)
    for r in rows:
        for k in r["keys"]:
            groups[k].append(r)
    # K1 tie-out: dgrad instance
    dk = [k for k in groups if k.startswith(DGRAD_PREFIX)]
    fk = [k for k in groups if k.startswith(FPROP_PREFIX)]
    sel_key = max(dk, key=lambda k: len(groups[k])) if dk else None
    sel = groups[sel_key] if sel_key else []
    rhos = [r["rho"] for r in sel if r["rho"] is not None]
    out["k1_tieout"] = {"instance": sel_key[:80] if sel_key else None, "n_rows": len(sel),
                        "rho_med": st.median(rhos) if rhos else None,
                        "rho_min": min(rhos) if rhos else None, "rho_max": max(rhos) if rhos else None,
                        "span": (max(rhos)/min(rhos)) if rhos else None,
                        "s224_quote": {"n_rows": 17, "rho_med": 2.785, "span": 16.825}}
    # name-less rows (s183b/s184) are resolved by pid against the task directory listing
    need = [r for r in sel if not r["name"]]
    if need:
        pids = sorted({r["pid"] for r in need})
        listing = {}
        for lvnum in ("level1", "level2"):
            d = os.path.join(TASKDIR, lvnum)
            if not os.path.isdir(d):
                continue
            for tok in os.listdir(d):
                mm = re.match(r"(\d+)_", tok)
                if mm:
                    listing.setdefault(mm.group(1), []).append(tok)
        for r in need:
            cands = listing.get(r["pid"], [])
            if len(cands) == 1:
                r["name"] = cands[0]
                if not r["level"]:
                    r["level"] = "2"
            elif len(cands) > 1:
                # prefer the candidate whose level matches the row's level prefix
                pref = "level" + (r["level"] or "2")
                pref_c = [c for c in cands if os.path.exists(os.path.join(TASKDIR, pref, c))]
                if len(pref_c) == 1:
                    r["name"] = pref_c[0]
    names = [r["name"] for r in sel]; levels = [r["level"] for r in sel]
    texts = fetch_tasks(names, levels)
    recs = []
    for r in sel:
        nm = r["name"]
        g = parse_geom(texts.get(nm, ""), nm)
        rec = {"level": r["level"], "pid": r["pid"], "name": nm, "rho": r["rho"],
               "n_total": r["n_total"], "depth": g["depth"], "kind": g["kind"],
               "extent_proxy": g["extent_proxy"], "parsed": g["depth"] is not None}
        recs.append(rec)
    out["rows"] = recs
    out["k2_parse"] = {"parsed": sum(1 for r in recs if r["parsed"]), "n": len(recs),
                       "unparsed": [f'{r["level"]}/{r["pid"]}/{r["name"]}' for r in recs if not r["parsed"]]}
    good = [r for r in recs if r["parsed"] and r["rho"] and r["rho"] > 0 and r["n_total"]]
    out["k3_extent_delta"] = [{"name": r["name"], "measured": r["n_total"], "proxy": r["extent_proxy"],
                               "ratio": (r["extent_proxy"]/r["n_total"]) if r["extent_proxy"] and r["n_total"] else None}
                              for r in good]
    if len(good) < 8:
        out["verdict"] = "INSUFFICIENT_ROWS"
        print(json.dumps(out, indent=1)); return
    y = [math.log10(r["rho"]) for r in good]
    X = [[1.0, math.log10(r["depth"]), math.log10(r["n_total"])] for r in good]
    fit = ols(y, X)
    b = boot(y, X)
    sd_raw = st.pstdev(y)
    loo = []
    for i in range(len(good)):
        yy = y[:i] + y[i+1:]; XX = X[:i] + X[i+1:]
        f2 = ols(yy, XX)
        if f2:
            loo.append({"drop": good[i]["name"], "b": f2["beta"][1], "c": f2["beta"][2]})
    out["fit"] = {"beta": fit["beta"], "se": fit["se"], "r2": fit["r2"],
                  "sd_resid": fit["sd_resid"], "sd_raw": sd_raw,
                  "resid_reduction": 1 - fit["sd_resid"]/sd_raw if sd_raw else None}
    out["bootstrap"] = b
    out["loo"] = loo
    out["loo_c_signs"] = [("neg" if l["c"] < 0 else "pos") for l in loo]
    # K4 replication on fprop instance
    if fk:
        rk = max(fk, key=lambda k: len(groups[k]))
        fsel = groups[rk]
        fn = [r["name"] for r in fsel]; fl = [r["level"] for r in fsel]
        ft = fetch_tasks(fn, fl)
        frecs = []
        for r in fsel:
            g = parse_geom(ft.get(r["name"], ""), r["name"])
            frecs.append({"name": r["name"], "rho": r["rho"], "n_total": r["n_total"], "depth": g["depth"], "parsed": g["depth"] is not None})
        fg = [r for r in frecs if r["parsed"] and r["rho"] and r["rho"] > 0 and r["n_total"]]
        if len(fg) >= 6:
            fy = [math.log10(r["rho"]) for r in fg]
            fX = [[1.0, math.log10(r["depth"]), math.log10(r["n_total"])] for r in fg]
            ff = ols(fy, fX)
            fb = boot(fy, fX)
            out["k4_fprop_replication"] = {"instance": rk[:80], "n_rows": len(fg),
                                           "beta": ff["beta"], "se": ff["se"], "r2": ff["r2"],
                                           "bootstrap": fb, "sd_raw": st.pstdev(fy),
                                           "sd_resid": ff["sd_resid"]}
        else:
            out["k4_fprop_replication"] = {"instance": rk[:80], "n_rows": len(fg), "note": "insufficient parsed rows"}
    # frozen rule
    cb, cc = b["b_ci"], b["c_ci"]
    kill = out["fit"]["resid_reduction"] < 0.20
    if kill:
        verdict = "NOISE_INSIDE_ONE_DISPATCH"
    elif cc[0] is not None and (cc[0] > 0 or cc[1] < 0) and abs(fit["beta"][2]) >= abs(fit["beta"][1]):
        verdict = "EXTENT_COMPARABLE"
    elif cc[0] is not None and cc[0] <= 0 <= cc[1]:
        verdict = "DEPTH_ONLY"
    else:
        verdict = "DEPTH_DOMINANT_PARTIAL"
    out["verdict"] = verdict
    out["kill_fired"] = kill
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
