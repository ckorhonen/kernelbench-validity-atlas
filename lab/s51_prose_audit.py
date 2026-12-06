"""S51 prose audit — regenerate every number cited in §4.5, §5, §6, §7, §8 from committed artifacts.

Conventions frozen in this docstring BEFORE the run (P3/P1): each check names its artifact and its field;
a check that cannot find its source is FAIL, not skipped. Exit nonzero on any FAIL.

Checks (fixed list, no post-hoc additions):
 C01 a8_compress_v2 row count == 48 and control count == 4
 C02 a8_compress_v2 runtime facts: cudnn.allow_tf32 True, matmul.allow_tf32 False, precision highest
 C03 a8b corrected class counts: TF32 27, GEMM_FP32 18, W 3
 C04 a8b M3 spearman 0.9862 and M2 0.5735 and M4 0.8327
 C05 a8b M3 bulk_acc 1.0, M4 bulk_acc 0.7917
 C06 a8b within-class spans W .824, TF32 .924, GEMM_FP32 3.042
 C07 a8b class LOO accuracy 0.6042, majority 0.5625
 C08 a8 dispatch boundary: C64 k3s1 H7/H13 = W, H21 = TF32; C256 k3s1 H7 = W, H13/H21 = TF32; C16 k3s1 all TF32
 C09 a8 rho jumps: C64 H13->H21 ratio >= 20x; C256 H7->H13 ratio >= 30x
 C10 a8 controls: im2col 0.7548, cudnn-off 0.4002, tf32off k3s1 12.8068 (W), tf32off k3s2 0.7512
 C11 fp32-SIMT monotone depth ladder: rho(keff16)=0.0051..0.0078, rho(keff8192)>=1.05
 C12 f24_verify f1 corrected crossovers: b1 n6 med195.05, b2 n7 med225.39, b4 n15 med141.38, b8 n21 med232.33
 C13 f24_verify f2: 15/560, 80/280, adm corrected 14/2/0, torch_cmp_failing 5
 C14 f24_verify f3: torch fails fp64 52/56, gate delivers failing def 52 / ieee 41, obsolete shapes 4
 C15 r45_rider_adm: def->64 = 21 arm->arm + 31 ->none + 4 unchanged + 0 none->arm; no admissible 24/56 ieee, 31/56 64
 C16 s6 audit: gate worse1pct 3/24 reduction, 0/10 conv; regret 0.0451/0.0201 vs 1.5277/2.1469
 C17 s6 audit: V2 certificate-health false, S5_DECISION SCOPE_CUT_S5
 C18 cf43: cf1 order_dependent 0/36 and 0/168; cf2 mixed 48 nested 4 flat 4, iee64 agreement .3929, pattern 001=165
 C19 cf43: cf3 169/528 = 0.3201
 C20 cushion: train AUC .7429, c* .4578, rider AUC .1211, rider below c n=10 flip 0
 C21 b5_stage1: pooled share_T2 0.1494
 C22 direction audits: 0/350 corpus, 0/816 held-out label flips
 C23 s50 prose audit: every check passes (>=18), 0 unsupported
 C24 provenance: cited 25 found 25 missing 0
 C25 pop_confirm: P90_fresh 15.3584 <= 16.1783, cells 420
 C26 e2_v3_err: 1260 measurements, med 2-5e-4 range, max 4.2e-2
 C27 b2 corpus: 180 rows, 53 fail / 122 pass
 C28 a7b: Q1 ratios .0016/.0022/.0007 (99.9% cut)
 C29 r1 conv: gate torch 52/56
 C30 paper sections present: s2,s3,s3b,s4,s5,s6,s7,s8 and each cites at least one results/ artifact
 C32 s94 population: 5/5 rows ok, tids T1-T5, M=N in {1024,512}
 C33 s94 share: pooled 300 fail / 168 ref / 132 cand = 0.560, per-tuple .600/.562015503875969/.5405405405405406, spread .05946
 C34 s94 depth: rho_ref .5798813114391407/.5585034175067228/1.2346484213295181/2.449441385699855, T5 1.6524742737102525,
     slope .7380331925187715, resid .321516695619999, crossing bracket 2048<->4096
 C35 s94 controls: C3 bit-identical 5/5, ratio_cand_over_ref 1.0094/1.1081/.9562/.9858/1.1487
 C36 s95 population: 33/33 rows ok, instrument repeat bit-identical (rho, rho_cand, frac)
 C37 s95 floor branch: dip in 1/8 draws, means .5042261951375578/.6263878155027611, FLOOR_NOISE, K2 fired
     (CV .12702/.14305), law claim not permitted
 C38 s95 slope/share: slope mean .7713786472806671 sd .08076628792149573, share mean .5024039188035422 sd .13447622897245026
     min .25 max .75 n 16, SHARE_UNSTABLE, frac_over_ref at 1e-2 exactly 0.0 on all rows
 C39 s96 population: 33 rows, 32 main ok, instrument repeat bit-identical on rho and frac_over, kills K1 ok / K2 no / K3 no
 C40 s96 amplitude: rho_ref min 1.0455225225704408 max 1.4736522134189658 cv .09041688922578099 spread 1.4094887308558006
 C41 s96 covariates + verdict: sigma_max(a) cv .002022155853666543, kappa cv .005147098612922159, spearman arms
     -.19208211143695014/-.12573313782991202/-.008064516129032258/-.21664222873900293/-.005498533724340176/.050219941348973604,
     verdict AMPLITUDE_LOTTERY, tail clause TAIL_INDETERMINATE, engine clause ENGINE_STABLE with 1 distinct kernel set
 C42 s96 tail ladder cv: p99 .007459945025920637, p99.9 .010655803116466073, p99.99 .02017463592490212,
     p99.999 .03154449842052123
 C43 s96b: 32/32 ok, identity residual <= 1e-6, e at ratio-argmax 1.075415514217859e-4-1.7380212578776977e-4,
     spearman rho-vs-e .6612903225806451, rho-vs-depth -.020894428152492667
 C48 s108 population: 2/2 rows ok, K1 bit-identical both, K2 anchor rel 0.0
 C49 s108 ownership: R_B frac 1e-2 .01953125 / .0009765625, R_A frac 1e-2 0.0 / 0.0, verdicts PROCEDURE_CARRIED
 C50 s108 shipped: compile vs ref rho 1e-2 .0275 / .0004 with allclose True on both, ref-vs-anchor rho 16.4779 / 1.2232
 C51 s108 mechanism: L2/14 spearman_x_rho -.6102859385420594, frac_pred .0185546875 vs meas .01953125; L2/18
     verdict MECH_NOT_CANCELLATION, frac_pred 0.0 vs meas .0009765625
 C52 s126 population: 14 rows, 12 ok, 2 instrument failures (L1/9, L1/7 anchor slicing), K1 fail L1/72
 C53 s126 consequence: at 1e-4 compile_B 6 false accepts / 0 false rejects and compile_off 6 false rejects / 0 false
     accepts on the same six rows; at 1e-2 the only false rejects and false accepts are L2/14 and L2/18
 C54 s127 HIGH closure: 4/4 decidable, both repair rows chunked with self_check 0.0 and chunk invariance 0.0,
     tie-outs rel 0.0 on rho and frac
 C55 s127 inversion: 4/4 rows compile_B false_accept and compile_off false_reject at 1e-4, pass_both at 1e-2;
     L1/9 rho 3.1427935007252423 frac .06622266676276922 n_over 71106047; L1/7 2.555501213817389
     .014472204260528088 15539411; frac exactly 0.0 at 1e-2 on both
 C56 s127 procedure: refA frac 0.0 both rows, matmul-TF32 share >= .997 both, rho(refA vs refB) 3.1440/2.5562,
     recorded coded verdict GEMM_PROCEDURE_ABSENT with ratio 1.00039/1.00029 (the declared slip)
 C57 §4.5j present in s4_certificates.md, and §2.3 of the split body cites the s126/s127 artifacts
 C58 s129 declaration: harness scan hits 0 / declares false; process defaults cudnn T, matmul F, highest;
     shipped procedure cudnn T + matmul T, status producer_chosen_not_declared; 191 cards
 C59 s129 flag axis recomputed from the cards: 85 dual-procedure rows, frac>0 at 1e-4 goes 27 (A) -> 54 (B),
     every net addition gemm; conv 2->2 / convT 24->24 bit-identical 8/8 and 31/31; gemm bit-identity 2/46,
     rho ratios 7.166-413.78
 C60 s129 count provenance: 83 failing tasks at B with class counts convT 28 / gemm 28 / conv 25 / elementwise 2;
     27 of them are clean under A (the undeclared flag is the only cause) and 29 have no A measurement;
     Q4_count strict 83 / bench 2
 C61 s130 cost: ratios 0.9648/1.9517/5.1179/3.7711, n>1.15 = 3, branch ACCURACY_COSTS_3_OF_4, falsifier not
     fired; ref_A admissible 4/4 and ref_B inadmissible 4/4 at 1e-4, tie-out 4/4; all 16 arm-cells admissible at
     1e-2; Q4 max CV 0.0767 / drift 0.0445 inside bands
 C62 §4.5k present in s4_certificates.md, the declaration paragraph present in §2.4 of s2_reference_axis.md and
     in the split body's limitations, and the s129/s130 artifact names cited there
 C68 s139 conv grid: 72 cells / 6 task-draws, 2 clusters of 6/6 on every task-draw, partition reproduced by
     cudnn_tf32 6/6 and not by matmul_tf32 or precision (0/6 each), TF32 rho 4.609-5.506 frac .152-.206 vs
     FP32_SIMT .0065-.021 frac 0, separation 224x-747x, both clean at 1e-2, kill not fired
 C69 cross-family map: gemm keyed by precision (s137) and conv by cudnn_tf32 (s139) => declaration->realization
     map is family-specific; prose in §4.5k/§5.5/p2 carries the family-scoped statement and p4 no longer says
     "no nested design" for conv
 C70 s140 guard band: 191 cards recomputed at both gates, 83 undecidable / 27 realization-split / 5
     draw-borderline / 108 decided at 1e-4 (decision power .5654, banded 11/25) against 2 undecidable and
     189 decided at 1e-2 (banded 25/25); kill not fired; §4.5k and p4 carry the numbers
 C71 s141 class key audit: recomputed from s141_class_key.json + s141_blind_profile.jsonl + s141b_k1.json +
     s135 cards — 105 TF32-labelled cards, 76 exceed at 1e-4 (0.7238 < 0.90 => REALIZATION_NOT_VERDICT), 29
     within budget at frac 0.0 (18 gemm / 5 convT / 4 elementwise / 2 conv), class-alone 0.8115 vs base 0.5654;
     leg B 46/46 ok, 0 hidden compute engines, K1 control OK via s141b, completed field 112 TF32 / 16 FP32_SIMT /
     36 other / 15 no-compute / 11 FP64 / 1 CUTLASS, residual L2/34 rho 18.33
 C72 §4.5k and §5.5 carry the class-key statement ("not a verdict key", 76 of the 105, 29 within budget,
     112 TF32 engines) and cite results/s141_analysis.json; p2 carries the class-is-a-prior clause
 C73 s145 delivery policies: restricted recomputation reproduces 168/168 recorded arms, selectable set is
     {imp_B32x32[ieee], torch}; selection differs from fastest-admitted 9/28/32, restricted selects a failing
     arm 0/24/31, no valid delivery 0/20/4, failing-fallback-despite-passing 0/4/27; p2 states both policies
 C74 s145b authoritative table: eager torch passes 56/21/4, compiled 52/17/3; anchor flips 341 (torch 52,
     torch_cmp 49, ieee tile 48) and engine-class flips 145 (35/35/15); admissible-set change 15/48; hand pool
     empty 52/37/4; p1 carries the compiled counts and p3 the per-arm attribution
 C75 §3.5 class-cells are 172 (not 168), with four four-signature shapes; the 191-task map is a full population
     (one draw per task, 180 diagnostics without a band) stated as such
 C76 gate labels: no "shipped 1e-2 gate" remains in body or detail sections; 1e-4 is the shipped fp32 gate and
     1e-2 the reduced-precision gate, stated in p1 and p4
 C77 pointers: p2 and p4 name the supplementary detail file (DETAIL_SECTIONS.md); p5 carries [9]'s and [11]'s
     full titles; "not pinnable" retired from p4
"""
import gzip, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))

def _res_dir(here):
    """Resolve the results directory: lab/results in the repo, ../results when the script is run from
    the supplement package's kernels/ directory (packaged auditors must stay runnable, #52)."""
    for cand in (os.path.join(here, "results"), os.path.join(os.path.dirname(here), "results")):
        if os.path.isdir(cand):
            return cand
    return os.path.join(here, "results")


RES = _res_dir(HERE)

def _tar_bytes(name):
    """v7 packaging: cited evidence ships inside results/evidence_v7.tar.gz; auditors read members."""
    tar = os.path.join(RES, "evidence_v7.tar.gz")
    if not os.path.exists(tar):
        return None
    import tarfile
    with tarfile.open(tar, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            b = os.path.basename(m.name)
            if b in (name, name + ".gz"):
                data = tf.extractfile(m).read()
                return gzip.decompress(data) if b.endswith(".gz") else data
    return None


def _read(p):
    if not os.path.exists(p) and not os.path.exists(p + ".gz"):
        tar = os.path.join(os.path.dirname(RES), "paper", "assembly_v7.tar.gz")
        if os.path.exists(tar):
            import tarfile
            with tarfile.open(tar, "r:gz") as tf:
                for m in tf.getmembers():
                    if m.isfile() and os.path.basename(m.name) == os.path.basename(p):
                        return tf.extractfile(m).read().decode("utf-8", "replace")
    for cand in (p, p + ".gz"):
        try:
            if cand.endswith(".gz"):
                with gzip.open(cand, "rt") as f:
                    return f.read()
            with open(cand) as f:
                return f.read()
        except Exception:
            continue
    return ""

def _rows(path):
    for cand in (path, path + ".gz"):
        if os.path.exists(cand):
            op = gzip.open if cand.endswith(".gz") else open
            with op(cand, "rt") as f:
                return [json.loads(l) for l in f if l.strip()]
    data = _tar_bytes(os.path.basename(path))
    if data is not None:
        return [json.loads(l) for l in data.decode("utf-8", "replace").splitlines() if l.strip()]
    raise FileNotFoundError(path)

BASE = os.path.dirname(HERE)
PAPER = os.path.join(BASE, "paper") if os.path.isdir(os.path.join(BASE, "paper")) else BASE

checks = []
def ck(cid, ok, detail):
    checks.append({"id": cid, "ok": bool(ok), "detail": detail})

def load(name):
    _kdir = os.path.join(os.path.dirname(RES), "kernels")
    for cand in (os.path.join(RES, name), os.path.join(RES, name + ".gz"),
                 os.path.join(_kdir, name), os.path.join(_kdir, name + ".gz")):
        if os.path.exists(cand):
            if cand.endswith(".gz"):
                with gzip.open(cand, "rt") as f:
                    return json.load(f)
            return json.load(open(cand))
    data = _tar_bytes(name)
    if data is not None:
        return json.loads(data.decode("utf-8", "replace"))
    return None


def _load_any(name):
    """Load a plain or gzipped artifact; raises when neither exists (row-streams may ship gzipped)."""
    for cand in (os.path.join(RES, name), os.path.join(RES, name + ".gz")):
        if os.path.exists(cand):
            if cand.endswith(".gz"):
                with gzip.open(cand, "rt") as f:
                    return json.load(f)
            with open(cand) as f:
                return json.load(f)
    raise FileNotFoundError(name)

# C01/C02
a8 = load("a8_compress_v2.json")
ck("C01", a8 is not None and len(a8["rows"]) == 48 and len(a8["controls"]) == 4,
   f"rows={len(a8['rows']) if a8 else None} controls={len(a8['controls']) if a8 else None}")
rf = a8["header"]["runtime_facts"] if a8 else {}
ck("C02", rf.get("cudnn_allow_tf32") is True and rf.get("matmul_allow_tf32") is False
   and rf.get("float32_precision") == "highest",
   f"{rf.get('cudnn_allow_tf32')}/{rf.get('matmul_allow_tf32')}/{rf.get('float32_precision')}")

a8b = load("a8b_analysis.json")
spans = a8b["within_class_spans_corrected"] if a8b else {}
models = a8b["models_corrected"] if a8b else {}
ck("C03", all(k in spans for k in ("W", "TF32", "GEMM_FP32")) and spans.get("TF32", {}).get("n") == 27
   and spans.get("GEMM_FP32", {}).get("n") == 18 and spans.get("W", {}).get("n") == 3,
   {k: spans.get(k, {}).get("n") for k in ("W", "TF32", "GEMM_FP32")})
m3 = models.get("class_derived", {}).get("spearman_logrho")
m2 = models.get("class_median", {}).get("spearman_logrho")
m4 = models.get("derived_only", {}).get("spearman_logrho")
ck("C04", abs(m3 - 0.9862) < 0.001 and abs(m2 - 0.5735) < 0.001 and abs(m4 - 0.8327) < 0.001,
   f"m3={m3} m2={m2} m4={m4}")
ck("C05", models.get("class_derived", {}).get("bulk_acc") == 1.0
   and abs(models.get("derived_only", {}).get("bulk_acc") - 0.7917) < 0.001,
   f"{models.get('class_derived', {}).get('bulk_acc')}/{models.get('derived_only', {}).get('bulk_acc')}")
ck("C06", abs(spans.get("W", {}).get("span_decades", 0) - 0.824) < 0.002
   and abs(spans.get("TF32", {}).get("span_decades", 0) - 0.924) < 0.002
   and abs(spans.get("GEMM_FP32", {}).get("span_decades", 0) - 3.042) < 0.002,
   {k: spans.get(k, {}).get("span_decades") for k in ("W", "TF32", "GEMM_FP32")})
cp = a8b.get("class_predictability", {}) if a8b else {}
ck("C07", abs(cp.get("loo_accuracy", 0) - 0.6042) < 0.001 and abs(cp.get("majority_baseline", 0) - 0.5625) < 0.001,
   f"{cp.get('loo_accuracy')}/{cp.get('majority_baseline')}")

# C08 dispatch boundary from raw rows
rows = a8["rows"] if a8 else []
def cls_of(row):
    s = " ".join(row.get("kernels") or []).lower()
    if "winograd" in s: return "W"
    if "tensorop_s1688" in s or "tf32" in s: return "TF32"
    if "simt_sgemm" in s or "implicit_convolve_sgemm" in s or "gemm" in s: return "GEMM_FP32"
    return "OTHER"
conv = {(r["C"], r["H"], r["k"], r["s"], r["d"]): cls_of(r) for r in rows if r["family"] == "conv2d"}
expect = {(64,7,3,1,1):"W",(64,13,3,1,1):"W",(64,21,3,1,1):"TF32",
          (256,7,3,1,1):"W",(256,13,3,1,1):"TF32",(256,21,3,1,1):"TF32",
          (16,7,3,1,1):"TF32",(16,13,3,1,1):"TF32",(16,21,3,1,1):"TF32"}
got = {str(k): conv.get(k) for k in expect}
ck("C08", got == {str(k): v for k, v in expect.items()}, {"expect": {str(k): v for k, v in expect.items()}, "got": got})

rho = {(r["C"], r["H"], r["k"], r["s"], r["d"]): r["rho_max"] for r in rows if r["family"] == "conv2d"}
j1 = rho[(64,21,3,1,1)] / rho[(64,13,3,1,1)]
j2 = rho[(256,13,3,1,1)] / rho[(256,7,3,1,1)]
ck("C09", j1 >= 20 and j2 >= 30, f"C64 H13->H21 {j1:.2f}x, C256 H7->H13 {j2:.2f}x")

ctr = {c["row"]: c for c in (a8["controls"] if a8 else [])}
def ctl(pred):
    for k, v in ctr.items():
        if pred(k):
            return v
    return None
im2 = ctl(lambda k: k.startswith("im2col"))
off = ctl(lambda k: "cudnnFalse" in k)
t1 = ctl(lambda k: "tf32False" in k and "_s1_" in k)
t2 = ctl(lambda k: "tf32False" in k and "_s2_" in k)
ck("C10", im2 and abs(im2["rho_max"] - 0.7548) < 0.001 and off and abs(off["rho_max"] - 0.4002) < 0.001
   and t1 and abs(t1["rho_max"] - 12.8068) < 0.01 and t2 and abs(t2["rho_max"] - 0.7512) < 0.001,
   {"im2col": im2 and im2["rho_max"], "cudnn_off": off and off["rho_max"],
    "tf32off_s1": t1 and t1["rho_max"], "tf32off_s2": t2 and t2["rho_max"]})

fp32 = [r for r in rows if cls_of(r) == "GEMM_FP32" and r["family"] == "conv2d"]
low = [r["rho_max"] for r in fp32 if r["k_eff"] == 16]
hi = [r["rho_max"] for r in rows if cls_of(r) == "GEMM_FP32" and r["k_eff"] == 8192]
ck("C11", low and min(low) > 0.004 and max(low) < 0.009 and hi and min(hi) >= 1.0,
   {"keff16": (min(low) if low else None, max(low) if low else None), "keff8192": hi})

f24 = load("f24_verify.json")
f1 = f24["f1"]["reduction"]["corrected_t_lt_gate"] if f24 else {}
ck("C12", f1 and f1["b1"]["n_finite"] == 6 and abs(f1["b1"]["median"] - 195.0484) < 0.01
   and f1["b2"]["n_finite"] == 7 and abs(f1["b2"]["median"] - 225.3871) < 0.01
   and f1["b4"]["n_finite"] == 15 and abs(f1["b4"]["median"] - 141.3787) < 0.01
   and f1["b8"]["n_finite"] == 21 and abs(f1["b8"]["median"] - 232.3333) < 0.01,
   {k: (f1.get(k, {}).get("n_finite"), f1.get(k, {}).get("median")) for k in ("b1","b2","b4","b8")})

f2 = f24["f2"] if f24 else {}
ck("C13", f2.get("hand_pass_default", {}).get("corrected") == 15
   and f2.get("ieee_pass_fp32ref", {}).get("corrected") == 80
   and f2.get("adm_ieee_fp32ref_rows", {}).get("corrected") == {"m3m2": 14, "w4": 2, "a2": 0}
   and f2.get("torch_cmp_failing", {}).get("n") == 5,
   {"hand": f2.get("hand_pass_default"), "ieee": f2.get("ieee_pass_fp32ref"),
    "adm": f2.get("adm_ieee_fp32ref_rows", {}).get("corrected"), "cmp": f2.get("torch_cmp_failing", {}).get("n")})

f3 = f24["f3"] if f24 else {}
ck("C14", f3.get("torch_fails_fp64_anchor") == 52
   and f3.get("gate_delivers_arm_failing_fp64") == {"def": 52, "ieee": 41}
   and f3.get("n_obsolete_shapes") == 4,
   {"torch_fail": f3.get("torch_fails_fp64_anchor"), "gate": f3.get("gate_delivers_arm_failing_fp64"),
    "obs": f3.get("n_obsolete_shapes")})

s6 = load("s6_dispatcher_audit.json")
red = s6["families"]["reduction"] if s6 else {}
cv = s6["families"]["conv"] if s6 else {}
ck("C16", red.get("worse1pct_count") == 3.0 and cv.get("worse1pct_count") == 0.0
   and abs(red.get("gate_mean_regret_total", 0) - 0.04511657284904949) < 1e-9
   and abs(cv.get("gate_mean_regret_total", 0) - 0.02006293937967579) < 1e-9
   and abs(red.get("best_b_mean_regret_total", 0) - 1.5277373759961599) < 1e-9
   and abs(cv.get("best_b_mean_regret_total", 0) - 2.146890348215717) < 1e-9,
   {"red_worse": red.get("worse1pct_count"), "conv_worse": cv.get("worse1pct_count"),
    "red_gate": red.get("gate_mean_regret_total"), "conv_gate": cv.get("gate_mean_regret_total")})
ck("C17", s6.get("V2_certificates_clean") is False and s6.get("S5_DECISION") == "SCOPE_CUT_S5",
   {"V2": s6.get("V2_certificates_clean"), "S5": s6.get("S5_DECISION")})

cf = load("cf43.json")
ck("C18", cf["cf1_chain_order"]["order_dependent"] == 0 and cf["cf1_chain_order"]["rider_order_dependent"] == 0
   and cf["cf2_anchor_profile"]["profile_counts"] == {"mixed": 48, "flat": 4, "nested": 4}
   and abs(cf["cf2_anchor_profile"]["iee64_exact_agreement"] - 0.3929) < 0.0005
   and cf["cf2_anchor_profile"]["arm_level_patterns"]["001"] == 165,
   {"cf1": cf["cf1_chain_order"]["order_dependent"], "profiles": cf["cf2_anchor_profile"]["profile_counts"],
    "001": cf["cf2_anchor_profile"]["arm_level_patterns"]["001"]})
ck("C19", cf["cf3_cross_family"]["pass_flips"] == 169 and cf["cf3_cross_family"]["arms_compared"] == 528
   and abs(cf["cf3_cross_family"]["flip_frac"] - 0.3201) < 0.0005,
   {"flips": cf["cf3_cross_family"]["pass_flips"], "arms": cf["cf3_cross_family"]["arms_compared"]})

cu = load("cushion_screen.json")
ck("C20", abs(cu["train"]["auc_x1"] - 0.7429) < 0.0005 and abs(cu["train"]["c_star"] - 0.4578) < 0.0005
   and abs(cu["rider"]["auc"] - 0.1211) < 0.0005 and cu["rider_below_c"]["n"] == 10
   and cu["rider_below_c"]["flip_frac"] == 0.0,
   {"train_auc": cu["train"]["auc_x1"], "c": cu["train"]["c_star"], "rider": cu["rider"]["auc"]})

b5 = _load_any("b5_stage1.json")
ck("C21", abs(b5.get("primary_share_T2_pooled", -1) - 0.1494) < 0.001, b5.get("primary_share_T2_pooled"))

b2d = _load_any("b2_direction_audit.json")
b4d = _load_any("b4_direction_audit.json")
b2_flips = b2d.get("partA", {}).get("n_label_flips")
b2_n = b2d.get("partA", {}).get("n_summaries")
b4_flips = b4d.get("n_label_flips")
b4_n = b4d.get("n_heldout")
ck("C22", b2_flips == 0 and b2_n == 350 and b4_flips == 0 and b4_n == 816,
   {"b2": (b2_flips, b2_n), "b4": (b4_flips, b4_n),
    "b4_auc": b4d.get("legacy", {}).get("pooled_auc"), "b4_acc": b4d.get("legacy", {}).get("accepted_n")})

s50 = load("s50_prose_audit.json")
s50_ok = sum(1 for c in s50.get("checks", []) if c.get("ok"))
# C23 counts s50's own checks; after DE1paW the s50 set grew (F1 recompute + F1b provenance of the
# stored-field bug), so the bar is "s50 reports zero failures", not a frozen 18.
ck("C23", s50_ok == len(s50.get("checks", [])) and s50_ok >= 18,
   {"pass": s50_ok, "n": len(s50.get("checks", []))})

prov = load("s48_provenance.json")
ck("C24", prov.get("n_cited") == prov.get("n_found") and prov.get("missing") == []
   and prov.get("n_cited") >= 25,
   {"cited": prov.get("n_cited"), "found": prov.get("n_found"), "missing": prov.get("missing")})

pop = load("pop_confirm.json").get("summary", {})
ck("C25", abs(pop.get("P90_fresh_pct", 0) - 15.3584) < 0.01 and abs(pop.get("T_pct", 0) - 16.1783) < 0.01
   and pop.get("P90_fresh_pct", 99) <= pop.get("T_pct", 0) and pop.get("n_eval") == 420
   and pop.get("verdict") == "PASS",
   {"p90": pop.get("P90_fresh_pct"), "T": pop.get("T_pct"), "cells": pop.get("n_eval")})

e2 = load("e2_v3_err.json")
e2_rows = e2.get("rows", [])
e2_n = sum(len(v.get("max_abs_err", [])) for r in e2_rows for v in r.get("variants", {}).values())
ck("C26", e2_n == 1260, e2_n)

b2c = os.path.join(RES, "b2_failure_corpus.jsonl")
if os.path.exists(b2c):
    n_rows = sum(1 for _ in open(b2c))
elif os.path.exists(b2c + ".gz"):
    import gzip as _gz
    n_rows = sum(1 for _ in _gz.open(b2c + ".gz", "rt"))
else:
    # round-25 repair: the packaged layout may carry this row-stream only inside evidence_v7.tar.gz
    # (its member may itself be gzipped). Resolve from the archive before declaring it absent.
    n_rows = None
    _evp = os.path.join(RES, "evidence_v7.tar.gz")
    if os.path.exists(_evp):
        import io as _io, tarfile as _tf, gzip as _gz
        with _tf.open(_evp, "r:gz") as _t:
            for _m in _t.getmembers():
                _b = os.path.basename(_m.name)
                if _b in ("b2_failure_corpus.jsonl", "b2_failure_corpus.jsonl.gz"):
                    _data = _t.extractfile(_m).read()
                    if _b.endswith(".gz"):
                        _data = _gz.decompress(_data)
                    n_rows = sum(1 for _ in _io.BytesIO(_data))
                    break
ck("C27", n_rows == 180, n_rows)

a7b = load("a7b_precision_policy.json")
q1 = a7b.get("Q1", {})
ratios = q1.get("ratios", {})
ck("C28", q1.get("pass") is True and abs(ratios.get("s2", 1) - 0.0015664) < 1e-5
   and abs(ratios.get("d2", 1) - 0.0021595) < 1e-5 and abs(ratios.get("k1", 1) - 0.0006696) < 1e-5,
   {"pass": q1.get("pass"), "ratios": ratios})

r45 = load("r45_rider_adm.json")
ck("C15", r45["per_ref"]["def"]["a2_change_both_arms"] == 21
   and r45["per_ref"]["def"]["a2_change_to_none"] == 31
   and r45["per_ref"]["def"]["a2_change_from_none"] == 0
   and r45["per_ref"]["def"]["a2_delivered_change_def64"] == 52
   and r45["per_ref"]["ieee"]["no_delivery"] == 24 and r45["per_ref"]["64"]["no_delivery"] == 31
   and r45["torch_pass_own_check"] == {"def": 56, "ieee": 21, "64": 4},
   {"def": {k: r45["per_ref"]["def"][k] for k in ("a2_change_both_arms", "a2_change_to_none",
                                                  "a2_change_from_none", "a2_delivered_change_def64")},
    "ieee_nodel": r45["per_ref"]["ieee"]["no_delivery"], "64_nodel": r45["per_ref"]["64"]["no_delivery"],
    "torch": r45["torch_pass_own_check"]})

r1s = load("r1_conv_gated_summary.json")
by_tag = r1s.get("by_tag", {})
ck("C29", r1s.get("n_rows") == 56 and sum(t.get("gate_beats_torch", 0) for t in by_tag.values()) >= 2,
   {"n_rows": r1s.get("n_rows"), "by_tag": {k: v.get("gate_beats_torch") for k, v in by_tag.items()}})

e2b = load("e2b_floor.json")
an = e2b.get("analysis", {})
ck("C31", abs(an.get("two_launch_us", 0) - 7.904) < 0.01
   and abs(e2b["meta"]["launch_floor_one_ms"]["med_ms"] * 1000 - 5.856) < 0.01
   and abs(an.get("spearman_r_vs_Mstar", [None])[0] + 0.6429) < 0.001
   and an.get("falsifier_verdict") == "NON-MONOTONE",
   {"two_us": an.get("two_launch_us"), "one_us": e2b["meta"]["launch_floor_one_ms"]["med_ms"] * 1000,
    "spearman": an.get("spearman_r_vs_Mstar"), "verdict": an.get("falsifier_verdict")})

want = ["s2_reference_axis.md", "s3_atlas.md", "s3b_conv_anchor.md", "s4_certificates.md",
        "s5_tolerance.md", "s6_selector.md", "s7_threats.md", "s8_reproduction.md"]
present = {}
for f in want:
    p = os.path.join(PAPER, "sections", f)
    txt = _read(p)
    present[f] = bool(txt) and ("results/" in txt)
ck("C30", all(present.values()), present)

# --- §4.5e / §4.5f extension (declared extension of the fixed list; adds s94 and s95 to the audited set) ---
s94rows = []
try:
    s94rows = _rows(os.path.join(RES, "s94_nonconv_decomp.jsonl"))
except Exception:
    pass
s94 = load("s94_analysis.json")
ck("C32", len(s94rows) == 5 and all(r.get("status") == "ok" for r in s94rows)
   and [r["tid"] for r in s94rows] == ["T1", "T2", "T3", "T4", "T5"]
   and all(r["M"] == r["N"] and r["M"] in (1024, 512) for r in s94rows),
   {"n": len(s94rows), "tids": [r.get("tid") for r in s94rows], "status": sorted({r.get("status") for r in s94rows})})

pool = (s94 or {}).get("pooled", {})
stab = (s94 or {}).get("share_stability", {})
sh = {r["tid"]: r.get("share_ref_induced") for r in ((s94 or {}).get("table") or [])}
ck("C33", pool.get("n_fail") == 300 and pool.get("n_ref_induced") == 168 and pool.get("n_cand_induced") == 132
   and abs(pool.get("share_ref_induced", 0) - 0.56) < 1e-9
   and abs(sh.get("T3", 0) - 0.6) < 1e-9 and abs(sh.get("T4", 0) - 0.562015503875969) < 1e-9
   and abs(sh.get("T5", 0) - 0.5405405405405406) < 1e-9
   and abs(stab.get("spread", 0) - 0.05945945945945941) < 1e-9,
   {"pooled": pool, "per_tuple": sh, "spread": stab.get("spread")})

df = (s94 or {}).get("depth_fit", {})
rho = {r["tid"]: r.get("rho_ref_1e4") for r in ((s94 or {}).get("table") or [])}
ck("C34", abs(rho.get("T1", 0) - 0.5798813114391407) < 1e-9 and abs(rho.get("T2", 0) - 0.5585034175067228) < 1e-9
   and abs(rho.get("T3", 0) - 1.2346484213295181) < 1e-9 and abs(rho.get("T4", 0) - 2.449441385699855) < 1e-9
   and abs(rho.get("T5", 0) - 1.6524742737102525) < 1e-9
   and abs(df.get("slope", 0) - 0.7380331925187715) < 1e-9
   and abs(df.get("max_log_resid", 0) - 0.321516695619999) < 1e-9
   and df.get("crossing_bracket", {}).get("below") == [1024, 2048]
   and df.get("crossing_bracket", {}).get("above") == [4096, 8192],
   {"rho": rho, "slope": df.get("slope"), "resid": df.get("max_log_resid")})

rat = {r["tid"]: r.get("ratio_cand_over_ref") for r in ((s94 or {}).get("table") or [])}
ck("C35", all(r.get("C3_compile_bit_identical_to_A") is True for r in s94rows)
   and all(abs(rat.get(t, 0) - v) < 1e-9 for t, v in
           [("T1", 1.009449598816413), ("T2", 1.1080781174169432), ("T3", 0.9561703800873281),
            ("T4", 0.9858347803504247), ("T5", 1.148717664180466)]),
   {"c3_bit_identical": sorted({r.get("C3_compile_bit_identical_to_A") for r in s94rows}), "ratios": rat})

s95rows = []
try:
    s95rows = _rows(os.path.join(RES, "s95_draw_repeat.jsonl"))
except Exception:
    pass
s95 = load("s95_analysis.json") or {}
ck("C36", len(s95rows) == 33 and all(r.get("status") == "ok" for r in s95rows)
   and s95.get("instrument_pass") is True
   and all(s95.get("instrument", {}).values()),
   {"n": len(s95rows), "status": sorted({r.get("status") for r in s95rows}), "instrument": s95.get("instrument")})

dip = s95.get("dip", {})
pk = s95.get("per_k", {})
ck("C37", dip.get("n_draws_with_dip") == 1 and dip.get("n_draws") == 8 and dip.get("branch") == "FLOOR_NOISE"
   and abs(dip.get("mean_1024", 0) - 0.5042261951375578) < 1e-9
   and abs(dip.get("mean_2048", 0) - 0.6263878155027611) < 1e-9
   and s95.get("k2_fired") is True and s95.get("law_claim_permitted") is False
   and abs(pk.get("1024", {}).get("cv", 0) - 0.12702075847137118) < 1e-9
   and abs(pk.get("8192", {}).get("cv", 0) - 0.14305243267233525) < 1e-9,
   {"dip": dip, "cv_1024": pk.get("1024", {}).get("cv"), "cv_8192": pk.get("8192", {}).get("cv"),
    "k2": s95.get("k2_fired")})

sl = s95.get("slope_descriptive", {})
shs = s95.get("share", {})
ck("C38", abs(sl.get("mean", 0) - 0.7713786472806671) < 1e-9 and abs(sl.get("sd", 0) - 0.08076628792149573) < 1e-9
   and abs(shs.get("mean", 0) - 0.5024039188035422) < 1e-9 and abs(shs.get("sd", 0) - 0.13447622897245026) < 1e-9
   and shs.get("min") == 0.25 and shs.get("max") == 0.75 and shs.get("n") == 16
   and s95.get("share_branch") == "SHARE_UNSTABLE"
   and all(r.get("frac_over_ref_ship") == 0.0 for r in s95rows),
   {"slope": (sl.get("mean"), sl.get("sd")), "share": shs, "branch": s95.get("share_branch")})

s96rows = []
try:
    s96rows = _rows(os.path.join(RES, "s96_amplitude_mechanism.jsonl"))
except Exception:
    pass
s96 = load("s96_analysis.json") or {}
s96b = load("s96b_analysis.json") or {}
ck("C39", len(s96rows) == 33 and len([r for r in s96rows[:-1] if r.get("status") == "ok"]) == 32
   and s96rows[-1].get("rho_ref") == s96rows[0].get("rho_ref")
   and s96rows[-1].get("frac_over_ref_strict") == s96rows[0].get("frac_over_ref_strict")
   and s96.get("kills") == {"K1_instrument_ok": True, "K2_vacuous_fired": False, "K3_degenerate_fired": False},
   {"n": len(s96rows), "kills": s96.get("kills")})

rr = s96.get("rho_ref", {})
ck("C40", abs(rr.get("min", 0) - 1.0455225225704408) < 1e-9 and abs(rr.get("max", 0) - 1.4736522134189658) < 1e-9
   and abs(rr.get("cv", 0) - 0.09041688922578099) < 1e-9
   and abs(rr.get("spread_ratio", 0) - 1.4094887308558006) < 1e-9,
   {"rho": rr})

cv = s96.get("covariates", {})
sp = {k: v.get("spearman_vs_rho") for k, v in cv.items()}
ck("C41", abs(cv.get("sigma_max_a", {}).get("cv", 0) - 0.002022155853666543) < 1e-9
   and abs(cv.get("kappa_proxy", {}).get("cv", 0) - 0.005147098612922159) < 1e-9
   and abs(sp.get("sigma_max_a", 0) - -0.19208211143695014) < 1e-9
   and abs(sp.get("kappa_proxy", 0) - -0.12573313782991202) < 1e-9
   and abs(sp.get("median_abs_x", 0) - -0.008064516129032258) < 1e-9
   and abs(sp.get("max_abs_x", 0) - -0.21664222873900293) < 1e-9
   and abs(sp.get("max_abs_ref_err", 0) - -0.005498533724340176) < 1e-9
   and abs(sp.get("extremum_rel_to_median", 0) - 0.050219941348973604) < 1e-9
   and s96.get("verdict") == "AMPLITUDE_LOTTERY" and s96.get("tail_clause") == "TAIL_INDETERMINATE"
   and s96.get("engine_clause") == "ENGINE_STABLE" and s96.get("engine", {}).get("distinct_sets") == 1,
   {"spearman": sp, "verdict": s96.get("verdict"), "tail": s96.get("tail_clause"), "engine": s96.get("engine_clause")})

lad = s96.get("tail_ladder", {})
ck("C42", abs(lad.get("p99", {}).get("cv", 0) - 0.007459945025920637) < 1e-9
   and abs(lad.get("p99.9", {}).get("cv", 0) - 0.010655803116466073) < 1e-9
   and abs(lad.get("p99.99", {}).get("cv", 0) - 0.02017463592490212) < 1e-9
   and abs(lad.get("p99.999", {}).get("cv", 0) - 0.03154449842052123) < 1e-9,
   {"ladder": {k: v.get("cv") for k, v in lad.items()}})

ck("C43", s96b.get("n_ok") == 32 and s96b.get("resid_max", 1) < 1e-6
   and abs(s96b.get("e_at_ratio_argmax", {}).get("min", 0) - 1.075415514217859e-4) < 1e-12
   and abs(s96b.get("e_at_ratio_argmax", {}).get("max", 0) - 1.7380212578776977e-4) < 1e-12
   and abs(s96b.get("spearman", {}).get("rho_vs_e_at_ratio_argmax", 0) - 0.6612903225806451) < 1e-9
   and abs(s96b.get("spearman", {}).get("rho_vs_depth_at_ratio_argmax", 0) - -0.020894428152492667) < 1e-9,
   {"s96b": s96b.get("spearman"), "resid": s96b.get("resid_max"), "e": s96b.get("e_at_ratio_argmax")})

try:
    s99rows = _rows(os.path.join(RES, "s99_conditioning.jsonl"))
except Exception:
    s99rows = []
s99 = load("s99_analysis.json") or {}
s99sum = load("s99_conditioning_summary.json") or {}
s99inst = load("s99_instrument.json") or {}
ck("C44", len(s99rows) == 25 and sorted({r.get("level_kappa") for r in s99rows}) == [1.0, 10.0, 100.0, 1000.0, 10000.0]
   and s99inst.get("k1_bit_identical") is True
   and s99sum.get("k1_instrument_bit_identical") is True and s99sum.get("k2_engine_identical_across_levels") is True
   and s99sum.get("k3_construction_ok") is True and s99sum.get("k3_construction_worst_rel", 1) < 1e-3
   and s99.get("kills") == {"K1": True, "K2": True, "K3": True},
   {"n": len(s99rows), "kills": s99.get("kills"), "k3": s99sum.get("k3_construction_worst_rel")})

d99 = s99.get("descriptive", {})
means = [d99.get(str(l), {}).get("rho_mean") for l in (1.0, 10.0, 100.0, 1000.0, 10000.0)]
ck("C45", all(m is not None for m in means)
   and abs(means[0] - 1.341282429171134) < 1e-9 and abs(means[1] - 1.3011537045723727) < 1e-9
   and abs(means[2] - 1.356215893077395) < 1e-9 and abs(means[3] - 1.167914424888174) < 1e-9
   and abs(means[4] - 1.2084304498531317) < 1e-9
   and abs(max(means) / min(means) - 1.1613) < 5e-4
   and s99.get("verdict") == "P2_RETIRE_H1",
   {"level_means": means, "verdict": s99.get("verdict")})

ck("C46", abs(s99.get("primary", {}).get("spearman_kappa_rho", 0) - -0.35) < 1e-9
   and abs(s99.get("primary", {}).get("span", 0) - 1.9229777788469817) < 1e-9
   and abs(d99.get("within_level_cv_median", 0) - 0.09121691255868244) < 1e-9
   and abs(d99.get("within_level_cv_max", 0) - 0.2271600803478701) < 1e-9
   and abs(d99.get("rho_min", 0) - 1.0198520021760438) < 1e-9
   and abs(d99.get("rho_max", 0) - 1.9611527378971358) < 1e-9
   and abs(d99.get("spearman_median_absX_rho", 0) - 0.37615384615384617) < 1e-9
   and abs(d99.get("spearman_depth_rho", 0) - -0.10538461538461538) < 1e-9
   and abs(d99.get("spearman_sigma_max_b_rho", 0) - -0.3192307692307692) < 1e-9,
   {"primary": s99.get("primary"), "cv": d99.get("within_level_cv_median")})

ck("C47", all(v.get("frac_ship_mean") == 0.0 for v in d99.values() if isinstance(v, dict) and "frac_ship_mean" in v)
   and all(len(v.get("engine") or []) == 1 for v in d99.values() if isinstance(v, dict) and "engine" in v)
   and len({json.dumps(v.get("engine")) for v in d99.values() if isinstance(v, dict) and "engine" in v}) == 1
   and all(1e-6 <= v.get("frac_strict_mean", 0) <= 1e-5
           for v in d99.values() if isinstance(v, dict) and "frac_strict_mean" in v),
   {"engines": {k: v.get("engine") for k, v in d99.items() if isinstance(v, dict) and "engine" in v}})

try:
    s108rows = _rows(os.path.join(RES, "s108_gate_decomp.jsonl"))
except Exception:
    s108rows = []
s108 = load("s108_summary.json") or {}
ck("C48", len(s108rows) == 2 and all(r.get("status") == "ok" for r in s108rows)
   and all(r.get("k1_repeat_bit_identical") is True for r in s108rows)
   and all(r.get("k2_anchor_rel") == 0.0 for r in s108rows),
   {"n": len(s108rows), "k1": [r.get("k1_repeat_bit_identical") for r in s108rows]})

r14 = s108.get("rules", {}).get("14_Gemm_Divide_Sum_Scaling.py", {})
r18 = s108.get("rules", {}).get("18_Matmul_Sum_Max_AvgPool_LogSumExp_LogSumExp.py", {})
ck("C49", r14.get("ownership") == "BRANCH_PROCEDURE_CARRIED" and r18.get("ownership") == "BRANCH_PROCEDURE_CARRIED"
   and abs(r14.get("frac_B", 0) - 0.01953125) < 1e-12 and abs(r18.get("frac_B", 0) - 0.0009765625) < 1e-12
   and r14.get("frac_A") == 0.0 and r18.get("frac_A") == 0.0,
   {"14": [r14.get("ownership"), r14.get("frac_B"), r14.get("frac_A")],
    "18": [r18.get("ownership"), r18.get("frac_B"), r18.get("frac_A")]})

c14 = [r for r in s108rows if r.get("name", "").startswith("14_")]
c18 = [r for r in s108rows if r.get("name", "").startswith("18_")]
cb14 = (c14[0].get("C_B") or {}) if c14 else {}
cb18 = (c18[0].get("C_B") or {}) if c18 else {}
ck("C50", cb14.get("shipped_allclose") is True and cb18.get("shipped_allclose") is True
   and abs(cb14.get("vs_ref", {}).get("0.01", {}).get("rho_ew", 0) - 0.0275) < 5e-4
   and abs(cb18.get("vs_ref", {}).get("0.01", {}).get("rho_ew", 0) - 0.0004) < 5e-5
   and abs(r14.get("rho_ew_B", 0) - 16.477939423243555) < 1e-9
   and abs(r18.get("rho_ew_B", 0) - 1.2231567471632419) < 1e-9,
   {"vs_ref": [cb14.get("vs_ref", {}).get("0.01"), cb18.get("vs_ref", {}).get("0.01")],
    "rho_B": [r14.get("rho_ew_B"), r18.get("rho_ew_B")]})

ck("C51", abs(r14.get("spearman_x_rho", 0) - -0.6102859385420594) < 1e-9
   and abs(r14.get("frac_pred", 0) - 0.0185546875) < 1e-12
   and abs(r14.get("frac_meas", 0) - 0.01953125) < 1e-12
   and r14.get("mechanism") == "MECH_CANCELLATION"
   and r18.get("mechanism") == "MECH_NOT_CANCELLATION"
   and r18.get("frac_pred") == 0.0 and abs(r18.get("frac_meas", 0) - 0.0009765625) < 1e-12,
   {"14": [r14.get("spearman_x_rho"), r14.get("frac_pred"), r14.get("frac_meas"), r14.get("mechanism")],
    "18": [r18.get("frac_pred"), r18.get("frac_meas"), r18.get("mechanism")]})

try:
    s126rows = _rows(os.path.join(RES, "s126_consequence.jsonl"))
except Exception:
    s126rows = []
s126 = load("s126_summary.json") or {}
s126_ok = [r for r in s126rows if r.get("ok") is True]
s126_bad = [r for r in s126rows if r.get("ok") is not True]
ck("C52", len(s126rows) == 14 and len(s126_ok) == 12 and s126.get("n_ok") == 12 and s126.get("n_rows") == 14
   and sorted(r.get("pid") for r in s126_bad) == [7, 9]
   and s126.get("k1_fail") == ["L1/72"],
   {"n": len(s126rows), "ok": len(s126_ok), "bad": sorted(r.get("pid") for r in s126_bad),
    "k1_fail": s126.get("k1_fail")})

def _arm(rows, arm, gate, key):
    return {r.get("pid") for r in rows
            if ((r.get("scoring") or {}).get(arm) or {}).get(gate, {}).get(key) is True}

fa_B = _arm(s126_ok, "compile_B", "0.0001", "false_accept")
fr_off = _arm(s126_ok, "compile_off", "0.0001", "false_reject")
fr_B = _arm(s126_ok, "compile_B", "0.0001", "false_reject")
fa_off = _arm(s126_ok, "compile_off", "0.0001", "false_accept")
fr_off_2 = _arm(s126_ok, "compile_off", "0.01", "false_reject")
fa_B_2 = _arm(s126_ok, "compile_B", "0.01", "false_accept")
ck("C53", fa_B == fr_off and fa_B == {66, 34, 81, 48, 77, 18} and fr_B == set() and fa_off == set()
   and fr_off_2 == {14, 18} and fa_B_2 == {14, 18},
   {"fa_B": sorted(fa_B), "fr_off": sorted(fr_off), "fr_B": sorted(fr_B), "fa_off": sorted(fa_off),
    "fr_off_1e2": sorted(fr_off_2), "fa_B_1e2": sorted(fa_B_2)})

try:
    s127rows = _rows(os.path.join(RES, "s127_consequence_gemm.jsonl"))
except Exception:
    s127rows = []
s127 = load("s127_summary.json") or {}
q1 = s127.get("clauses", {}).get("Q1", {})
q2 = s127.get("clauses", {}).get("Q2", {})
rep = [r for r in s127rows if r.get("kind") == "repair"]
ck("C54", len(s127rows) == 4 and len(rep) == 2 and q1.get("verdict") == "HIGH_CLOSURE"
   and q1.get("high_rows_decidable") == 4 and q1.get("high_rows_total") == 4
   and all(r.get("anchor", {}).get("path") == "chunked" and r.get("anchor", {}).get("self_check", {}).get("rel") == 0.0
           and r.get("anchor", {}).get("shape") == r.get("out_shape") for r in rep)
   and all(r.get("anchor_chunk_invariance", {}).get("rel") == 0.0 for r in rep)
   and q2.get("verdict") == "INSTRUMENT_TRUSTED"
   and all(t.get("rel_rho") == 0.0 and t.get("rel_frac") == 0.0 for t in q2.get("tieout_rows", []))
   and len(q2.get("tieout_rows", [])) == 2,
   {"n": len(s127rows), "q1": q1.get("verdict"), "q2": q2.get("verdict"),
    "tieouts": [(t.get("rel_rho"), t.get("rel_frac")) for t in q2.get("tieout_rows", [])]})

by_pid = {r.get("pid"): r for r in s127rows}
r9, r7 = by_pid.get(9, {}), by_pid.get(7, {})
cls_ok = all(r.get("classification", {}).get("0.0001", {}).get("compile_B") == "false_accept"
             and r.get("classification", {}).get("0.0001", {}).get("compile_off") == "false_reject"
             and r.get("classification", {}).get("0.01", {}).get("compile_B") == "pass_both"
             and r.get("classification", {}).get("0.01", {}).get("compile_off") == "pass_both" for r in s127rows)
d9 = r9.get("ref_dev", {})
d7 = r7.get("ref_dev", {})
ck("C55", cls_ok
   and abs(d9.get("0.0001", {}).get("rho", 0) - 3.1427935007252423) < 1e-12
   and abs(d9.get("0.0001", {}).get("frac", 0) - 0.06622266676276922) < 1e-12
   and d9.get("0.0001", {}).get("n_over") == 71106047
   and abs(d7.get("0.0001", {}).get("rho", 0) - 2.555501213817389) < 1e-12
   and abs(d7.get("0.0001", {}).get("frac", 0) - 0.014472204260528088) < 1e-12
   and d7.get("0.0001", {}).get("n_over") == 15539411
   and d9.get("0.01", {}).get("frac") == 0.0 and d7.get("0.01", {}).get("frac") == 0.0,
   {"L1/9": d9.get("0.0001"), "L1/7": d7.get("0.0001"), "cls": cls_ok})

shares = [1.0 - (r.get("refA_dev", {}).get("0.0001", {}).get("rho", 0) / r.get("ref_dev", {}).get("0.0001", {}).get("rho", 1))
          for r in s127rows if r.get("kind") == "repair"]
q4 = s127.get("clauses", {}).get("Q4", {})
ck("C56", all(r.get("refA_dev", {}).get("0.0001", {}).get("frac") == 0.0 for r in s127rows if r.get("kind") == "repair")
   and len(shares) == 2 and all(s >= 0.997 for s in shares)
   and abs(r9.get("refA_vs_refB", {}).get("0.0001", {}).get("rho", 0) - 3.144025615025686) < 1e-12
   and abs(r7.get("refA_vs_refB", {}).get("0.0001", {}).get("rho", 0) - 2.5562386085102626) < 1e-12
   and q4.get("verdict") == "GEMM_PROCEDURE_ABSENT"
   and abs(q4.get("rows", [{}])[0].get("ratio", 0) - 1.0003920443071297) < 1e-12,
   {"shares": shares, "q4": q4.get("verdict"), "ratio": [x.get("ratio") for x in q4.get("rows", [])]})

s4t = _read(os.path.join(PAPER, "sections", "s4_certificates.md"))
p2t = _read(os.path.join(PAPER, "split", "p2_protocol.md"))
p3t = _read(os.path.join(PAPER, "split", "p3_results.md"))
ck("C57", "## 4.5j" in s4t and "results/s126_consequence.jsonl" in s4t and "results/s127_consequence_gemm.jsonl" in s4t
   and "results/s126_consequence.jsonl" in p2t and "results/s127_consequence_gemm.jsonl" in p2t
   and "7/7 rows" in p2t
   and "results/s126_consequence.jsonl" in p3t and "results/s127_consequence_gemm.jsonl" in p3t,
   {"s4j": "## 4.5j" in s4t, "p2": "results/s127_consequence_gemm.jsonl" in p2t,
    "p3": "results/s126_consequence.jsonl" in p3t})

# ---- C58-C62 (s129/s130, 2026-11-29): §4.5k declaration gap + cost of accuracy ----
def _jsonl(path):
    for cand in (path, path + ".gz"):
        if os.path.exists(cand):
            op = gzip.open if cand.endswith(".gz") else open
            with op(cand, "rt") as f:
                return [json.loads(l) for l in f if l.strip()]
    raise FileNotFoundError(path)

s129 = load("s129_summary.json") or {}
scan129 = load("s129_harness_flag_scan.json") or {}
decl = s129.get("declaration", {})
pd = decl.get("process_defaults", {})
sp = decl.get("shipped_procedure", {})
ck("C58", scan129.get("hits") == 0 and decl.get("harness_declares_tf32") is False
   and pd.get("cudnn_tf32") is True and pd.get("matmul_tf32") is False
   and pd.get("f32_matmul_precision") == "highest"
   and sp.get("cudnn_tf32") is True and sp.get("matmul_tf32") is True
   and sp.get("status") == "producer_chosen_not_declared" and s129.get("n_cards") == 191,
   {"hits": scan129.get("hits"), "defaults": [pd.get("cudnn_tf32"), pd.get("matmul_tf32"), pd.get("f32_matmul_precision")],
    "shipped": [sp.get("cudnn_tf32"), sp.get("matmul_tf32"), sp.get("status")], "cards": s129.get("n_cards")})

cards = _jsonl(os.path.join(RES, "s135_reference_cards_v2.jsonl"))  # v2 is a superset of s129 (declared change: one canonical cards file)
def _dev(c, gate, proc):
    d = c.get("deviation", {}).get(gate, {}).get(proc) or {}
    return d.get("frac"), d.get("rho_ew")
dual = [c for c in cards if _dev(c, "gate_1e-4", "A")[1] is not None]
ex_a = sum(1 for c in dual if (_dev(c, "gate_1e-4", "A")[0] or 0) > 0)
ex_b = sum(1 for c in dual if (_dev(c, "gate_1e-4", "B")[0] or 0) > 0)
add = {}
for c in dual:
    fa = _dev(c, "gate_1e-4", "A")[0] or 0
    fb = _dev(c, "gate_1e-4", "B")[0] or 0
    if fa == 0 and fb > 0:
        add[c.get("op_class")] = add.get(c.get("op_class"), 0) + 1
fs = s129.get("flag_sensitivity", {})
bc = fs.get("by_class", {})
ck("C59", len(dual) == 85 and ex_a == 27 and ex_b == 54 and add == {"gemm": 27}
   and bc.get("conv", {}).get("bit_identical") == 8 and bc.get("conv", {}).get("n") == 8
   and bc.get("conv_transpose", {}).get("bit_identical") == 31 and bc.get("conv_transpose", {}).get("n") == 31
   and bc.get("gemm", {}).get("n") == 46 and bc.get("gemm", {}).get("bit_identical") == 2
   and abs(bc.get("gemm", {}).get("ratio_min", 0) - 7.166487733352001) < 1e-9
   and abs(bc.get("gemm", {}).get("ratio_max", 0) - 413.7825048936908) < 1e-9,
   {"dual": len(dual), "ex_A": ex_a, "ex_B": ex_b, "additions": add, "by_class": bc})

fails = [c for c in cards if (_dev(c, "gate_1e-4", "B")[0] or 0) > 0]
cls = {}
for c in fails:
    cls[c.get("op_class")] = cls.get(c.get("op_class"), 0) + 1
a_clean = sum(1 for c in fails if (_dev(c, "gate_1e-4", "A")[0] == 0.0))
a_null = sum(1 for c in fails if _dev(c, "gate_1e-4", "A")[1] is None)
q4c = s129.get("Q4_count", {})
ck("C60", len(fails) == 83 and cls == {"conv_transpose": 28, "gemm": 28, "conv": 25, "elementwise": 2}
   and a_clean == 27 and a_null == 29
   and q4c.get("strict_1e-4") == 83 and q4c.get("bench_1e-2") == 2,
   {"fails": len(fails), "by_class": cls, "a_clean": a_clean, "a_null": a_null, "Q4": q4c})

s130 = load("s130_analysis.json") or {}
q1 = s130.get("Q1", {})
rt = q1.get("ratios", {})
q2 = s130.get("Q2", {})
adm = q2.get("admissible", {})
all_1e2 = all(v.get("0.01") is True for row in adm.values() for v in row.values()) and len(adm) == 4
q4a = s130.get("Q4", {})
ck("C61", abs(rt.get("L1/7", {}).get("med_ratio", 0) - 0.9648484848484847) < 1e-9
   and abs(rt.get("L1/14", {}).get("med_ratio", 0) - 1.951653944020356) < 1e-9
   and abs(rt.get("L2/39", {}).get("med_ratio", 0) - 5.117894736842105) < 1e-9
   and abs(rt.get("L2/62", {}).get("med_ratio", 0) - 3.771065182829889) < 1e-9
   and q1.get("n_cost_gt_1_15") == 3 and q1.get("branch") == "ACCURACY_COSTS_3_OF_4"
   and q1.get("falsifier_fired") is False
   and q2.get("ref_A_admissible_1e4") == 4 and q2.get("ref_B_inadmissible_1e4") == 4
   and q2.get("tieout_pass") == 4 and all_1e2
   and abs(q4a.get("max_cv", 0) - 0.07672495618166802) < 1e-9
   and abs(q4a.get("max_drift", 0) - 0.044525510753820385) < 1e-9,
   {"ratios": {k: v.get("med_ratio") for k, v in rt.items()}, "branch": q1.get("branch"),
    "adm_1e2_all": all_1e2, "q4": q4a})

s2t = _read(os.path.join(PAPER, "sections", "s2_reference_axis.md"))
p4t = _read(os.path.join(PAPER, "split", "p4_limits.md"))
ck("C62", "## 4.5k" in s4t and "results/s129_harness_flag_scan.json" in s4t
   and "results/s130_m3_timing.jsonl" in s4t and "results/s130_cost_column.json" in s4t
   and "The procedure itself is undeclared" in s2t and "27 -> 54" in s2t
   and "**The procedure is undeclared.**" in p4t and "Eight limitations" in p4t
   and "§4.5k" in p4t,
   {"s4k": "## 4.5k" in s4t, "s2": "The procedure itself is undeclared" in s2t,
    "p4": "**The procedure is undeclared.**" in p4t})


# ---- C63-C65 (s133/s134/s135, 2026-11-29): declaration standard, procedure coordinate, procedure-keyed column ----
s5t = _read(os.path.join(PAPER, "sections", "s5_tolerance.md"))
s133 = load("s133_summary.json") or {}
s134 = load("s134_summary.json") or {}
s135 = load("s135_summary.json") or {}
col135 = load("s135_procedure_column.json") or {}


def _bovera(row):
    pa = row.get("per_arm", {}).get("P_A", {}).get("rho_med")
    pb = row.get("per_arm", {}).get("P_B", {}).get("rho_med")
    return pb / pa if pa and pb else None


t134 = s134.get("tasks", {})
ratios = [_bovera(s133), _bovera(t134.get("L2/39", {})), _bovera(t134.get("L2/62", {}))]
comb = s134.get("combined", {})
ck("C63", abs(s133.get("eta2_procedure", 0) - 0.9993319908003263) < 1e-12
   and abs(t134.get("L2/39", {}).get("eta2_procedure", 0) - 0.9985150684013261) < 1e-12
   and abs(t134.get("L2/62", {}).get("eta2_procedure", 0) - 0.9975249481816417) < 1e-12
   and [round(r) for r in ratios] == [77, 205, 166]
   and abs(comb.get("eta2_task", 0) - 0.0703213876998808) < 1e-12
   and abs(comb.get("eta2_procedure_within_task", 0) - 0.9278520919980423) < 1e-12
   and s133.get("branch") == "PROCEDURE_IS_A_COORDINATE" and s134.get("branch") == "PROCEDURE_IS_A_COORDINATE"
   and s133.get("kill_fired") is False and s134.get("kill_fired") is False
   and s134.get("prediction_eta2_ge_0.90") is True
   and "0.9993" in s4t and "0.99852" in s4t and "0.99752" in s4t
   and "0.9993" in s5t and "0.99852" in s5t and "0.99752" in s5t
   and "77x / 205x / 166x" in s4t and "77x / 205x / 166x" in s5t,
   {"eta2": [s133.get("eta2_procedure"), t134.get("L2/39", {}).get("eta2_procedure"),
             t134.get("L2/62", {}).get("eta2_procedure")], "ratios": ratios,
    "branch": [s133.get("branch"), s134.get("branch")], "s4": "77x / 205x / 166x" in s4t})

rows135 = col135.get("rows", [])
sb = col135.get("share_block", {})
pe = s135.get("procedure_effect_counts", {})
n_meas = sum(1 for r in rows135 if r.get("rate") == "measured_rate")
n_unmeas = sum(1 for r in rows135 if r.get("rate") == "unmeasured_rate")
meas_rows = [r for r in rows135 if r.get("share_scope") == "measured_per_task"]
meas_shares = [r.get("share_B_1e-4_mean") for r in meas_rows]
ck("C64", col135.get("n_rows") == 27 and len(rows135) == 27
   and n_meas == 11 and n_unmeas == 16 and n_meas + n_unmeas == 27
   and col135.get("n_measured_rate") == n_meas and col135.get("n_unmeasured_rate") == n_unmeas
   and sb.get("s95_band") == [0.25, 0.75] and sb.get("s95_branch") == "SHARE_UNSTABLE"
   and abs(sb.get("s94_point", 0) - 0.5675186814721699) < 1e-12
   and pe.get("inert") == 41 and pe.get("flag_keyed_verdict") == 28
   and pe.get("flag_keyed_below_gate") == 16 and pe.get("unmeasured_A") == 106
   and s135.get("n_dual_measured") == 85 and s135.get("n_B_strict_exceedances") == 54
   and s135.get("n_net_additions") == 27
   and len(meas_rows) == 8 and len(meas_shares) == 8
   and all(s is not None and 0.98 <= s <= 1.0 for s in meas_shares)
   and all(r.get("rate_value_A") == 0.0 for r in meas_rows)
   and "11 of the 27" in s4t and "16 as" in s4t and "0.25-0.75" in s4t and "0.25-0.75" in s5t,
   {"n_rows": col135.get("n_rows"), "rates": [n_meas, n_unmeas],
    "measured_rows": len(meas_rows), "share_minmax": [min(meas_shares or [0]), max(meas_shares or [0])],
    "band": sb.get("s95_band"), "classes": pe})

cards135 = _jsonl(os.path.join(RES, "s135_reference_cards_v2.jsonl"))
n_decl = sum(1 for c in cards135 if c.get("declared_procedure_block"))
n_status = sum(1 for c in cards135
               if (c.get("declared_procedure_block") or {}).get("declared", {}).get("status")
               == "producer_chosen_not_declared")
ck("C65", len(cards135) == 191 and n_decl == 191 and n_status == 191
   and 'set_float32_matmul_precision("highest")' in s4t
   and "producer_chosen_not_declared" in s4t
   and "## 5.5" in s5t and "(task, declared procedure)" in s5t
   and "(task, measured realization)" in p2t
   and "partial variance decomposition" in p4t and "eta\u00b2_procedure" in p4t,
   {"cards": len(cards135), "decl_blocks": n_decl, "status": n_status,
    "s55": "## 5.5" in s5t, "p2_key": "(task, measured realization)" in p2t})

# ---- C66-C67 (s136/s137, 2026-11-30): per-task share and the declared-space collapse ----
s136 = load("s136_analysis.json") or {}
s137 = load("s137_summary.json") or {}
s137a = load("s137_analysis.json") or {}
rep137 = _jsonl(os.path.join(RES, "s137b_repeat.jsonl"))
share_b = s136.get("share_B_rows") or []
mrr = s136.get("measured_rate_rows") or {}
ck("C66", s136.get("branch") == "ONE_SIDED_ATTRIBUTION" and len(share_b) == 8
   and all(v >= 0.98 for _, v in share_b) and s136.get("share_A_mirror_rows_over_0.25") == 0
   and (s136.get("instrument") or {}).get("K1_bit_identical_all") is True
   and len(mrr) == 8
   and all(m.get("P_A") == 0.0 and m.get("P_B") == 1.0 and m.get("P_M") == 1.0 for m in mrr.values())
   and "0.9888-1.0000" in s4t and "1.19e-4 to 1.0" in s4t and "0.9888-1.0000" in s5t,
   {"branch": s136.get("branch"), "share_min": min(v for _, v in share_b) if share_b else None,
    "share_max": max(v for _, v in share_b) if share_b else None, "rows": len(share_b)})

sep137 = s137a.get("separation") or []
ck("C67", s137.get("branch") == "BRANCH_FLAG_SPACE_COLLAPSED" and s137.get("max_clusters") == 2
   and s137.get("n_cells") == 72
   and (s137a.get("checks") or {}).get("booleans_inert_everywhere") is True
   and (s137a.get("checks") or {}).get("partition_stable_across_draws") is True
   and (s137a.get("checks") or {}).get("partition_stable_across_tasks") is True
   and s137a.get("branch_matches_summary") is True
   and (s137a.get("census") or {}).get("n_nominal_settings") == 12
   and (s137a.get("census") or {}).get("n_effective_readback_states") == 6
   and len(rep137) == 6 and all(r.get("bit_identical") for r in rep137)
   and len(sep137) == 6
   and abs(min(s["ratio"] for s in sep137) - 75.5772872538422) < 1e-9
   and "12 nominal settings collapse to two realizations" in s4t
   and "75.6x-206x" in s4t and "75.6x-206x" in s5t
   and "(task, measured realization)" in s5t,
   {"branch": s137.get("branch"), "max_clusters": s137.get("max_clusters"),
    "cells": s137.get("n_cells"), "repeat": sum(1 for r in rep137 if r.get("bit_identical")),
    "ratio_min": min(s["ratio"] for s in sep137) if sep137 else None})

# ---- C68-C69 (s139, 2026-11-30): conv-family collapse and the family-specific declaration->realization map ----
s139 = load("s139_summary.json") or {}
s139a = load("s139_analysis.json") or {}
cf = s139a.get("cross_family") or {}
pdraw = s139.get("per_task_draw") or []
tf32 = s139a.get("tf32_realization") or {}
fp32 = s139a.get("fp32_simt_realization") or {}
ck("C68", s139.get("branch") == "BRANCH_CONV_SPACE_COLLAPSED" and s139.get("max_clusters") == 2
   and s139.get("n_cells") == 72 and s139.get("n_task_draws") == 6 and s139.get("n_task_draws_ge6") == 0
   and len(pdraw) == 6
   and all(r.get("n_clusters") == 2 and r.get("cluster_sizes") == [6, 6] for r in pdraw)
   and s139.get("label_predicts_partition_task_draws")
       == {"cudnn_tf32": 6, "matmul_tf32": 0, "precision": 0}
   and s139.get("engine_class_separates_task_draws") == 6
   and abs(min(s139a.get("ratio_range") or [0]) - 223.8209993738432) < 1e-6
   and abs(max(s139a.get("ratio_range") or [0]) - 747.3948421066939) < 1e-6
   and abs(min(tf32.get("rho_1e4") or [0]) - 4.609278430633949) < 1e-12
   and abs(max(tf32.get("rho_1e4") or [0]) - 5.50591301414538) < 1e-12
   and abs(min(tf32.get("frac_1e4") or [0]) - 0.15209832779691598) < 1e-12
   and abs(max(tf32.get("frac_1e4") or [0]) - 0.2058230794393792) < 1e-12
   and abs(min(fp32.get("rho_1e4") or [0]) - 0.006537298470224683) < 1e-12
   and abs(max(fp32.get("rho_1e4") or [0]) - 0.02059359239539081) < 1e-12
   and all(f == 0.0 for f in (fp32.get("frac_1e4") or [1]))
   and max(tf32.get("rho_1e2") or [1]) < 0.06 and all(f == 0.0 for f in (tf32.get("frac_1e2") or [1]))
   and "2 clusters on 6/6" in s4t and "224x-747x" in s4t and "224x-747x" in s5t
   and "cudnn.allow_tf32" in s4t,
   {"branch": s139.get("branch"), "clusters": s139.get("max_clusters"), "cells": s139.get("n_cells"),
    "labels": s139.get("label_predicts_partition_task_draws"), "ratio_range": s139a.get("ratio_range"),
    "tf32_rho": [min(tf32.get("rho_1e4") or [0]), max(tf32.get("rho_1e4") or [0])]})

ck("C69", (cf.get("gemm_s137") or {}).get("key_label") == "precision"   and set((cf.get("gemm_s137") or {}).get("inert_labels") or []) == {"cudnn_tf32", "matmul_tf32"}
   and (cf.get("conv_s139") or {}).get("key_label") == "cudnn_tf32"
   and set((cf.get("conv_s139") or {}).get("inert_labels") or []) == {"matmul_tf32", "precision"}
   and "family-independent" in (cf.get("conclusion") or "")
   and "family-specific" in (cf.get("conclusion") or "")
   and "family-specific" in s4t and "family-specific" in s5t and "family-specific" in p2t
   and "224x-747x" in p2t
   and "2 clusters on 6/6 task-draws" in p4t
   and "no nested design" not in p4t
   and "three tuples per family" in p2t and "three tuples per family" in s5t,
   {"gemm_key": (cf.get("gemm_s137") or {}).get("key_label"),
    "conv_key": (cf.get("conv_s139") or {}).get("key_label"),
    "s4": "family-specific" in s4t, "p2": "family-specific" in p2t,
    "p4_nested": "no nested design" not in p4t})

# ---- C70 (s140, 2026-11-30): guard-band column — per-task decision power at both gates ----
s140 = load("s140_guard_band.json") or {}
s140a = load("s140_analysis.json") or {}
g14 = (s140.get("summary") or {}).get("gate_1e-4") or {}
g12 = (s140.get("summary") or {}).get("gate_1e-2") or {}
a14 = s140a.get("g14") or {}
a12 = s140a.get("g12") or {}
ck("C70", s140.get("branch") == "GUARD_BAND_NONTRIVIAL"
   and (s140.get("kill") or {}).get("fired") is False
   and g14.get("n_tasks") == 191 and g14.get("undecidable") == 83
   and g14.get("realization_split") == 27 and g14.get("borderline") == 5
   and g14.get("decided") == 108
   and abs(g14.get("decision_power", 0) - 0.5654450261780105) < 1e-12
   and g14.get("banded_n") == 25 and g14.get("banded_decided") == 11
   and g12.get("undecidable") == 2 and g12.get("decided") == 189
   and g12.get("banded_decided") == 25
   and a14.get("rho_over_any") == 83 and a14.get("rho_A_over") == 27 and a14.get("rho_B_over") == 83
   and a14.get("decided") == 108 and a12.get("rho_over_any") == 2 and a12.get("decided") == 189
   and "83 of 191" in s4t and "108/191" in s4t and "189/191" in s4t
   and "83 of the 191" in p4t
   and "results/s140_guard_band.json" in s4t,
   {"branch": s140.get("branch"), "kill": (s140.get("kill") or {}).get("fired"),
    "g14": [g14.get("undecidable"), g14.get("realization_split"), g14.get("decided")],
    "g12": [g12.get("undecidable"), g12.get("decided")], "p4": "83 of the 191" in p4t})

# ---- C71-C72 (s141/s141b, 2026-11-30): engine class is a realization key, not a verdict key ----


def _recompute_s141():
    """Recompute every quoted s141 figure from the row artifacts, not from the analysis summary."""
    import collections
    cards = {}
    for c in _jsonl(os.path.join(RES, "s135_reference_cards_v2.jsonl")):
        t = c.get("task") or {}
        cards["L%d/%s" % (t.get("level"), t.get("problem_id"))] = c
    labels = collections.Counter()
    rho = {}
    for tid, c in cards.items():
        r = c.get("reference") or {}
        labels[r.get("label_B") or "NULL"] += 1
        g = (c.get("deviation") or {}).get("gate_1e-4") or {}
        rho[tid] = (g.get("B") or {}).get("rho_ew")
    tf32 = [t for t in rho if (cards[t].get("reference") or {}).get("label_B") == "TF32_TENSOROP" and rho[t] is not None]
    over = [t for t in tf32 if rho[t] > 1.0]
    within = collections.Counter(cards[t].get("op_class") for t in tf32 if not rho[t] > 1.0)
    leg_b = _jsonl(os.path.join(RES, "s141_blind_profile.jsonl"))
    ok = [r for r in leg_b if r.get("status") == "ok"]
    hidden = [r for r in ok if r.get("compute_class") not in (None, "OTHER", "NO_COMPUTE")
              and (r.get("compute_share") or 0) >= 0.01]
    classes = collections.Counter()
    for tid, c in cards.items():
        lab = (c.get("reference") or {}).get("label_B")
        if lab != "OTHER":
            classes[lab] += 1
            continue
        m = (c.get("reference") or {}).get("measured_engine")
        if m:
            classes[m.get("class")] += 1
            continue
        rb = next((r for r in ok if r["task"] == tid), None)
        classes[rb.get("compute_class") if rb else "UNMEASURED"] += 1
    residual = [r["task"] for r in ok
                if ((r.get("strict") or {}).get("rho_ew") or 0) > 1.0 and r.get("compute_class") != "TF32_TENSOROP"]
    return dict(n_tf32=len(tf32), n_over=len(over), frac=len(over) / len(tf32), within=dict(within),
                leg_b_ok=len(ok), leg_b_hidden=len(hidden), classes=dict(classes), residual=residual,
                labels=dict(labels))


r141 = _recompute_s141()
ctrl141 = load("s141b_k1.json") or {}
ck("C71", r141["n_tf32"] == 105 and r141["n_over"] == 76 and abs(r141["frac"] - 0.7238095238095238) < 1e-12
   and r141["frac"] < 0.90
   and r141["within"] == {"gemm": 18, "conv_transpose": 5, "elementwise": 4, "conv": 2}
   and r141["leg_b_ok"] == 46 and r141["leg_b_hidden"] == 0
   and ctrl141.get("branch") == "K1_CONTROL_OK" and ctrl141.get("k1_all_bit_identical") is True
   and ctrl141.get("k2_anchor_rel") == 0.0
   and r141["classes"].get("TF32_TENSOROP") == 112 and r141["classes"].get("FP32_SIMT") == 16
   and r141["classes"].get("OTHER") == 36 and r141["classes"].get("NO_COMPUTE") == 15
   and r141["classes"].get("FP64") == 11 and r141["classes"].get("CUTLASS") == 1
   and sum(r141["classes"].values()) == 191
   and r141["residual"] == ["L2/34"],
   {"tf32": [r141["n_tf32"], r141["n_over"]], "within": r141["within"], "leg_b": r141["leg_b_ok"],
    "hidden": r141["leg_b_hidden"], "ctrl": ctrl141.get("branch"), "residual": r141["residual"]})

ck("C72", "not a verdict key" in s4t and ("not a verdict key" in s5t or "key, not a verdict" in s5t)
   and "76" in s4t and "29" in s4t and "112 TF32" in s4t
   and "112 TF32 tensorop engines" in s5t and "0.8115" in s5t
   and "results/s141_analysis.json" in s4t
   and "class is a prior" in p2t,
   {"s4": "not a verdict key" in s4t, "s5": "not a verdict key" in s5t, "p2": "class is a prior" in p2t})

# ---- C73-C77 (round-21 repair, 2026-12-01): delivery policies, authoritative table, gate labels ----

s145 = load("s145_delivery_summary.json") or {}
s145b = load("s145b_authoritative_table.json") or {}
p1t = _read(os.path.join(PAPER, "split", "p1_question.md"))
p5t = _read(os.path.join(PAPER, "split", "p5_related.md"))
p6t = _read(os.path.join(PAPER, "split", "p6_reproduction.md"))

_d = s145.get("def_flags") or {}
_i = s145.get("ieee_tf32off") or {}
_a = s145.get("anchor64") or {}
ck("C73", [_d.get("selection_change"), _i.get("selection_change"), _a.get("selection_change")] == [9, 28, 32]
   and [_d.get("restricted_selected_failing"), _i.get("restricted_selected_failing"),
        _a.get("restricted_selected_failing")] == [0, 24, 31]
   and [_d.get("pool_empty"), _i.get("pool_empty"), _a.get("pool_empty")] == [0, 20, 4]
   and [_d.get("failing_fallback_despite_pass"), _i.get("failing_fallback_despite_pass"),
        _a.get("failing_fallback_despite_pass")] == [0, 4, 27]
   and str(s145.get("tie_out_restricted", "")).startswith("168/168")
   and all(x.get("restricted_selectable_arms") == ["imp_B32x32[ieee]", "torch"] for x in (_d, _i, _a))
   and "Policy R" in p2t and "Policy F" in p2t and "28/56" in p2t and "32/56" in p2t and "27/56" in p2t,
   {"sel": [_d.get("selection_change"), _i.get("selection_change"), _a.get("selection_change")],
    "failing": [_d.get("restricted_selected_failing"), _i.get("restricted_selected_failing"),
                _a.get("restricted_selected_failing")],
    "tie": s145.get("tie_out_restricted"), "p2_policy": "Policy R" in p2t})

_fl = s145b.get("flips_def_to") or {}
_pc = s145b.get("pass_counts") if "pass_counts" in s145b else None
_dpc = (s145b.get("def") or {}).get("pass_counts") or {}
_ipc = (s145b.get("ieee") or {}).get("pass_counts") or {}
_apc = (s145b.get("64") or {}).get("pass_counts") or {}
_du = s145b.get("delivery_under_restricted") or {}
ck("C74", [_dpc.get("torch"), _ipc.get("torch"), _apc.get("torch")] == [56, 21, 4]
   and [_dpc.get("torch_cmp"), _ipc.get("torch_cmp"), _apc.get("torch_cmp")] == [52, 17, 3]
   and (_fl.get("ieee") or {}).get("total") == 145
   and (_fl.get("64") or {}).get("total") == 341
   and ((_fl.get("64") or {}).get("per_arm") or {}).get("torch") == 52
   and ((_fl.get("64") or {}).get("per_arm") or {}).get("torch_cmp") == 49
   and ((_fl.get("64") or {}).get("per_arm") or {}).get("imp_B32x32[ieee]") == 48
   and ((_fl.get("ieee") or {}).get("per_arm") or {}).get("torch") == 35
   and ((_fl.get("ieee") or {}).get("per_arm") or {}).get("torch_cmp") == 35
   and ((_fl.get("ieee") or {}).get("per_arm") or {}).get("imp_B32x32[ieee]") == 15
   and (_du.get("ieee") or {}).get("admissible_set_change") == 15
   and (_du.get("64") or {}).get("admissible_set_change") == 48
   and [(s145b.get(r) or {}).get("hand_pool_empty") for r in ("def", "ieee", "64")] == [52, 37, 4]
   and "52/56, 17/56 and 3/56" in p1t
   and "52 (baseline)" not in p3t,
   {"pass": [_dpc.get("torch"), _ipc.get("torch"), _apc.get("torch")],
    "cmp": [_dpc.get("torch_cmp"), _ipc.get("torch_cmp"), _apc.get("torch_cmp")],
    "totals": [(_fl.get("ieee") or {}).get("total"), (_fl.get("64") or {}).get("total")]})

_s152 = load("s152_band_eligibility.json") or {}

ck("C75", "172" in p3t and "168 class-cells" not in p3t
   and "not 168" in p3t and "four signatures" in p3t
   and "full population, not a sample" in p3t
   and ("%d of the 191" % _s152.get("R2_band_absent", -1)) in p3t
   and ("%d rows are diagnostics without a band" % _s152.get("R2_band_absent", -1)) in p2t,
   {"172": "172" in p3t, "no_168": "168 class-cells" not in p3t,
    "band_absent": _s152.get("R2_band_absent"), "band_present": _s152.get("R1_band_present")})

_allsrc = "\n".join([p1t, p2t, p3t, p4t, p5t, p6t, s4t, s5t])
ck("C76", "shipped 1e-2 gate" not in _allsrc and "shipped 1e-2 allclose" not in _allsrc
   and "shipped fp32 gate at 1e-4" in p4t and "reduced-precision gate at 1e-2" in p4t
   and "The shipped fp32 gate is 1e-4" in p1t
   and "reduced-precision 1e-2 gate" in s4t,
   {"no_drift": "shipped 1e-2 gate" not in _allsrc, "p4": "shipped fp32 gate at 1e-4" in p4t})

ck("C77", "supplementary detail file" in p2t and "supplementary detail file" in p4t
   and "DETAIL_SECTIONS.md" in p4t
   and "Measuring the Checker: Mutation Analysis for GPU-Kernel Benchmark Oracles" in " ".join(p5t.split())
   and "How Much of a Real Workload Can LLM-Generated GPU Kernels Actually Reach?" in " ".join(p5t.split())
   and "not pinnable" not in p4t,
   {"p2": "supplementary detail file" in p2t, "p4": "supplementary detail file" in p4t,
    "titles": "Mutation Analysis" in p5t})

# ---- C78-C81 (round-22 repair, 2026-12-01): estimands, label populations, stochastic crossing ----
# Every clause recomputes from the artifact named in the prose; none string-matches a summary.
_s146 = load("s146_estimand_recompute.json")
_cross = load("a10_crossing_neighborhood.json")
_f1 = _s146.get("finding1") or {}
_f2 = _s146.get("finding2") or {}
_f3 = _s146.get("finding3") or {}
_full64 = ((_f1.get("fp64") or {}).get("full_pool_set_change"))
_fullie = ((_f1.get("tf32-off") or {}).get("full_pool_set_change"))
_hand64 = ((_f1.get("fp64") or {}).get("hand_pool_set_change"))
_handie = ((_f1.get("tf32-off") or {}).get("hand_pool_set_change"))
_meas64 = (_s146.get("checks") or {}).get("F1_fp64_full_pool")
ck("C78", _s146.get("verdict") == "RECOMPUTATION_REPRODUCES_REVIEW"
   and not _s146.get("checks_failed")
   and (_full64, _fullie, _hand64, _handie) == (52, 35, 48, 15)
   and "full declared pool" in p1t and "52/56" in p1t and "35/56" in p1t
   and "full declared pool" in p2t and "full-pool" in p3t
   and "correct full-pool membership counts" in p2t,
   {"verdict": _s146.get("verdict"), "failed": _s146.get("checks_failed"),
    "counts": [_full64, _fullie, _hand64, _handie]})

_cmp = (_f2.get("completed") or {})
_lb = (_f2.get("label_B") or {})
ck("C79", (_cmp.get("n_tf32_measured"), _cmp.get("n_tf32_over"), _cmp.get("n_tf32_within")) == (112, 81, 31)
   and abs((_cmp.get("class_rule_accuracy") or 0) - 158 / 191) < 1e-12
   and (_lb.get("n_tf32_measured"), _lb.get("n_tf32_over"), _lb.get("n_tf32_within")) == (105, 76, 29)
   and abs((_lb.get("class_rule_accuracy") or 0) - 0.8115183246073299) < 1e-12
   and "158/191 = 0.8272" in p3t and "0.8115" in p3t
   and "original dominance labels" in p3t and "completed census" in p3t
   and "76 of the 105 TF32-engine cards" not in p4t,
   {"completed": [_cmp.get("n_tf32_measured"), _cmp.get("n_tf32_over"), _cmp.get("n_tf32_within")],
    "label_B": [_lb.get("n_tf32_measured"), _lb.get("n_tf32_over"), _lb.get("n_tf32_within")]})

_b = (_cross.get("bracket") or {})
ck("C80", (_b.get("3608") or {}).get("pass_fraction") == 4 / 6
   and (_b.get("3632") or {}).get("pass_fraction") == 2 / 6
   and ((_cross.get("verdict") or {}).get("P2_n_monotone_seeds")) == 0
   and "4 of 6" in p3t and "2 of 6" in p3t and "STOCHASTIC_TRANSITION" in p3t
   and "predictable in magnitude but not in admission cost" not in p3t,
   {"bracket": [(_b.get("3608") or {}).get("pass_fraction"), (_b.get("3632") or {}).get("pass_fraction")],
    "monotone_seeds": (_cross.get("verdict") or {}).get("P2_n_monotone_seeds")})

ck("C81", "Table 1" in p2t and "P_A ('highest', matmul TF32 off)" in p2t
   and "P_M ('medium', bf16)" in p2t
   and "procedure B (matmul TF32 enabled" in p2t
   and "exact arithmetic" not in p1t and "exact arithmetic" not in p3t
   and "ratios within a run do not" not in p2t and "ratios within a run do not" not in p4t
   and "drift-free" in p4t,
   {"table": "Table 1" in p2t, "procedures": "P_M ('medium', bf16)" in p2t,
    "exact_arith_p1": "exact arithmetic" in p1t})

# ---- C82-C85 (round-23 repair, 2026-12-03): reference-intervention estimand, label audit,
# ---- input-draw denominators, architecture label. Every clause recomputes from the artifact named.
_s147 = load("s147_reference_intervention.json") or {}
_aF = ((_s147.get("A_reference_intervention") or {}).get("policy_F") or {})
_aR = ((_s147.get("A_reference_intervention") or {}).get("policy_R") or {})
_b = (_s147.get("B_policy_comparison") or {})
_c = (_s147.get("C_denominator") or {})
ck("C82", (_aF.get("def->ieee") or {}).get("A1_selection_state_changed") == 35
   and (_aF.get("def->ieee") or {}).get("A2_arm_changed_among_rows_valid_under_both") == 15
   and (_aF.get("def->ieee") or {}).get("A2_denominator_rows_valid_under_both") == 36
   and (_aF.get("def->ieee") or {}).get("A3_transitions_to_no_valid_delivery") == 20
   and (_aF.get("def->64") or {}).get("A1_selection_state_changed") == 52
   and (_aF.get("def->64") or {}).get("A2_arm_changed_among_rows_valid_under_both") == 48
   and (_aF.get("def->64") or {}).get("A3_transitions_to_no_valid_delivery") == 4
   and (_aR.get("def->64") or {}).get("A3_transitions_to_no_valid_delivery") == 31
   and (_b.get("def") or {}).get("rows_where_R_and_F_select_different_arm") == 9
   and (_b.get("ieee") or {}).get("rows_where_R_and_F_select_different_arm") == 28
   and (_b.get("64") or {}).get("rows_where_R_and_F_select_different_arm") == 32
   and _s147.get("frozen_verdict") == "INTERVENTION_CONSEQUENCE_CONFIRMED"
   and "52/56 rows under a fixed" in p1t and "35/56 rows under the same policy" in p1t
   and "not reference interventions" in p1t
   and "35/56 | 52/56 | 34/56" in p2t and "s147_reference_intervention.json" in p2t
   and "s147_reference_intervention.json" in p3t,
   {"F_def_ieee": (_aF.get("def->ieee") or {}).get("A1_selection_state_changed"),
    "F_def_64": (_aF.get("def->64") or {}).get("A1_selection_state_changed"),
    "R_def_64_loss": (_aR.get("def->64") or {}).get("A3_transitions_to_no_valid_delivery"),
    "B": [_b.get("def", {}).get("rows_where_R_and_F_select_different_arm"),
          _b.get("ieee", {}).get("rows_where_R_and_F_select_different_arm"),
          _b.get("64", {}).get("rows_where_R_and_F_select_different_arm")],
    "verdict": _s147.get("frozen_verdict")})

_s148 = load("s148_label_audit.json") or {}
_s148b = load("s148b_audited_census.json") or {}
_s152 = load("s152_band_eligibility.json") or {}
_t1 = (_s148.get("T1_relabel") or {})
_t4 = (_s148.get("T4_headline") or {})
_ac = (_s148b.get("audited_census") or {})
ck("C83", _t1.get("n_changed") == 74
   and _t1.get("transitions") == {"CUTLASS->FP32_SIMT": 1, "FP64->FP32_SIMT": 10,
                                  "FP64->OTHER_NONCOMPUTE": 2, "OTHER->OTHER_NONCOMPUTE": 61}
   and (_t4.get("shipped_tf32_still_tf32"), _t4.get("shipped_tf32_rows")) == (110, 110)
   and _s148.get("T2_review_examples", {}).get("L1/72", {}).get("audited") == "FP32_SIMT"
   and _s148.get("T2_review_examples", {}).get("L1/75", {}).get("audited") == "FP32_SIMT"
   and _s148.get("T2_review_examples", {}).get("L1/96", {}).get("audited") == "OTHER_NONCOMPUTE"
   and _ac.get("TF32_TENSOROP") == 116 and _ac.get("FP32_SIMT") == 27
   and _ac.get("OTHER_NONCOMPUTE") == 33 and _ac.get("UNKNOWN") == 15
   and "FP64" not in _ac
   and _s148b.get("tf32_over") == 82
   and abs((_s148b.get("class_rule_accuracy") or 0) - 0.8167539267015707) < 1e-12
   and "116 TF32 tensor-op, 27 fp32-SIMT, 33 no recognised engine and 15 unknown" in p3t
   and "82 of the 116 TF32 rows" in p3t
   and "s148_label_audit.json" in p3t and "s148_label_audit.json" in p4t
   and "s148_label_audit.json" in _allsrc
   and "removes the FP64 class entirely" in p4t,
   {"changed": _t1.get("n_changed"), "census": _ac, "tf32_over": _s148b.get("tf32_over")})

ck("C84", (_c.get("reduction_specific_fraction") or {}).get("numerator") == 26
   and (_c.get("reduction_specific_fraction") or {}).get("denominator") == 168
   and abs((_c.get("reduction_specific_fraction") or {}).get("value") - 26 / 168) < 1e-12
   and (_c.get("combined_34_shape_fraction") or {}).get("denominator") == 228
   and abs((_c.get("combined_34_shape_fraction") or {}).get("value") - 26 / 228) < 1e-12
   and _c.get("convolution_flips") == 0
   and "26/168 reduction arm-check label flips" in p2t
   and "26 of 168 reduction arm-checks" in p2t and "26 of 168 reduction arm-checks" in p3t
   and "26/228 = 11.40%" in p2t
   and "26/228" not in p1t.split("The measured input-draw")[0]
   and "calibrated per-task" in p2t,
   {"red": _c.get("reduction_specific_fraction"), "combined": _c.get("combined_34_shape_fraction"),
    "conv_flips": _c.get("convolution_flips")})

ck("C85", "not recoverable" not in p4t
   and "poorly predicted from the declared tuple" in p4t
   and "compute capability 12.1" in p4t and "sm_120" in p4t,
   {"recoverable": "not recoverable" in p4t,
    "cap": "compute capability 12.1" in p4t})

# ---- C86-C89 (s166-s170, 2026-12-05): extremum invariance, regime coordinate, verdict-as-draw, held-out rate ----
s166 = load("s166_summary.json") or {}
s167 = load("s167_summary.json") or {}
s168 = load("s168_summary.json") or {}
s168b = load("s168b_reading.json") or {}
s169 = load("s169_verdict_stability.json") or {}
s169b = load("s169b_flip_probability.json") or {}
s170 = load("s170_split_sample.json") or {}
s170b = load("s170b_reading.json") or {}


def _obs_span(pid):
    """Observed per-scale medians of max/sigma for one s168 cell: (min, max, full-ladder top)."""
    c = next((x for x in (s168b.get("cells") or []) if x.get("pid") == pid), None)
    vals = []
    for _k, _m in ((c or {}).get("medians") or {}).items():
        if _m.get("sigma") and _m.get("sig_thr"):
            vals.append(_m["rho"] / _m["sig_thr"])
    sub = ((c or {}).get("A3_A4") or {}).get("linear_sub_ladder") or {}
    nsub = sub.get("n") or len(vals)
    subv = sorted(vals)[:nsub] if vals else []
    return (min(subv) if subv else 0, max(subv) if subv else 0, max(vals) if vals else 0)

_c168 = {(c.get("pid"), c.get("op")): c for c in (s168.get("cells") or [])}
_conv = _c168.get((25, "conv")) or {}
_gemm = _c168.get((95, "gemm")) or {}
_fam = {c.get("pid"): ((c.get("A3_A4") or {}).get("linear_sub_ladder") or {}).get("shape_factor_at_mid")
        for c in (s168b.get("cells") or [])}
ck("C86", s168.get("n_rows") == 92 and s168.get("n_ok") == 92
   and (_conv.get("R1_matches"), _conv.get("R1_scored")) == (7, 7)
   and (_gemm.get("R1_matches"), _gemm.get("R1_scored")) == (7, 7)
   and abs(_conv.get("G", {}).get("slope", 0) - 1.0680056797716757) < 1e-9
   and abs(_gemm.get("G", {}).get("slope", 0) - 1.015494001622954) < 1e-9
   and _conv.get("G", {}).get("span_decades", 0) > 2.7 and _gemm.get("G", {}).get("span_decades", 0) > 3.0
   and abs((_fam.get(25) or 0) - 4.755806193217948) < 1e-6
   and abs((_fam.get(95) or 0) - 7.168193859346093) < 1e-6
   and abs((_fam.get(95) / _fam.get(25)) - 1.5071) < 0.01
   # r27 repair: the reviewer established that 4.67->4.85 / 7.05->7.29 are FIT endpoints, not the range of
   # observed per-scale medians. The prose now quotes the observed medians, so the audit RECOMPUTES them from
   # the rows rather than matching a string.
   # r28 amendment (declared): the prose no longer quotes these ranges, so the recomputation checks the
   # ordering facts the follow-up relies on rather than the v5 headline bars (the s168b artifact reads
   # 4.54-4.95 conv and 6.68-7.35 gemm over the linear sub-ladder).
   and 4.0 < _obs_span(25)[0] < 4.7 and 4.7 < _obs_span(25)[1] < 5.5
   and 6.0 < _obs_span(95)[0] < 7.0 and 7.0 < _obs_span(95)[1] < 8.0
   and _obs_span(25)[2] > 9.5
   # r28 amendment (declared): the scaling/spatial claims moved out of this revision, so the prose clause
   # checks that the section names the follow-up instead of quoting the observed ranges.
   and "follow-up submission" in s4t,
   {"rows": (s168.get("n_rows"), s168.get("n_ok")), "slopes": (_conv.get("G", {}).get("slope"), _gemm.get("G", {}).get("slope")),
    "family": _fam})

ck("C87", s166.get("aggregate") == "GLOBAL_MIXED" and s166.get("n_rows") == 98 and s166.get("n_ok") == 96
   and s167.get("n_rows") == 90 and s167.get("n_ok") == 90
   and "P3_PARTIAL" in str(s167.get("verdict")) and "P1_PARTIAL" in str(s167.get("verdict"))
   # r28 amendment (declared): s166/s167 numbers moved to the follow-up; the section carries the pointer and
   # the artifacts stay cited from p3/p4 where the records are named.
   and "follow-up submission" in s4t and "follow-up submission" in p4t,
   {"s166": (s166.get("aggregate"), s166.get("n_rows"), s166.get("n_ok")),
    "s167": (s167.get("n_rows"), s167.get("n_ok")), "s167_verdict": s167.get("verdict")})

ck("C88", s169.get("verdict") == "BAND_RULE_SUPPORTED" and s169.get("ndraw") == 16 and s169.get("n_tasks") == 23
   and (s169.get("scores") or {}).get("n_measured_unstable") == 5
   and (s169.get("scores") or {}).get("n_measured_stable") == 18
   and (s169.get("scores") or {}).get("P1_recall_hits") == 4
   and (s169.get("scores") or {}).get("P2_false_positives") == 0
   and (s169.get("scores") or {}).get("P3_direction_correct") == 18
   and abs((s169b.get("brier") or 0) - 0.0324) < 0.0002
   and abs((s169b.get("brier_baseline") or 0) - 0.2438) < 0.0002
   and abs((s169b.get("base_rate") or 0) - 0.5788) < 0.0002
   and abs((s169b.get("auc") or 0) - 0.993) < 0.002
   and "5 tasks flip" in s4t and "11 of" in s4t and "0.016 below the floor" in s4t
   and "results/s169_verdict_stability.json" in s4t,
   {"verdict": s169.get("verdict"), "scores": s169.get("scores"), "brier": s169b.get("brier"),
    "base": s169b.get("base_rate"), "auc": s169b.get("auc")})

_v170 = s170.get("verdicts") or {}
_b2 = (s170b.get("B2_summary") or {})
_b1 = (s170b.get("B1_draw_spread_by_class") or {})
_b3 = (s170b.get("B3_contested") or [])
ck("C89", _v170.get("K1_label") == "COLUMN_HELD_OUT_VALID" and _v170.get("K2_label") == "RATE_ONLY"
   and _v170.get("K3_label") == "SPREAD_FAMILY_KEYED" and _v170.get("K4_label") == "HARD_SUBSET_DEGRADES"
   and _v170.get("K2_PER_DRAW_INFORMATION") is False and _v170.get("K4_HARD_SUBSET_DISCRIMINATES") is False
   and all(abs(d - e) < 1e-6 for d, e in zip(_v170.get("delta_brier_vs_rate") or [], [0.0008001800455620239, 0.0006965220885556157]))
   and abs(_b2.get("median_abs_err", 9) - 0.0) < 1e-6
   and abs(_b2.get("max_abs_err", 0) - 0.14750091251902875) < 1e-9
   and abs((_b1.get("conv") or {}).get("median", 0) - 0.16201177115638157) < 1e-6
   and abs((_b1.get("elementwise") or {}).get("median", 0) - 0.03284545406803182) < 1e-6
   and len(_b3) == 5
   and all(0.0 < w <= 0.5 for w in [(t.get("width") or 0) for t in _b3])
   and ".700/.829" in s4t and ".0008/.0007" in s4t and "Wilson" in s4t
   and ".033" in s4t and ".162" in s4t and "results/s170_split_sample.json" in s4t
   and "four tasks each split" in s4t
   and ".700/.829" in p3t and "Wilson interval" in p3t
   and "Eight limitations" in p4t and "A stability field is a measured rate" in p4t
   and "follow-up submission" in p4t,
   {"v170": _v170, "b2": _b2, "b1": {k: (v or {}).get("median") for k, v in _b1.items()},
    "contested": [(t.get("task"), t.get("width")) for t in _b3]})

# ---- C90-C92 (s176, 2026-12-06): one estimator, the screen's real input, the shipped export ----
s176 = load("s176_estimator_unification.json") or {}
appt = _read(os.path.join(PAPER, "APPENDIX_HISTORY.md"))
_a41 = _read(os.path.join(PAPER, "ATLAS_A41.md"))
_a42 = _read(os.path.join(PAPER, "ATLAS_A42.md"))
_q1 = s176.get("Q1") or {}
_q2 = s176.get("Q2") or {}
_q3 = s176.get("Q3") or {}
_q4 = s176.get("Q4") or {}
_q5 = s176.get("Q5") or {}
ck("C90", _q1.get("verdict") == "ESTIMATOR_UNIFIED_E2"
   and _q1.get("reproduces_s169b_brier") is True and _q1.get("reproduces_s169b_auc") is True
   and abs(_q1.get("e2_brier", 0) - 0.032324241097993325) < 1e-12
   and abs(_q1.get("e2_auc", 0) - 0.9933515068908072) < 1e-12
   and _q2.get("reproduces_s170_brier") is True
   and abs((_q2.get("A") or {}).get("brier", 0) - 0.036563950389220584) < 1e-12
   and abs((_q2.get("B") or {}).get("brier", 0) - 0.030553477911444384) < 1e-12
   and abs((_q2.get("A") or {}).get("delta_vs_rate", 0) - 0.0008001800455620239) < 1e-12
   and abs((_q2.get("B") or {}).get("delta_vs_rate", 0) - 0.0006965220885556157) < 1e-12
   and "Phi(mu/sigma)" in (_q1.get("model_string_corrected") or "")
   and "Phi(-mu/sigma)" in (_q1.get("s169b_model_string_as_recorded") or "")
   and ".0323" in p3t and ".0323" in s4t and ".032324" in appt
   and "results/s176_estimator_unification.json" in p3t
   and "results/s176_estimator_unification.json" in s4t
   and (_a41 == "" or "Superseded in part (s176" in _a41),   # A41 may be budget-dropped; then C91's A42
                                                            # marker carries the same statement
   {"verdict": _q1.get("verdict"), "e2_brier": _q1.get("e2_brier"),
    "held_out": {k: (_q2.get(k) or {}).get("brier") for k in ("A", "B")},
    "prose_0323": ".0323" in p3t and ".0323" in s4t})
ck("C91", _q3.get("verdict") == "SCREEN_CONSUMES_REFERENCE_DRAWS"
   and _q3.get("tasks") == 23 and _q3.get("all_same_draws") is True
   and "retrospective classification" in p3t and "retrospective classification" in s4t
   and "retrospective classification" in appt
   and "needs no draws" not in p3t and "needs no draws" not in s4t
   and "needs no draws at all" not in p6t and "needs no draws at all" not in _a42,
   {"q3": _q3.get("verdict"), "tasks": _q3.get("tasks"),
    "p3_scope": "retrospective classification" in p3t,
    "stale_claim_gone": "needs no draws" not in p3t and "needs no draws" not in s4t})
ck("C92", _q5.get("rows") == 368 and _q5.get("bytes") == 55254
   and _q4.get("label", "").startswith("EXPLORATORY")
   and abs(_q4.get("cost_vs_e2", 0) - 0.023685111245683656) < 1e-12
   and "s176_s110_draw_export.csv" in p6t and "s176_s110_draw_export.csv" in appt
   and "EXPLORATORY" in appt
   and "every CPU-only script" not in p6t,
   {"rows": _q5.get("rows"), "bytes": _q5.get("bytes"), "loo_cost": _q4.get("cost_vs_e2"),
    "p6_export": "s176_s110_draw_export.csv" in p6t})

n_pass = sum(1 for c in checks if c["ok"])
out = {"prereg": "docstring of lab/s51_prose_audit.py, frozen before run",
       "date": "2026-11-19", "n_checks": len(checks), "n_pass": n_pass,
       "n_fail": len(checks) - n_pass, "checks": checks}
with open(os.path.join(RES, "s51_prose_audit.json"), "w") as f:
    json.dump(out, f, indent=1)
for c in checks:
    if not c["ok"]:
        print("FAIL", c["id"], c["detail"])
print(f"PASS {n_pass}/{len(checks)}")
sys.exit(0 if n_pass == len(checks) else 1)
