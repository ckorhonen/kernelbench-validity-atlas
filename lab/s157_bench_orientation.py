#!/usr/bin/env python3
"""s157 — candidate-margin test under the BENCHMARK predicate orientation (round-25 rejection, decisive finding).

WHY (the rejection of KgqA3f1csMSNfQs0 at 03:45:37Z): s155 tested the reference-scaled predicate
|C-R_j| <= g + g|R_j|. The benchmark predicate is candidate-scaled: eval.py:804 calls
torch.allclose(output, output_new, atol=tol, rtol=tol), and torch.allclose(a,b,atol,rtol) tests
|a-b| <= atol + rtol*|b|, so with output=reference and output_new=candidate the bound is g + g|C|.
The reviewer's counterexample shows the two orientations can disagree while both references sit inside
the anchor budget: at g=1e-4, C=0, R_A=9.9999e-5, R_B=1.00001e-4, the reference-scaled check passes
against both, the candidate-scaled check passes against R_A (bound 1e-4) and fails against R_B
(bound 1.00001e-4) because |C-R_B| = 1.00001e-4. s155 also retained only counts and booleans, so the
candidate-scaled margins cannot be recovered from its rows. This leg re-measures.

PREREG (frozen before the run; this docstring is the prereg):

Population: the 16 C1 cards with bit_identical_A_B == False, from results/s151_predicate.json joined to
results/s135_reference_cards_v2.jsonl, same as s155 (all gemm; census printed, not assumed).
Draw protocol: kb_draw.build(level, pid, seed=0, protocol="s110") — the same draw s155 used, so the two
legs are comparable row for row.

Measured per row and per candidate arm (compile_B, compile_off, ref_A), on GPU (spark GB10):
  M1 rho_cs(A) = max_x |C-R_A| / (g + g|C|), frac_cs(A) = #{over}/n   — benchmark orientation vs A
  M2 rho_cs(B) = max_x |C-R_B| / (g + g|C|), frac_cs(B)                    — benchmark orientation vs B
  M3 rho_rs(A/B) = the s155 statistic, retained for continuity
  M4 verdict_cs(A), verdict_cs(B) = whether the whole-tensor candidate-scaled check passes
  M5 flip_cs = #{passes vs B and fails vs A} + mirror, element level
  M6 orientation gap: max|C|, max|R_B|, and the fraction of elements with |C| < 0.1|R_B| (where the two
     bounds differ by more than an order of magnitude, i.e. where orientation choice can decide a verdict)

Analytic probe (declared, deterministic arithmetic on measured tensors): candidates C = R_B, C = R_A,
C = 0.5(R_A+R_B), scored under both orientations, to test the reviewer's construction on this data.

Controls (a failure is named, not repaired):
  K1 in-process repeat of R_B bit-identical on every row.
  K2 anchor self-check rel <= 1e-9 where the chunked path records one.
  K3 tie-out: reference-scaled rho_ew(R_B, anchor, 1e-4) reproduces the card to rel <= 1e-6.
  K4 R_A vs R_B non-identical on 16/16 (population definition).
  K5 ORIENTATION SELF-TEST, synthetic and hard: with g=1e-4, C=0, R_A=9.9999e-5, R_B=1.00001e-4, the
     reference-scaled predicate must pass against both, the candidate-scaled predicate must pass against
     R_A and fail against R_B. If this does not fire, the implementation has the orientation backwards and
     every number below is void.

FROZEN VERDICT RULE, evaluated in this order:
  ORIENTATION_SELF_TEST_FAILS — K5 did not fire; no claim is made.
  C1_BENCH_FLIPS — any arm's whole-tensor benchmark verdict differs between R_A and R_B at either gate:
    the C1 instruction must say the verdict may flip and list the rows.
  C1_BENCH_STABLE_FINITE — no arm flips at either gate under the benchmark predicate: the instruction
    states a finite observation on these 16 rows at one draw, with the measured candidate-scaled margins
    as the bound; it must not claim invariance for untested candidates.
  If the branch is C1_BENCH_STABLE_FINITE while the reference-scaled leg shows any flip, that is recorded
  as ORIENTATION_DEPENDENT and reported as the reason the two legs cannot be merged.

Declared non-claims: one draw per row; gemm only; verdicts and element counts, no timing claim; the
chunked fp64 anchor is an approximation; compile_B "shares the reference's procedure" stays a declaration.

LIMITS to ship: 16 of 31 C1 rows; the 15 bit-identical rows are invariant by construction; one draw;
sm_120 / rev 423217d; the orientation comparison is a statement about THIS predicate's two arguments,
not about any other tolerance convention.

Outputs: results/s157_bench_orientation.jsonl, results/s157_summary.json
"""
import json, os, sys, time, traceback, collections

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import kb_draw

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
GATES = [1e-4, 1e-2]
REF_B = (True, True)
REF_A = (False, True)
ARM_PROC = {"compile_B": (True, True), "compile_off": (False, False), "ref_A": (False, True)}
CHUNK = 1 << 22


def set_flags(mm, cc):
    torch.backends.cuda.matmul.allow_tf32 = bool(mm)
    torch.backends.cudnn.allow_tf32 = bool(cc)


def _ratio(d, denom):
    """max and over-count of d/denom in chunks, both float64."""
    n = d.numel()
    mx, over = 0.0, 0
    i = 0
    while i < n:
        j = min(n, i + CHUNK)
        r = d[i:j].double() / denom[i:j].double()
        mx = max(mx, float(r.max().item()))
        over += int((r > 1).sum().item())
        i = j
    return dict(rho=mx, n_over=over, frac=over / n, n=n)


def margins(c, ref, g, orientation):
    c = torch.as_tensor(c).double().reshape(-1)
    ref = torch.as_tensor(ref).double().reshape(-1)
    d = (c - ref).abs()
    base = c if orientation == "candidate" else ref
    denom = g + g * base.abs()
    return _ratio(d, denom)


def verdict_cs(c, ref, g):
    return bool(margins(c, ref, g, "candidate")["rho"] <= 1.0)


def flips_cs(c, ra, rb, g):
    c = torch.as_tensor(c).double()
    ra = torch.as_tensor(ra).double().reshape(c.shape)
    rb = torch.as_tensor(rb).double().reshape(c.shape)
    passA = (c - ra).abs() <= (g + g * c.abs())
    passB = (c - rb).abs() <= (g + g * c.abs())
    n = c.numel()
    fBA = int((passB & ~passA).sum().item())
    fAB = int((passA & ~passB).sum().item())
    return dict(n=n, flip_B_to_A=fBA, flip_A_to_B=fAB,
                verdict_vs_A=bool(margins(c, ra, g, "candidate")["rho"] <= 1.0),
                verdict_vs_B=bool(margins(c, rb, g, "candidate")["rho"] <= 1.0))


def orientation_selftest():
    g = 1e-4
    c = torch.zeros(4, dtype=torch.float64)
    ra = torch.full((4,), 9.9999e-5, dtype=torch.float64)
    rb = torch.full((4,), 1.00001e-4, dtype=torch.float64)
    rs = dict(A=margins(c, ra, g, "reference")["rho"], B=margins(c, rb, g, "reference")["rho"])
    cs = dict(A=margins(c, ra, g, "candidate")["rho"], B=margins(c, rb, g, "candidate")["rho"])
    ok = (rs["A"] <= 1.0 and rs["B"] <= 1.0 and cs["A"] <= 1.0 and cs["B"] > 1.0)
    return dict(fired=ok, reference_scaled=rs, candidate_scaled=cs)


def run_row(level, pid, op_class, card_rho_B):
    rec = dict(level=level, pid=pid, op_class=op_class, card_rho_B=card_rho_B)
    t0 = time.time()
    try:
        set_flags(*REF_B)
        m, ins, fname = kb_draw.build(level, pid, seed=0, protocol="s110")
        rec["task_file"] = fname
        with torch.no_grad():
            rb = torch.as_tensor(m(*ins)).float()
            rb2 = torch.as_tensor(m(*ins)).float()
            rec["K1_bit_identical"] = bool((rb - rb2).abs().max().item() == 0.0)
            del rb2
            set_flags(*REF_A)
            ra = torch.as_tensor(m(*ins)).float()
            set_flags(*REF_B)
            rec["K4_A_B_identical"] = bool((ra - rb).abs().max().item() == 0.0)
            anchor = kb_draw.fp64_anchor(m, ins, chunk=16)
            info = kb_draw.LAST_ANCHOR_INFO
            sc = info.get("self_check")
            rec["K2_anchor_self_rel"] = sc.get("rel") if isinstance(sc, dict) else None
            rec["ref_dev_rs"] = {f"{g:g}": margins(rb, anchor, g, "reference") for g in GATES}
            rec["K3_tieout"] = {}
            for g in GATES:
                got = rec["ref_dev_rs"][f"{g:g}"]["rho"]
                rel = abs(got - card_rho_B) / max(abs(card_rho_B), 1e-30) if g == 1e-4 else None
                rec["K3_tieout"][f"{g:g}"] = dict(got=got, card=card_rho_B, rel=rel)
            rec["Q_exposure_rs"] = {f"{g:g}": margins(ra, rb, g, "reference") for g in GATES}
            rec["Q_exposure_cs"] = {f"{g:g}": margins(ra, rb, g, "candidate") for g in GATES}

            # M6 orientation gap
            cb = rb.double().reshape(-1)
            cab = ra.double().reshape(-1)
            rec["M6"] = dict(max_abs_C_ref_B=float(cb.abs().max().item()),
                             max_abs_R_A=float(cab.abs().max().item()),
                             frac_C_below_0p1_R=float((cb.abs() < 0.1 * cab.abs()).double().mean().item()))

            arms = {"ref_A": ra}
            for name in ("compile_B", "compile_off"):
                set_flags(*ARM_PROC[name])
                try:
                    cm = torch.compile(m, dynamic=False)
                    with torch.no_grad():
                        cm(*ins)
                    with torch.no_grad():
                        arms[name] = torch.as_tensor(cm(*ins)).float()
                except Exception as e:
                    rec.setdefault("arm_errors", {})[name] = f"{type(e).__name__}: {e}"
                set_flags(*REF_B)

            scoring = {}
            for name, y in arms.items():
                row = {}
                for g in GATES:
                    fl = flips_cs(y, ra, rb, g)
                    row[f"{g:g}"] = dict(
                        flip=fl,
                        cs_A=margins(y, ra, g, "candidate"),
                        cs_B=margins(y, rb, g, "candidate"),
                        rs_A=margins(y, ra, g, "reference"),
                        rs_B=margins(y, rb, g, "reference"))
                    row[f"{g:g}"]["verdict_flip_cs"] = bool(fl["verdict_vs_A"] != fl["verdict_vs_B"])
                    row[f"{g:g}"]["verdict_flip_rs"] = bool(
                        row[f"{g:g}"]["rs_A"]["rho"] <= 1.0) != bool(row[f"{g:g}"]["rs_B"]["rho"] <= 1.0)
                row["verdict_flip_cs_any"] = any(row[f"{g:g}"]["verdict_flip_cs"] for g in GATES)
                row["verdict_flip_rs_any"] = any(row[f"{g:g}"]["verdict_flip_rs"] for g in GATES)
                row["elements_flipped_cs"] = sum(row[f"{g:g}"]["flip"]["flip_B_to_A"] +
                                                 row[f"{g:g}"]["flip"]["flip_A_to_B"] for g in GATES)
                scoring[name] = row
                del y

            probe = {}
            for cname, c in (("C=R_B", rb), ("C=R_A", ra), ("C=mid", 0.5 * (ra + rb))):
                pr = {}
                for g in GATES:
                    fl = flips_cs(c, ra, rb, g)
                    pr[f"{g:g}"] = dict(flip=fl,
                                        verdict_flip_cs=bool(fl["verdict_vs_A"] != fl["verdict_vs_B"]),
                                        cs_A=margins(c, ra, g, "candidate")["rho"],
                                        cs_B=margins(c, rb, g, "candidate")["rho"])
                pr["verdict_flip_cs_any"] = any(pr[f"{g:g}"]["verdict_flip_cs"] for g in GATES)
                probe[cname] = pr
            rec["Q4_probe"] = probe
            rec["scoring"] = scoring
            rec["ok"] = True
        del rb, ra, anchor
        torch.cuda.empty_cache()
        rec["wall_s"] = round(time.time() - t0, 1)
    except Exception as e:
        rec["ok"] = False
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc()[-1500:]
        rec["wall_s"] = round(time.time() - t0, 1)
        torch.cuda.empty_cache()
    return rec


def main():
    st = orientation_selftest()
    print("K5 orientation self-test:", json.dumps(st))
    pred = json.load(open(os.path.join(OUT, "s151_predicate.json")))
    cards = {(c["task"]["level"], c["task"]["problem_id"]): c
             for c in (json.loads(l) for l in open(os.path.join(OUT, "s135_reference_cards_v2.jsonl")))}
    targets = []
    for r in pred["rows"]:
        if r["class"] != "C1" or r.get("bit_identical_A_B"):
            continue
        k = (r["task"]["level"], r["task"]["problem_id"])
        card = cards[k]
        targets.append((k[0], k[1], r["op_class"], card["deviation"]["gate_1e-4"]["B"]["rho_ew"]))
    targets.sort()
    if len(sys.argv) > 1:
        want = {tuple(int(x) for x in a.split("/")) for a in sys.argv[1:]}
        targets = [t for t in targets if (t[0], t[1]) in want]
        print(f"s157 subset run: {sorted(want)}")
    print(f"s157 population: {len(targets)} rows (C1 non-identical A/B)")
    print("op_class census:", collections.Counter(t[2] for t in targets))

    rows = []
    for level, pid, op_class, rhoB in targets:
        print(f"  row {level}/{pid} {op_class} card_rho_B={rhoB:.4f}", flush=True)
        rec = run_row(level, pid, op_class, rhoB)
        rows.append(rec)
        sc = rec.get("scoring", {})
        print(f"    ok={rec.get('ok')} wall={rec.get('wall_s')}s "
              f"cs_exposure={rec.get('Q_exposure_cs', {}).get('0.0001', {}).get('rho')} "
              f"flips={[n for n, v in sc.items() if v.get('verdict_flip_cs_any')]}", flush=True)
        with open(os.path.join(OUT, "s157_bench_orientation.jsonl"), "w") as f:
            for x in rows:
                f.write(json.dumps(x) + "\n")

    ok_rows = [r for r in rows if r.get("ok")]
    flip_rows, cs_any, rs_any = [], 0, 0
    max_cs_exposure, max_cs_margin = 0.0, 0.0
    for r in ok_rows:
        for name, v in (r.get("scoring") or {}).items():
            if v.get("verdict_flip_cs_any"):
                flip_rows.append(f"{r['level']}/{r['pid']}:{name}")
            cs_any += int(v.get("elements_flipped_cs", 0))
            if v.get("verdict_flip_rs_any"):
                rs_any += 1
            for g in GATES:
                mm = v.get(f"{g:g}", {}).get("cs_B", {}).get("rho")
                if mm is not None:
                    max_cs_margin = max(max_cs_margin, mm)
        for cname, p in (r.get("Q4_probe") or {}).items():
            if p.get("verdict_flip_cs_any"):
                flip_rows.append(f"{r['level']}/{r['pid']}:probe{cname}")
        ex = (r.get("Q_exposure_cs") or {}).get("0.0001", {}).get("rho")
        if ex is not None:
            max_cs_exposure = max(max_cs_exposure, ex)

    if not st["fired"]:
        branch = "ORIENTATION_SELF_TEST_FAILS"
    elif flip_rows:
        branch = "C1_BENCH_FLIPS"
    else:
        branch = "C1_BENCH_STABLE_FINITE"
    orientation_dependent = bool(branch == "C1_BENCH_STABLE_FINITE" and rs_any > 0) or bool(
        branch == "C1_BENCH_FLIPS" and rs_any == 0)

    summary = dict(
        script="lab/s157_bench_orientation.py",
        prereg="docstring, frozen before run",
        population=len(targets), ok=len(ok_rows),
        op_class_census=dict(collections.Counter(t[2] for t in targets)),
        orientation_selftest=st,
        branch=branch,
        orientation_dependent=orientation_dependent,
        verdict_flip_rows_cs=flip_rows,
        arm_verdict_flips_rs=rs_any,
        elements_flipped_cs_total=cs_any,
        max_cs_exposure_strict=max_cs_exposure,
        max_cs_margin_to_B=max_cs_margin,
        arm_errors={f"{r['level']}/{r['pid']}": r.get("arm_errors") for r in ok_rows if r.get("arm_errors")},
        limits=[
            "16 of 31 C1 rows; the 15 bit-identical rows are invariant by construction (rho_AB == 0)",
            "one draw (s110 seed 0); all 16 rows are gemm",
            "chunked fp64 anchor is an approximation; whole-model fallback declared per row",
            "the orientation comparison concerns this predicate's two arguments, not other tolerance conventions",
        ],
    )
    json.dump(summary, open(os.path.join(OUT, "s157_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1)[:2500])


if __name__ == "__main__":
    main()
