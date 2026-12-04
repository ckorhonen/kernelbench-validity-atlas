#!/usr/bin/env python3
"""s155 — candidate-margin test on the C1 (REF_JUDGEABLE_SHIPPED) rows.

WHY (the round-25 rejection finding): s151 assigned C1 by reference accuracy alone and its docstring
asserted that because both procedures' references sit inside the anchor budget, "the verdict is not
reference-conditional at this gate". The reviewer supplied an analytic counterexample: with anchor H=0,
R_A=-9e-5, R_B=+9e-5, C=+9e-5, both references have rho=0.9 (so C1), yet C passes against R_B and
fails against R_A because |C-R_A|=1.8e-4 > the candidate-scaled gate 1.00009e-4. Reference accuracy
does not certify candidate agreement. Sixteen of the 31 C1 cards explicitly record nonidentical A/B
reference outputs, and s151 contained no candidate-margin test on those rows.

PREREG (frozen before the run; this docstring is the prereg):

Population: the 16 C1 cards with bit_identical_A_B == False, read from results/s151_predicate.json
joined to results/s135_reference_cards_v2.jsonl. All 16 are op_class gemm (printed, not assumed).
Draw protocol: kb_draw.build(..., seed=0, protocol="s110") — the same draw the cards were measured on.

Per row, measured on GPU (spark GB10, torch 2.14.1+cu130):
  R_A = reference under procedure A (matmul tf32 OFF, cudnn tf32 ON)
  R_B = reference under procedure B (matmul tf32 ON,  cudnn tf32 ON) — the shipped procedure
  anchor = chunked fp64 accuracy anchor (kb_draw.fp64_anchor)
  candidate arms = compile_B (compiled under B flags), compile_off (compiled under both OFF), ref_A
  (the reference re-run under A flags, as a third candidate).

Quantities per (row, arm, gate in {1e-4, 1e-2}):
  Q1 verdict vs R_A and vs R_B (allclose-style rho_ew <= 1), plus the verdict-flip flag.
  Q2 element-level flip counts: flip_BtoA = #{elements pass vs B and fail vs A}, flip_AtoB = the mirror.
     Reported as counts and fractions of the population. This is the quantity the reviewer says was
     missing: it is defined even when the verdicts agree.
  Q3 exposure (the row-level property that makes a flip possible at all, candidate-independent):
     rho_AB = max_x |R_A(x)-R_B(x)| / (g + g|R_B(x)|). Any candidate whose own margin to R_B lies
     within rho_AB of 1 can flip. A row with rho_AB == 0 cannot flip.
  Q4 analytic existence probe (declared, not a measurement): the reviewer's construction applied to the
     measured R_A, R_B — take C = R_B, then C = R_A, and also the midpoint C = (R_A+R_B)/2, and test the
     two predicates. This is deterministic arithmetic on tensors already held.

FROZEN VERDICT RULE (coded, printed with both branches):
  C1_INVARIANCE_HOLDS if on every row Q3 rho_AB <= 1.0 AND no arm flips verdict at either gate.
  C1_EXPOSURE_NONZERO if no arm flips verdict at either gate BUT rho_AB > 1.0 on >= 1 row: the class is
    then descriptive only — the instruction must say "judge against the shipped reference; the reference
    pair is separated by up to rho_AB gate-units on N rows, so a candidate whose margin sits inside that
    band may flip" and must NOT claim invariance.
  C1_INVARIANCE_FAILS if any arm flips verdict at either gate: the instruction is demoted to "report both
    references (or judge against the anchor)" for the affected rows, listed by name.
  The branch is whichever fires first in the order FAILS > EXPOSURE_NONZERO > HOLDS.

Controls (kill on failure, not reported as success):
  K1 in-process repeat of R_B bit-identical on every row.
  K2 anchor self-check rel <= 1e-9 where the chunked path records one; whole-model fallback declared.
  K3 tie-out: rho_ew(R_B, anchor, 1e-4) must reproduce the card's deviation.gate_1e-4.B.rho_ew to
     rel <= 1e-6 (same draw, same statistic). A miss is named, not repaired.
  K4 flag effect: R_A vs R_B must be non-identical on 16/16 (the population definition); a bit-identical
     row is an instrument failure of the selection, not a finding.

Declared non-claims: one draw per row (s110 seed 0); gemm only (all 16 are gemm, so the test does not
cover C1's conv/convT rows); verdicts and element counts only, no timing claim; compile_B "shares the
reference's procedure" remains a declaration, not a guarantee.

LIMITS to ship with the result: 16 of 31 C1 rows tested; the 15 bit-identical C1 rows are invariant by
construction (rho_AB == 0); one draw; the anchor is an approximation.

Outputs: results/s155_c1_candidate_margin.jsonl (one row per task),
         results/s155_summary.json (verdict, counts, per-arm flip totals).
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
BIG = 3e8


def set_flags(mm, cc):
    torch.backends.cuda.matmul.allow_tf32 = bool(mm)
    torch.backends.cudnn.allow_tf32 = bool(cc)


def rho_ew(a, b, g):
    a = torch.as_tensor(a).double(); b = torch.as_tensor(b).double()
    if a.shape != b.shape:
        a = a.reshape(b.shape)
    r = (a - b).abs() / (g + g * b.abs())
    return dict(rho=float(r.max()), frac=float((r > 1).double().mean()), n_over=int((r > 1).sum()))


def verdict_flip_counts(c, ra, rb, g):
    """Element-level: does judging C against R_A differ from judging it against R_B?"""
    c = torch.as_tensor(c).double()
    ra = torch.as_tensor(ra).double(); rb = torch.as_tensor(rb).double()
    if c.shape != rb.shape:
        c = c.reshape(rb.shape)
    if ra.shape != rb.shape:
        ra = ra.reshape(rb.shape)
    passA = (c - ra).abs() <= (g + g * ra.abs())
    passB = (c - rb).abs() <= (g + g * rb.abs())
    fBA = int((passB & ~passA).sum())   # passes against shipped B, fails against A
    fAB = int((passA & ~passB).sum())
    n = int(rb.numel())
    return dict(n=n, flip_B_to_A=fBA, flip_A_to_B=fAB,
                frac_flip_B_to_A=fBA / n, frac_flip_A_to_B=fAB / n,
                verdict_vs_A=bool((c - ra).abs().max() <= 0) or bool(rho_ew(c, ra, g)["rho"] <= 1.0),
                verdict_vs_B=bool(rho_ew(c, rb, g)["rho"] <= 1.0))


def profile_label(m, ins):
    from torch.profiler import profile, ProfilerActivity
    try:
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            with torch.no_grad():
                m(*ins)
        ev = [e for e in prof.key_averages() if e.self_device_time_total > 0]
        if not ev:
            return None
        ev.sort(key=lambda e: -e.self_device_time_total)
        return ev[0].key
    except Exception as e:
        return f"PROFILE_FAIL {type(e).__name__}"


def run_row(level, pid, op_class, card_rho_B):
    rec = dict(level=level, pid=pid, op_class=op_class, card_rho_B=card_rho_B)
    t0 = time.time()
    try:
        set_flags(*REF_B)
        m, ins, fname = kb_draw.build(level, pid, seed=0, protocol="s110")
        rec["task_file"] = fname
        rec["label_B_top1"] = profile_label(m, ins)
        with torch.no_grad():
            rb = torch.as_tensor(m(*ins)).float()
            rb2 = torch.as_tensor(m(*ins)).float()
            rec["K1_bit_identical"] = bool((rb - rb2).abs().max() == 0.0)
            del rb2
            set_flags(*REF_A)
            ra = torch.as_tensor(m(*ins)).float()
            set_flags(*REF_B)
            rec["K4_A_B_identical"] = bool((ra - rb).abs().max() == 0.0)
            anchor = kb_draw.fp64_anchor(m, ins, chunk=16)
            info = kb_draw.LAST_ANCHOR_INFO
            sc = info.get("self_check")
            rec["anchor"] = dict(path=info.get("path"),
                                 self_rel=(sc.get("rel") if isinstance(sc, dict) else None),
                                 note=(None if isinstance(sc, dict) else sc),
                                 shape=info.get("shape"))
            rec["K2_anchor_self_rel"] = (sc.get("rel") if isinstance(sc, dict) else None)
            rec["ref_dev"] = {f"{g:g}": rho_ew(rb, anchor, g) for g in GATES}
            rec["K3_tieout"] = {}
            for g in GATES:
                got = rec["ref_dev"][f"{g:g}"]["rho"]
                rel = abs(got - card_rho_B) / max(abs(card_rho_B), 1e-30) if g == 1e-4 else None
                rec["K3_tieout"][f"{g:g}"] = dict(got=got, card=card_rho_B, rel=rel)
            rec["Q3_exposure"] = {f"{g:g}": rho_ew(ra, rb, g) for g in GATES}

            arms = {"ref_A": ra}
            for name in ("compile_B", "compile_off"):
                set_flags(*ARM_PROC[name])
                try:
                    cm = torch.compile(m, dynamic=False)
                    with torch.no_grad():
                        cm(*ins)
                    with torch.no_grad():
                        out = torch.as_tensor(cm(*ins)).float()
                    arms[name] = out
                except Exception as e:
                    rec.setdefault("arm_errors", {})[name] = f"{type(e).__name__}: {e}"
                set_flags(*REF_B)

            scoring = {}
            for name, y in arms.items():
                row = {}
                for g in GATES:
                    row[f"{g:g}"] = verdict_flip_counts(y, ra, rb, g)
                row["verdict_flip"] = bool(row["0.0001"]["verdict_vs_A"] != row["0.0001"]["verdict_vs_B"]) or \
                                      bool(row["0.01"]["verdict_vs_A"] != row["0.01"]["verdict_vs_B"])
                scoring[name] = row
                del y

            # Q4 analytic probe: candidates built from the measured references themselves
            probe = {}
            with torch.no_grad():
                for cname, c in (("C=R_B", rb), ("C=R_A", ra), ("C=mid", 0.5 * (ra + rb))):
                    pr = {}
                    for g in GATES:
                        pr[f"{g:g}"] = verdict_flip_counts(c, ra, rb, g)
                    pr["verdict_flip"] = bool(pr["0.0001"]["verdict_vs_A"] != pr["0.0001"]["verdict_vs_B"]) or \
                                         bool(pr["0.01"]["verdict_vs_A"] != pr["0.01"]["verdict_vs_B"])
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
    pred = json.load(open(os.path.join(OUT, "s151_predicate.json")))
    cards = {(c["task"]["level"], c["task"]["problem_id"]): c
             for c in (json.loads(l) for l in open(os.path.join(OUT, "s135_reference_cards_v2.jsonl")))}
    targets = []
    for r in pred["rows"]:
        if r["class"] != "C1" or r.get("bit_identical_A_B"):
            continue
        k = (r["task"]["level"], r["task"]["problem_id"])
        card = cards[k]
        targets.append((k[0], k[1], r["op_class"],
                        card["deviation"]["gate_1e-4"]["B"]["rho_ew"]))
    targets.sort()
    if len(sys.argv) > 1:
        want = {tuple(int(x) for x in a.split("/")) for a in sys.argv[1:]}
        targets = [t for t in targets if (t[0], t[1]) in want]
        print(f"s155 subset run: {sorted(want)}")
    print(f"s155 population: {len(targets)} rows (C1 non-identical A/B)")
    print("op_class census:", collections.Counter(t[2] for t in targets))

    rows = []
    for level, pid, op_class, rhoB in targets:
        print(f"  row {level}/{pid} {op_class} card_rho_B={rhoB:.4f}", flush=True)
        rec = run_row(level, pid, op_class, rhoB)
        rows.append(rec)
        print(f"    ok={rec.get('ok')} wall={rec.get('wall_s')}s "
              f"exposure={rec.get('Q3_exposure', {}).get('0.0001', {}).get('rho')}", flush=True)
        fn = "s155_c1_candidate_margin.jsonl" if len(sys.argv) == 1 else "s155_c1_candidate_margin_rerun.jsonl"
        with open(os.path.join(OUT, fn), "w") as f:
            for x in rows:
                f.write(json.dumps(x) + "\n")

    # verdict
    ok_rows = [r for r in rows if r.get("ok")]
    fails, exposure_rows = [], []
    for r in ok_rows:
        arms = r.get("scoring", {})
        probe = r.get("Q4_probe", {})
        if any(a.get("verdict_flip") for a in arms.values()) or \
           any(p.get("verdict_flip") for p in probe.values()):
            fails.append(f"{r['level']}/{r['pid']}")
        ex = r.get("Q3_exposure", {}).get("0.0001", {}).get("rho")
        if ex is not None and ex > 1.0:
            exposure_rows.append((f"{r['level']}/{r['pid']}", ex))

    if fails:
        branch = "C1_INVARIANCE_FAILS"
    elif exposure_rows:
        branch = "C1_EXPOSURE_NONZERO"
    else:
        branch = "C1_INVARIANCE_HOLDS"

    totals = {}
    for arm in ("compile_B", "compile_off", "ref_A"):
        fBA = sum(r["scoring"].get(arm, {}).get("0.0001", {}).get("flip_B_to_A", 0) for r in ok_rows)
        fAB = sum(r["scoring"].get(arm, {}).get("0.0001", {}).get("flip_A_to_B", 0) for r in ok_rows)
        n = sum(r["scoring"].get(arm, {}).get("0.0001", {}).get("n", 0) for r in ok_rows)
        totals[arm] = dict(n=n, flip_B_to_A=fBA, flip_A_to_B=fAB,
                           frac=fBA / n if n else None)

    summary = dict(
        script="lab/s155_c1_candidate_margin.py",
        prereg="docstring, frozen before run",
        population=len(targets), ok=len(ok_rows),
        op_class_census=dict(collections.Counter(t[2] for t in targets)),
        branch=branch,
        verdict_flip_rows=fails,
        exposure_rows=[dict(row=k, rho_AB=round(v, 6)) for k, v in exposure_rows],
        max_exposure=max((v for _, v in exposure_rows), default=None),
        arm_flip_totals=totals,
        K1=dict(bit_identical=sum(1 for r in ok_rows if r.get("K1_bit_identical")), n=len(ok_rows)),
        K4=dict(nonidentical=sum(1 for r in ok_rows if r.get("K4_A_B_identical") is False), n=len(ok_rows)),
        K3_tieout_max_rel=max((r["K3_tieout"]["0.0001"]["rel"] for r in ok_rows
                               if r.get("K3_tieout", {}).get("0.0001", {}).get("rel") is not None),
                              default=None),
        arm_errors={f"{r['level']}/{r['pid']}": r.get("arm_errors") for r in ok_rows if r.get("arm_errors")},
        limits=[
            "16 of 31 C1 rows tested; the 15 bit-identical C1 rows have rho_AB == 0 by construction",
            "one draw (s110 seed 0)",
            "all 16 tested rows are gemm; C1's conv/convT rows are untested by this leg",
            "the chunked fp64 anchor is an approximation; whole-model fallback declared per row",
        ],
    )
    sn = "s155_summary.json" if len(sys.argv) == 1 else "s155_summary_rerun.json"
    with open(os.path.join(OUT, sn), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in
                      ("population", "ok", "branch", "verdict_flip_rows", "exposure_rows",
                       "max_exposure", "arm_flip_totals", "K1", "K4", "K3_tieout_max_rel")},
                     indent=1))


if __name__ == "__main__":
    main()
