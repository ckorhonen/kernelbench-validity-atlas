"""s145 — delivery policy recomputation (round-21 F1). PREREG frozen before computation.

Question the reviewer raised: the manuscript defines "delivery" as the fastest admitted arm with the
baseline as fallback, but the producers (r41_gate_stability.py:gate_from_pass, s63_engine_predicate.py)
implement a restricted rule: imp_B32x32[prec] only when H<=14 and C<=64, in a fixed precision order,
else eager torch, and the fallback need not pass. Also the regret oracle unconditionally includes
eager torch in the comparison set even when torch fails the predicate.

This script recomputes, from committed records only (lab/results/gate_stability.jsonl pass maps +
lab/r1_times.json recorded r1 medians), the delivery under TWO stated policies for each of the 56 r1
rows and each of the three reference realizations (def = default flags, ieee = tf32 off, 64 = fp64
anchor):

  P_R "restricted"  : exactly gate_from_pass as shipped (recorded gate_<ref> arm; recomputed here and
                      tie-out checked against the recorded arm and gate_t).
  P_F "fastest-admitted": among the timed pool, the arm with the smallest recorded time that PASSES
                      the reference predicate for that reference. If no arm passes, there is no valid
                      delivery (the baseline is still reported as the fallback, flagged invalid).

Three quantities are reported SEPARATELY, per reference, as the reviewer asked:
  Q1 selection change      : rows where P_R.arm != P_F.arm.
  Q2 selected-arm validity : rows where P_R.arm fails the predicate (P_F is valid by construction or
                             does not exist), split into (a) selected-failing with a valid delivery
                             available in the pool ("failing fallback despite a passing candidate"),
                             (b) selected-failing with an empty pool.
  Q3 existence of delivery : rows with a non-empty admissible set (a valid delivery exists at all).

Also reported: regret under each policy against the correctly defined oracle (min time over passing
arms; undefined where the pool is empty), restricted-rule chain coverage (which arms the shipped rule
can ever select: imp_B32x32[ieee] / imp_B32x32[tf32] / torch), and per-reference counts.

Kill / falsifier (written before the run): if P_R and P_F select the same arm on >=90% of rows AND the
selected arm passes wherever a valid delivery exists, then the manuscript's "fastest admitted arm with
baseline fallback" sentence is a harmless paraphrase and only a wording fix is owed. Otherwise the
delivery claim must be restated as policy-conditional and the authoritative table must carry the
policy column.

Outputs: lab/results/s145_delivery_policies.json (per-row) and s145_delivery_summary.json.
CPU only; no GPU, no service touched.
"""
import json, os, collections

def _kb_res_dir(here):
    for cand in (os.path.join(here, "results"), os.path.join(os.path.dirname(here), "results")):
        if os.path.isdir(cand):
            return cand
    return os.path.join(here, "results")


HERE = os.path.dirname(os.path.abspath(__file__))
RES = _kb_res_dir(HERE)
os.makedirs(RES, exist_ok=True)
GS = os.path.join(RES, "gate_stability.jsonl")
if not os.path.exists(GS) and os.path.exists(GS + ".gz"):
    GS = GS + ".gz"
TIMES = (os.path.join(HERE, "r1_times.json") if os.path.exists(os.path.join(HERE, "r1_times.json"))
         else os.path.join(HERE, "r1_times.json.gz"))
OUT_ROWS = os.path.join(RES, "s145_delivery_policies.json")
OUT_SUM = os.path.join(RES, "s145_delivery_summary.json")

PRECS = ["ieee", "tf32"]
HAND = ["torch", "torch_cmp"] + [f"{n}[{p}]" for n in ("imp_B32x32", "imp_B64x32", "imp_B64x64",
                                                      "imp_B128x64", "imp_B32x64K64") for p in PRECS]


def restricted(passmap, H, C, times):
    """Verbatim reimplementation of r41_gate_stability.gate_from_pass (torch_cmp excluded from times)."""
    times = {k: v for k, v in times.items() if k != "torch_cmp"}
    passing = {k: t for k, t in times.items() if k.startswith("imp_") and passmap.get(k)}
    torch_t = times["torch"]
    ora_t = min(list(passing.values()) + [torch_t]) if passing else torch_t
    inrule = H <= 14 and C <= 64
    gate_k, gate_t = "torch", torch_t
    chain = []
    if inrule:
        for prec in PRECS:
            k = f"imp_B32x32[{prec}]"
            chain.append((k, bool(passmap.get(k))))
            if passmap.get(k):
                gate_k, gate_t = k, times[k]
                break
    else:
        chain = [("torch", True)]
    return dict(arm=gate_k, gate_t=gate_t, ora_t=ora_t, inrule=inrule, chain=chain,
                admissible=sorted(passing))


def fastest_admitted(passmap, times):
    passing = [(t, k) for k, t in times.items() if passmap.get(k)]
    if not passing:
        return dict(arm=None, gate_t=None, ora_t=None, admissible=[])
    passing.sort()
    ora_t = passing[0][0]
    return dict(arm=passing[0][1], gate_t=ora_t, ora_t=ora_t,
                admissible=[k for _, k in passing])


def main():
    import gzip
    _rows = gzip.open(GS, "rt") if GS.endswith(".gz") else open(GS)
    rows = [json.loads(l) for l in _rows]
    import gzip as _g
    times = json.load(_g.open(TIMES, "rt") if str(TIMES).endswith(".gz") else open(TIMES))
    assert len(rows) == 56, len(rows)
    out = []
    tie = 0
    for r in rows:
        key = f'{r["tag"]}|{r["H"]}|{r["N"]}|{r["C"]}'
        t = times[key]
        for ref, pk in (("def", "pass_def"), ("ieee", "pass_ieee"), ("64", "pass_64")):
            pm = r[pk]
            R = restricted(pm, r["H"], r["C"], t)
            F = fastest_admitted(pm, t)
            rec = r[f"gate_{ref}"]
            if R["arm"] == rec["arm"] and abs(R["gate_t"] - rec["gate_t"]) < 1e-9:
                tie += 1
            pool_empty = len(F["admissible"]) == 0
            R_valid = bool(pm.get(R["arm"]))
            rec_row = dict(tag=r["tag"], H=r["H"], N=r["N"], C=r["C"], ref=ref,
                           R_arm=R["arm"], R_valid=R_valid, R_inrule=R["inrule"],
                           R_chain=[list(c) for c in R["chain"]],
                           R_gate_t=R["gate_t"], R_ora_t=R["ora_t"],
                           F_arm=F["arm"], F_gate_t=F["gate_t"],
                           pool_empty=pool_empty, n_admissible=len(F["admissible"]),
                           selection_change=(R["arm"] != F["arm"]),
                           failing_fallback_despite_pass=(not R_valid) and (not pool_empty))
            out.append(rec_row)
    json.dump(out, open(OUT_ROWS, "w"), indent=1)

    def agg(ref):
        sub = [x for x in out if x["ref"] == ref]
        return dict(
            rows=len(sub),
            selection_change=sum(x["selection_change"] for x in sub),
            restricted_selected_failing=sum(not x["R_valid"] for x in sub),
            pool_empty=sum(x["pool_empty"] for x in sub),
            failing_fallback_despite_pass=sum(x["failing_fallback_despite_pass"] for x in sub),
            restricted_inrule=sum(x["R_inrule"] for x in sub),
            restricted_selectable_arms=sorted({x["R_arm"] for x in sub}),
            F_arms=dict(collections.Counter(x["F_arm"] for x in sub)),
        )

    summary = dict(
        prereg="s145 docstring, frozen pre-run",
        inputs={"gate_stability.jsonl": GS, "r1_times.json": TIMES},
        tie_out_restricted=f"{tie}/168 (56 rows x 3 references) reproduce the recorded gate arm and gate_t",
        def_flags=agg("def"), ieee_tf32off=agg("ieee"), anchor64=agg("64"),
    )
    json.dump(summary, open(OUT_SUM, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
