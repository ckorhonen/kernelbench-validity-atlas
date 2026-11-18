#!/usr/bin/env python3
"""s124 analysis: apply the frozen prereg clauses (lab/s124_prereg.md) to the band-vs-column join.
No new thresholds. CPU only."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
sys.path.insert(0, HERE)
from s120_tail_falsifier import spearman  # noqa: E402

NDRAW = 16


def load_jsonl(name):
    p = os.path.join(OUT, name)
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    cells = []
    for s in range(4):
        cells += load_jsonl(f"s124_band_model_sh{s}.jsonl")
    band = load_jsonl("s110_band.jsonl")
    s123 = {(r["level"], r["pid"]): r for r in load_jsonl("s123_shared_draw.jsonl")}

    meas = {}
    for b in band:
        if b.get("status") != "ok":
            continue
        st = b.get("strict") or {}
        meas[(b["level"], b["problem_id"], b["draw"])] = dict(frac=st.get("frac"), rho=st.get("rho_ew"),
                                                             label=b.get("label"))

    ok = [c for c in cells if c.get("status") == "ok"]
    err = [c for c in cells if c.get("status") != "ok"]
    joined = []
    for c in ok:
        m = meas.get((c["level"], c["pid"], c["draw"]))
        if m is None:
            continue
        v = c.get("V_b10") or {}
        joined.append(dict(level=c["level"], pid=c["pid"], draw=c["draw"],
                           pred=v.get("frac_pred"), pred_max_ratio=v.get("max_ratio"),
                           meas_frac=m["frac"], meas_rho=m["rho"], label=m.get("label")))

    pos = [j for j in joined if (j["meas_frac"] or 0) > 0 and (j["pred"] or 0) > 0]
    ratios = [j["pred"] / j["meas_frac"] for j in pos]
    in_band = [r for r in ratios if 0.5 <= r <= 2.0]
    q1_frac = len(in_band) / len(ratios) if ratios else 0.0
    oob = sorted([dict(row=f"L{j['level']}-{j['pid']}", draw=j["draw"],
                       ratio=round(j["pred"] / j["meas_frac"], 4),
                       pred=j["pred"], meas=j["meas_frac"])
                  for j in pos if not (0.5 <= j["pred"] / j["meas_frac"] <= 2.0)],
                 key=lambda x: -x["ratio"])
    q1_pass = q1_frac >= 0.60

    d0 = [j for j in pos if j["draw"] == 0]
    d0_ratio = [j["pred"] / j["meas_frac"] for j in d0]
    d0_in = [r for r in d0_ratio if 0.5 <= r <= 2.0]

    rank = spearman([j["pred"] for j in pos], [j["meas_frac"] for j in pos]) if len(pos) >= 3 else float("nan")
    q2_pass = (rank >= 0.80) if rank == rank else False

    rows = {}
    for j in joined:
        r = rows.setdefault(f"L{j['level']}-{j['pid']}", dict(label=j["label"], draws=[],
                                                             pred_rate=0, meas_rate=0,
                                                             meas_fracs=[], pred_fracs=[]))
        r["draws"].append(j)
        if (j["meas_rho"] or 0) > 1:
            r["meas_rate"] += 1
        if (j["pred_max_ratio"] or 0) > 1:
            r["pred_rate"] += 1
        r["meas_fracs"].append(j["meas_frac"] or 0.0)
        r["pred_fracs"].append(j["pred"] or 0.0)

    per_row, rate_err, sign_bad = {}, [], []
    for k, r in rows.items():
        n = len(r["draws"])
        pr, mr = r["pred_rate"] / n, r["meas_rate"] / n
        e = abs(pr - mr)
        rate_err.append(e)
        if (mr in (0.0, 1.0) and pr != mr):
            sign_bad.append(k)
        row_spear = None
        nz = [(p, m) for p, m in zip(r["pred_fracs"], r["meas_fracs"]) if m > 0]
        if len(nz) >= 6:
            row_spear = spearman([p for p, _ in nz], [m for _, m in nz])
        per_row[k] = dict(label=r["label"], n=n, pred_rate=round(pr, 4), meas_rate=round(mr, 4),
                          rate_err=round(e, 4), meas_cv=None, within_row_spearman=row_spear,
                          meas_frac_mean=sum(r["meas_fracs"]) / n,
                          meas_frac_max=max(r["meas_fracs"]),
                          pred_frac_mean=sum(r["pred_fracs"]) / n,
                          pred_frac_max=max(r["pred_fracs"]))
        mf = r["meas_fracs"]
        mu = sum(mf) / n
        sd = (sum((x - mu) ** 2 for x in mf) / n) ** 0.5
        per_row[k]["meas_cv"] = round(sd / mu, 4) if mu else None

    mae = sum(rate_err) / len(rate_err) if rate_err else float("nan")
    q3_pass = (mae <= 0.25) and (len(sign_bad) == 0)

    # K1 (declared post-hoc coding fix, v0 artifact kept): the runner stored rel=None when s123's
    # reference frac was exactly 0.0 (falsy), so 8 zero rows read as instrument failures. Recompute
    # here from the artifacts: ref==0 requires got==0, else rel = |got-ref|/ref.
    k1 = []
    for c in ok:
        if c["draw"] != 0:
            continue
        ref = (s123.get((c["level"], c["pid"])) or {}).get("V_b10", {}).get("frac_pred")
        got = (c.get("V_b10") or {}).get("frac_pred")
        if ref is None or got is None:
            rel = None
        elif ref == 0:
            rel = 0.0 if got == 0 else float("inf")
        else:
            rel = abs(got - ref) / ref
        k1.append(dict(row=f"L{c['level']}-{c['pid']}", ref=ref, got=got, rel=rel))
    k1_bad = [x for x in k1 if x["rel"] is None or x["rel"] > 1e-6]

    if q1_pass and q3_pass:
        verdict = "COLUMN_BAND_VALIDATED"
    elif not q1_pass and not q3_pass:
        verdict = "COLUMN_RANK_ONLY"
    else:
        verdict = "COLUMN_PARTIAL_BAND"

    hetero = [k for k, e in zip(rows, rate_err) if e > 0.375]
    reconsider = len(hetero) > (len(rows) / 3.0)

    summary = dict(
        prereg="lab/s124_prereg.md", protocol="s110", n_draws=NDRAW,
        n_cells_raw=len(cells), n_ok=len(ok), n_error=len(err), n_joined=len(joined),
        n_rows=len(rows), n_positive_cells=len(pos),
        q1=dict(cells=len(ratios), in_band=len(in_band), frac=round(q1_frac, 4),
                ratios_min=round(min(ratios), 4) if ratios else None,
                ratios_max=round(max(ratios), 4) if ratios else None,
                out_of_band=oob,
                draw0=dict(cells=len(d0), in_band=len(d0_in),
                           frac=round(len(d0_in) / len(d0), 4) if d0 else None),
                pass_=q1_pass),
        q2=dict(rank=rank, pass_=q2_pass),
        q3=dict(mae=round(mae, 4), sign_bad=sign_bad, pass_=q3_pass),
        q4=per_row,
        k1=dict(n=len(k1), bad=k1_bad),
        k2=dict(expected=19 * NDRAW, got=len(ok)),
        errors={f"L{c['level']}-{c['pid']}-d{c['draw']}": c.get("error") for c in err},
        verdict=verdict,
        reconsider_if=dict(fired=reconsider, heterogeneous_rows=hetero),
        per_row=per_row,
    )
    json.dump(summary, open(os.path.join(OUT, "s124_summary.json"), "w"), indent=1)
    print(json.dumps({k: summary[k] for k in ("n_ok", "n_error", "n_joined", "n_rows",
                                              "n_positive_cells", "q1", "q2", "q3", "k1", "k2",
                                              "verdict", "reconsider_if")}, indent=1))
    print("per-row:")
    for k, v in per_row.items():
        print(k, v["label"], "pred_rate", v["pred_rate"], "meas_rate", v["meas_rate"],
              "err", v["rate_err"], "cv", v["meas_cv"], "spear", v["within_row_spearman"])


if __name__ == "__main__":
    main()
