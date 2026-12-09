#!/usr/bin/env python3
"""kb_probe — regenerate one task's reference certificate from the committed rows.

Usage:
    python lab/kb_probe.py --level 2 --pid 14
    python lab/kb_probe.py --level 2 --pid 14 --json
    python lab/kb_probe.py --list

CPU only: no GPU, no network, no torch. It reads the shipped row-streams and summaries and prints the
fields the paper's certificate tuple defines: engine label(s), rho_pe, rho_proxy, frac_over at the four
gates, sigma, rms_C where the row carries them, plus the profile cell if that task is one of the five
mechanism cells. Paths resolve under a repo layout (lab/results) or a package layout (../results), plain
or gzip, through _kb_open.
"""
import argparse
import gzip
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CANDIDATES = [os.path.join(HERE, "results"), os.path.join(os.path.dirname(HERE), "results"),
              os.path.join(HERE, "..", "results"), os.path.join(os.path.dirname(HERE), "lab", "results")]


def _kb_res_dir():
    for d in CANDIDATES:
        if os.path.isdir(d):
            return os.path.normpath(d)
    raise FileNotFoundError("no results dir found from " + HERE)


def _kb_open(name):
    """Open a result file plain or gzipped, wherever it lives."""
    d = _kb_res_dir()
    p = os.path.join(d, name)
    if os.path.exists(p):
        return open(p, "rt")
    if os.path.exists(p + ".gz"):
        return gzip.open(p + ".gz", "rt")
    raise FileNotFoundError(name)


def _rows(name):
    with _kb_open(name) as f:
        return [json.loads(l) for l in f if l.strip()]


def _json(name):
    with _kb_open(name) as f:
        return json.load(f)


def census_row(level, pid):
    s = _json("s193_level_census_summary.json")
    for r in s["scored"]:
        if r["level"] == level and r["problem_id"] == pid:
            return r, s
    return None, s


def profile_cell(level, pid):
    try:
        s186 = _json("s186_summary.json")
    except FileNotFoundError:
        return None
    for c in s186["cells"]:
        if c["level"] == level and c["pid"] == pid:
            return c
    return None


def log_refit(level, pid):
    try:
        s194 = _json("s194_log_refit.json")
    except FileNotFoundError:
        return None
    return [c for c in s194["cells"] if c["pid"] == pid]


def certificate(level, pid):
    row, summary = census_row(level, pid)
    out = {"level": level, "problem_id": pid, "census_member": row is not None}
    if row is None:
        return out
    out.update({
        "name": row["name"],
        "identity_ok": row["identity_ok"],
        "op_class": row.get("op_class"),
        "engine_label": row.get("engine"),
        "engine_class_october": row.get("oct_engine_class"),
        "rho_pe_1e-4": row.get("rho_pe"),
        "rho_proxy_october_scale": row.get("rho_proxy"),
        "frac_pe_1e-4": row.get("frac_pe"),
        "n_over_1e-4": row.get("n_over"),
        "n_total": row.get("n_total"),
        "october_rho_strict": row.get("oct_rho_strict"),
        "october_frac_strict": row.get("oct_frac_strict"),
        "exceeds_1e-4": row.get("exceed_1e-4"),
        "gate_vector_row": summary["gate_vector"],
        "statistic_divergence": bool(row.get("rho_pe", 0) >= 1 and row.get("rho_proxy", 1) < 1),
    })
    cell = profile_cell(level, pid)
    if cell:
        out["profile_w1"] = {k: cell["arms"]["w1"]["fit"].get(k)
                             for k in ("A", "B", "c_star", "r2")}
        out["profile_note"] = "variance-space fit (s186); see s194/s194b for the log-space refit"
    lr = log_refit(level, pid)
    if lr:
        out["log_space_refit"] = [{"arm": c["arm"], "A_log": c["M3"]["A"], "B_log": c["M3"]["B"],
                                   "pred_over_meas_bottom": c["M3"]["pred_over_meas_bottom"]} for c in lr]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int)
    ap.add_argument("--pid", type=int)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        s = _json("s193_level_census_summary.json")
        for r in s["scored"]:
            print(f"L{r['level']}/{r['problem_id']} {r['op_class']:16s} rho_pe={r['rho_pe']:.4g} "
                  f"rho_proxy={r['rho_proxy']:.4g} over={r['n_over']}")
        return 0
    if a.level is None or a.pid is None:
        ap.error("--level and --pid are required (or use --list)")
    cert = certificate(a.level, a.pid)
    if a.json:
        print(json.dumps(cert, indent=1))
    else:
        for k, v in cert.items():
            print(f"{k:24s} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
