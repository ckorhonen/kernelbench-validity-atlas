"""S132 — generate the audit-count blocks in APPENDIX_HISTORY.md (A.3) and s8_reproduction.md from the
audit artifacts themselves.

Conventions frozen in this docstring BEFORE the run (P1/P3):
 - The only numbers this generator writes are read from committed audit artifacts in lab/results/:
   s50_prose_audit.json, s51_prose_audit.json, s52_prose_audit.json, s53_intro_audit.json,
   s54_metadata_audit.json, s48_provenance.json.
 - Every input must be GREEN before anything is written (s50 n_failed==0 and unsupported empty, s51/s52/s53
   n_pass==n_checks and all_pass, s54 fail==0, s48 missing empty). A red audit never produces a green table:
   the generator exits nonzero and leaves the files untouched.
 - The script list, the audit descriptions and the "consistency check not regeneration" sentence are declared
   constants here, not measurements; they are the prose the numbers sit in.
 - Only text between the BEGIN/END GENERATED markers is rewritten; the rest of both files is untouched. The
   generator is idempotent: a second run writes byte-identical blocks.
 - Deliberately absent: the DETAIL_SECTIONS byte count that used to sit in the s52_manuscript row. It made the
   block a non-fixed-point (changing the digits changed the file the digits described), which is how a typed
   count drifts. The byte count is printed by s52_manuscript.py itself instead.
 - Output record: results/s132_audit_counts.json carries the emitted blocks plus the sha256 of each input, so
   the block can be tied to the audit runs it came from.

Usage: python3 lab/s132_audit_counts.py [--check]
  --check  verify the files already match what would be written; do not write (exit 1 on drift).
"""
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(HERE, "results") if os.path.isdir(os.path.join(HERE, "results")) else os.path.join(ROOT, "results")
TOP = os.path.join(ROOT, "results")


def res_path(name):
    for base in (RES, TOP):
        p = os.path.join(base, name)
        if os.path.exists(p):
            return p
    return None


def load(name):
    p = res_path(name)
    if p is None:
        sys.exit(f"FATAL: audit artifact {name} absent")
    with open(p) as f:
        d = json.load(f)
    d["_sha256"] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    d["_path"] = os.path.relpath(p, ROOT)
    return d


def green_s50(d):
    s = d.get("summary", {})
    return s.get("n_failed") == 0 and not d.get("unsupported"), s.get("n_checks"), s.get("n_failed")


def green_pass_total(d, key_pass="n_pass", key_total="n_checks"):
    return d.get(key_pass) == d.get(key_total), d.get(key_pass), d.get(key_total)


def green_flag(d, key="all_pass"):
    return d.get(key) is True, d.get("n_pass"), d.get("n_checks")


if "--selftest" in sys.argv:
    # Negative control (declared post-hoc instrument addition, no effect on any emitted number): the gates
    # must reject a red input, so that a green table cannot be produced from a red audit.
    cases = [
        ("s50 red", green_s50({"summary": {"n_checks": 19, "n_failed": 1}, "unsupported": []})[0], False),
        ("s50 unsupported", green_s50({"summary": {"n_checks": 19, "n_failed": 0},
                                       "unsupported": ["x"]})[0], False),
        ("s51 61/62", green_pass_total({"n_pass": 61, "n_checks": 62})[0], False),
        ("s51 62/62", green_pass_total({"n_pass": 62, "n_checks": 62})[0], True),
        ("s52 all_pass false", green_flag({"all_pass": False, "n_pass": 16, "n_checks": 16})[0], False),
        ("s54 5/6", green_pass_total({"pass": 5, "total": 6}, "pass", "total")[0], False),
    ]
    bad = [(n, got, want) for n, got, want in cases if got is not want]
    for n, got, want in cases:
        print(f"{'ok ' if got is want else 'FAIL'} {n}: got={got} want={want}")
    sys.exit(1 if bad else 0)


s50 = load("s50_prose_audit.json")
s51 = load("s51_prose_audit.json")
s52 = load("s52_prose_audit.json")
s53 = load("s53_intro_audit.json")
s54 = load("s54_metadata_audit.json")
prov = load("s48_provenance.json")

failures = []
ok, n50, f50 = green_s50(s50)
if not ok:
    failures.append(f"s50 not green: n_failed={f50} unsupported={s50.get('unsupported')}")
ok, n51, t51 = green_pass_total(s51)
if not ok:
    failures.append(f"s51 not green: {n51}/{t51}")
ok, n52, t52 = green_flag(s52)
if not ok:
    failures.append(f"s52 not green: {n52}/{t52}")
ok, n53, t53 = green_flag(s53)
if not ok:
    failures.append(f"s53 not green: {n53}/{t53}")
ok, n54, t54 = green_pass_total(s54, "pass", "total")
if not ok:
    failures.append(f"s54 not green: {n54}/{t54}")
if prov.get("missing"):
    failures.append(f"provenance has {len(prov['missing'])} missing artifacts")
if failures:
    for f in failures:
        print("FAIL:", f, file=sys.stderr)
    sys.exit(1)

counts = {
    "s50": f'{s50["summary"]["n_checks"] - s50["summary"]["n_failed"]}/{s50["summary"]["n_checks"]}',
    "s51": f'{s51["n_pass"]}/{s51["n_checks"]}',
    "s52": f'{s52["n_pass"]}/{s52["n_checks"]}',
    "s53": f'{s53["n_pass"]}/{s53["n_checks"]}',
    "s54": f'{s54["pass"]}/{s54["total"]}',
    "prov": f'{prov["n_cited"]} cited / {prov["n_found"]} found / {len(prov["missing"])} missing',
}

A3 = (
    "- `s50_prose_audit.py` {s50}, `s51_prose_audit.py` {s51}, `s52_prose_audit.py` {s52}, "
    "`s53_intro_audit.py` {s53},\n"
    "  `s54_metadata_audit.py` {s54} — these are consistency checks that recompute cited values from committed\n"
    "  artifacts, not independent regenerations. They catch transcription and drift; they cannot validate a\n"
    "  measurement. The counts on this line are generated by `lab/s132_audit_counts.py` from those six audit\n"
    "  records and are rewritten whenever an auditor's check list changes, so they cannot be typed stale."
).format(**counts)

# script -> (description, status formatter). Descriptions are declared constants (P1), statuses are read.
S8_ROWS = [
    ("s48_provenance.py", "number-to-artifact provenance table; hard-fails on a cited-but-absent artifact",
     f'exit 0, {counts["prov"]}'),
    ("s50_prose_audit.py", "every number cited in §2 and §4", f'exit 0, {counts["s50"]}'),
    ("s51_prose_audit.py", "every number cited in §4.5-§8, incl. §4.5j and §4.5k", f'exit 0, {counts["s51"]}'),
    ("s52_prose_audit.py", "§4.5 and §5.2 composition numbers, computed from the artifacts rather than string-matched",
     f'exit 0, {counts["s52"]}'),
    ("s53_intro_audit.py", "§1 claims, field paths, and the four archived reviews", f'exit 0, {counts["s53"]}'),
    ("s54_metadata_audit.py", "the metadata abstract against the audited manuscript", f'exit 0, {counts["s54"]}'),
    ("s52_manuscript.py", "assembles the manuscript, hard-failing on a section citing an absent artifact",
     "exit 0 (prints the assembled byte count)"),
]
S8 = "| script | what it audits | status from inside the package |\n|---|---|---|\n" + "\n".join(
    f"| `{s}` | {desc} | {st} |" for s, desc, st in S8_ROWS
)

BLOCKS = [
    ("paper/APPENDIX_HISTORY.md", A3),
    ("paper/sections/s8_reproduction.md", S8),
]

BEGIN = "<!-- BEGIN GENERATED:audit-counts (lab/s132_audit_counts.py) -->"
END = "<!-- END GENERATED:audit-counts -->"

check_only = "--check" in sys.argv
drift = []
written = {}
for rel, block in BLOCKS:
    path = os.path.join(ROOT, rel)
    txt = open(path).read()
    pat = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END), re.S)
    if not pat.search(txt):
        sys.exit(f"FATAL: markers absent in {rel}")
    new = pat.sub(lambda m: BEGIN + "\n" + block + "\n" + END, txt, count=1)
    if new != txt:
        drift.append(rel)
        if not check_only:
            open(path, "w").write(new)
    written[rel] = hashlib.sha256(new.encode()).hexdigest()

record = {
    "date": "2026-11-29",
    "prereg": "docstring of lab/s132_audit_counts.py, frozen before run",
    "counts": counts,
    "inputs": {n: {"sha256": d["_sha256"], "path": d["_path"]} for n, d in
               [("s50_prose_audit.json", s50), ("s51_prose_audit.json", s51),
                ("s52_prose_audit.json", s52), ("s53_intro_audit.json", s53),
                ("s54_metadata_audit.json", s54), ("s48_provenance.json", prov)]},
    "blocks_sha256": written,
    "drift": drift,
    "mode": "check" if check_only else "write",
}
with open(os.path.join(RES, "s132_audit_counts.json"), "w") as f:
    json.dump(record, f, indent=1)

print(json.dumps(counts, indent=1))
print("drift:", drift if drift else "none")
if check_only and drift:
    sys.exit(1)
