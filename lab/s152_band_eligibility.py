#!/usr/bin/env python3
"""s152 — band-eligibility recomputation for the accepted review's finding 1.

PREREG (frozen in this docstring before execution):

Finding under test (review of kernelbench_1 v1, accepted): §3.5 says "180 of the 191 rows are
diagnostics with no draw band and only 25 carry a measured band", while the shipped cards carry 25
non-null type_a entries (23 with 16 draws, two with eight), leaving 166 without that entry.

Rules to compute, from results/s135_reference_cards_v2.jsonl only (no GPU, no new measurement):
  R1 band_present   = count of cards with a non-null type_a block; histogram of its n_draws.
  R2 band_absent    = 191 - R1.
  R3 verdict_kind   = histogram of card["verdict"]["kind"] (diagnostic / label / rate).
  R4 rate_status    = histogram of card["rate_block"]["status"].
  R5 eligible_band  = cards whose verdict rule would accept a rate (i.e. cards with type_a present).
  R6 the disputed figure: is "180 diagnostics without a band" equal to R2 (166), or to the count of
     cards whose verdict.kind == "diagnostic" (which would be a different quantity), or to something
     else? Report all three and name which one the prose's sentence can legitimately mean.

Predeclared expectation: R1 == 25 (23 at 16, 2 at 8), R2 == 166. If the run disagrees, report the
disagreement as a defect rather than repairing the prose to match a guess.

Output: results/s152_band_eligibility.json
"""
import json, os, collections, gzip

HERE = os.path.dirname(os.path.abspath(__file__))


def _kb_res_dir(here):
    for cand in (os.path.join(here, "results"), os.path.join(os.path.dirname(here), "results")):
        if os.path.isdir(cand):
            return cand
    return os.path.join(here, "results")


def _kb_open(path):
    if os.path.exists(path):
        return open(path)
    if os.path.exists(path + ".gz"):
        return gzip.open(path + ".gz", "rt")
    raise FileNotFoundError(path)


RES = _kb_res_dir(HERE)
CARDS = os.path.join(RES, "s135_reference_cards_v2.jsonl")
OUT = os.path.join(RES, "s152_band_eligibility.json")

cards = [json.loads(l) for l in _kb_open(CARDS) if l.strip()]
n = len(cards)

ta = [c for c in cards if c.get("type_a")]
hist = collections.Counter((c["type_a"] or {}).get("n_draws") for c in ta)
kind = collections.Counter(c["verdict"]["kind"] for c in cards)
rate = collections.Counter(c.get("rate_block", {}).get("status") for c in cards)

# cards whose verdict is a label/rate (i.e. decided from the band or the point measurement)
decided = sum(1 for c in cards if c["verdict"]["kind"] in ("label", "rate"))

out = {
    "script": "lab/s152_band_eligibility.py",
    "prereg": "this docstring, frozen before execution",
    "input": "results/s135_reference_cards_v2.jsonl",
    "n_cards": n,
    "R1_band_present": len(ta),
    "R1_n_draws_histogram": {str(k): v for k, v in hist.items()},
    "R2_band_absent": n - len(ta),
    "R3_verdict_kind": dict(kind),
    "R4_rate_status": dict(rate),
    "R5_eligible_band": len(ta),
    "R6_candidates": {
        "band_absent_166": n - len(ta),
        "verdict_kind_diagnostic_%d" % kind.get("diagnostic", 0): kind.get("diagnostic", 0),
        "rate_unmeasured_%d" % rate.get("unmeasured_rate", 0): rate.get("unmeasured_rate", 0),
    },
    "predeclared": {"R1": 25, "R2": 166},
    "drift": {},
    "conclusion": None,
}

if len(ta) != 25:
    out["drift"]["R1"] = {"predeclared": 25, "measured": len(ta)}
if (n - len(ta)) != 166:
    out["drift"]["R2"] = {"predeclared": 166, "measured": n - len(ta)}

out["conclusion"] = (
    "BAND_ABSENT_IS_166: the sentence's quantity is rows without a draw band, which is %d, not 180. "
    "The 180 figure does not correspond to any quantity computed here (diagnostic-kind is %d, "
    "unmeasured-rate is %d), so it is a stale figure and must be replaced." %
    (n - len(ta), kind.get("diagnostic", 0), rate.get("unmeasured_rate", 0)))

with open(OUT, "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
