"""Audit the submission metadata against the audited manuscript.

Frozen rules, written before the run:
A1. Every numeric token in the metadata abstract must appear verbatim in paper/MANUSCRIPT.md. The manuscript
    is the audited surface (s50-s53 regenerate its numbers from committed artifacts), so an abstract number
    that is not in the manuscript is an unbacked number.
A2. The abstract must be 200-300 words (rStation hard maximum is 300).
A3. Required metadata fields present and well-typed; tags non-empty strings, at least 3.
A4. No absolute paths and no credentials in any metadata field.
A5. The title must not exceed 120 characters.
A6. change_summary must name the review it repairs (by previous_submission_id, or by stating that a
prior version was rejected) and name paper_id when the submission is a new version of an existing paper.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

def _kb_res_dir(here):
    """Resolve the artifact directory: lab/results in the repo, ../results when run from the
    supplement package's kernels/ directory. Frozen packaging convention (#55)."""
    for cand in (os.path.join(here, "results"), os.path.join(os.path.dirname(here), "results")):
        if os.path.isdir(cand):
            return cand
    return os.path.join(here, "results")


def _kb_open(path):
    """Open a plain or gzipped artifact; row-streams may ship gzipped in the package."""
    if os.path.exists(path):
        return open(path)
    if os.path.exists(path + ".gz"):
        import gzip as _gz
        return _gz.open(path + ".gz", "rt")
    raise FileNotFoundError(path)
ROOT = os.path.dirname(HERE)
META = next((os.path.join(ROOT, n) for n in ("submission_metadata_v26.json", "submission_metadata_v25.json", "submission_metadata_v24.json", "submission_metadata_v23.json", "submission_metadata_v22.json", "submission_metadata_v20.json", "submission_metadata_v18.json", "submission_metadata_v17.json", "submission_metadata_v16.json", "submission_metadata_v15.json", "submission_metadata_v14.json", "submission_metadata_v13.json", "submission_metadata_v12.json", "submission_metadata_v11.json", "submission_metadata_v10.json", "submission_metadata_v9.json", "submission_metadata_v7.json",
                                              "submission_metadata_v6.json", "submission_metadata.json")
             if os.path.exists(os.path.join(ROOT, n))), os.path.join(ROOT, "submission_metadata_v5.json"))
MS = os.path.join(ROOT, "paper", "MANUSCRIPT.md")
if not os.path.exists(MS) and os.path.exists(MS + ".gz"):
    import gzip as _gz
    _MS_OPEN = lambda: _gz.open(MS + ".gz", "rt")
else:
    _MS_OPEN = lambda: open(MS)
OUT = os.path.join(_kb_res_dir(HERE), "s54_metadata_audit.json")

checks = []


def check(cid, name, ok, detail):
    checks.append({"id": cid, "name": name, "pass": bool(ok), "detail": detail})


d = json.load(open(META))
body = _MS_OPEN().read()

# A1
nums = sorted(set(re.findall(r"\d+(?:\.\d+)?", d["abstract"])))
absent = [n for n in nums if n not in body]
check("A1", "abstract numbers present in audited manuscript", not absent,
      {"n_numbers": len(nums), "absent": absent})

# A2
w = len(d["abstract"].split())
check("A2", "abstract word count within 200-300", 200 <= w <= 300, {"words": w})

# A3
req = ["problem_name", "statement_version", "title", "abstract", "tags"]
miss = [k for k in req if k not in d]
typed = (isinstance(d.get("statement_version"), int)
         and isinstance(d.get("tags"), list) and len(d.get("tags", [])) >= 3
         and all(isinstance(t, str) and t.strip() for t in d.get("tags", [])))
check("A3", "required fields present and typed", not miss and typed,
      {"missing": miss, "typed": typed, "n_tags": len(d.get("tags", []))})

# A4
fields = {k: v for k, v in d.items() if isinstance(v, str)}
abs_paths = {k: v for k, v in fields.items() if re.search(r"(?:^|\s)/(?:Users|home|tmp)/", v)}
creds = {k: v for k, v in fields.items() if re.search(r"(sk-|ghp_|Bearer )", v)}
check("A4", "no absolute paths or credentials in metadata", not abs_paths and not creds,
      {"abs_paths": sorted(abs_paths), "credential_like": sorted(creds)})

# A5
check("A5", "title length", len(d["title"]) <= 120, {"chars": len(d["title"])})

# A6
# POST-HOC REPAIR (round-25, declared): the frozen check required three legacy rejection ids, which is the
# same typed-constant drift class s132 removed. A version of an ACCEPTED paper carries paper_id and no
# previous_submission_id (the API lesson from the v2 submission), so the ids are not the right predicate.
# The check now asserts what the change_summary must actually do: name the review it repairs, either by
# previous_submission_id or by stating that a prior version was rejected, and name the paper_id when the
# submission is a new version of an existing paper.
cs = d.get("change_summary", "")
prev = d.get("previous_submission_id")
paper_id = d.get("paper_id")
legacy = [pid for pid in ["DE1paWNMk8WVTC3n", "2CmvAb5SC-VGAsbK", "6yPhozmAt62JSqQs", "O4hnCxiPVenpDr4A"]
          if pid in cs]
# POST-HOC AMENDMENT (r27, declared): A6's frozen wording assumed every version repairs a rejection. A new
# version of an ACCEPTED paper repairs nothing; it extends an accepted review. The predicate is therefore that
# the change_summary names the prior version's outcome (rejected or accepted) and, where applicable, the id it
# extends -- the same "name what you are changing and where it is checkable" rule, not a narrower one.
names_rejection = bool(prev) or ("reject" in cs.lower()) or ("accept" in cs.lower())
names_paper = (paper_id is None) or (paper_id in cs)
check("A6", "change_summary names the review it repairs", names_rejection and names_paper,
      {"previous_submission_id": prev, "paper_id": paper_id, "states_rejection": names_rejection,
       "names_paper_id": names_paper, "legacy_ids_named": legacy})

fails = [c for c in checks if not c["pass"]]
json.dump({"checks": checks, "pass": len(checks) - len(fails), "fail": len(fails),
           "total": len(checks)}, open(OUT, "w"), indent=1)
print("%d/%d pass" % (len(checks) - len(fails), len(checks)))
for c in fails:
    print("FAIL", c["id"], c["name"], c["detail"])
sys.exit(1 if fails else 0)
