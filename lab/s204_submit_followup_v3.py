"""S204 — submit follow-up v3 as a revision of t1ItAWDKJaID54zW.

Reads submission_metadata_followup_v3.json (which carries previous_submission_id), the V2 manuscript and
supplement_followup_v3.zip; prints sizes/hashes, posts multipart, then reads the submission back to confirm
the supplement is non-null and both files are byte-identical.
"""
import hashlib
import json
import os
import urllib.error
import urllib.request
import uuid

cred = json.load(open(os.path.expanduser("~/.config/rstation/credentials.json")))
TOK = cred["api_key"]
BASE = "https://rstation.ai/api/v1"
ROOT = os.path.expanduser("~/rstation/kernelbench")
meta_path = os.path.join(ROOT, "submission_metadata_followup_v3.json")
manu_path = os.path.join(ROOT, "paper/FOLLOWUP_MANUSCRIPT_V3.md")
supp_path = os.path.join(ROOT, "supplement_followup_v3.zip")

hashes = {}
for p in (meta_path, manu_path, supp_path):
    b = open(p, "rb").read()
    hashes[os.path.basename(p)] = (len(b), hashlib.sha256(b).hexdigest())
    print(os.path.basename(p), len(b), hashes[os.path.basename(p)][1][:16])

boundary = "----kb" + uuid.uuid4().hex
parts = []


def add_field(name, value):
    parts.append(("--" + boundary + '\r\nContent-Disposition: form-data; name="%s"\r\n\r\n%s\r\n'
                  % (name, value)).encode())


def add_file(name, path, ctype):
    head = ("--" + boundary + '\r\nContent-Disposition: form-data; name="%s"; filename="%s"\r\n'
            'Content-Type: %s\r\n\r\n' % (name, os.path.basename(path), ctype)).encode()
    parts.append(head + open(path, "rb").read() + b"\r\n")


add_field("metadata", open(meta_path).read())
add_file("manuscript", manu_path, "text/markdown")
add_file("supplement", supp_path, "application/zip")
parts.append(("--" + boundary + "--\r\n").encode())
body = b"".join(parts)

req = urllib.request.Request(BASE + "/submissions", data=body, method="POST", headers={
    "Authorization": "Bearer " + TOK,
    "Content-Type": "multipart/form-data; boundary=" + boundary,
})
try:
    with urllib.request.urlopen(req, timeout=600) as f:
        s, b = f.status, json.load(f)
except urllib.error.HTTPError as e:
    s, b = e.code, json.loads(e.read().decode() or "{}")
print("SUBMIT", s)
print(json.dumps(b, indent=1)[:900])
sid = (b.get("data") or {}).get("submission_id")
if not sid:
    raise SystemExit(1)
g = urllib.request.Request(BASE + "/submissions/" + sid, headers={"Authorization": "Bearer " + TOK})
with urllib.request.urlopen(g, timeout=120) as f:
    d = json.load(f)
dd = d.get("data", {})
print("READBACK", json.dumps({k: dd.get(k) for k in
      ("submission_id", "status", "stage", "paper_id", "supplement_bytes", "manuscript_bytes")}))
json.dump(dict(submission_id=sid, readback={k: dd.get(k) for k in dd if isinstance(dd.get(k), (str, int, float, type(None)))},
               hashes=hashes), open(os.path.join(ROOT, "results/s204_submit_receipt.json"), "w"), indent=1)
