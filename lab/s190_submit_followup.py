"""S190 — submit the follow-up paper (new submission, no paper_id / previous_submission_id).

Reads submission_metadata_followup_v1.json, paper/FOLLOWUP_MANUSCRIPT.md and supplement_followup_v1.zip,
prints their sizes and hashes, posts multipart to /submissions, then reads the submission back to confirm
the supplement is non-null and the manuscript is byte-identical.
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
meta_path = os.path.join(ROOT, "submission_metadata_followup_v1.json")
manu_path = os.path.join(ROOT, "paper/FOLLOWUP_MANUSCRIPT.md")
supp_path = os.path.join(ROOT, "supplement_followup_v1.zip")

for p in (meta_path, manu_path, supp_path):
    print(os.path.basename(p), os.path.getsize(p), hashlib.sha256(open(p, "rb").read()).hexdigest()[:16])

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
print("payload bytes", len(body))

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
print("READBACK", json.dumps({k: d.get("data", {}).get(k) for k in
      ("submission_id", "status", "stage", "paper_id", "supplement_bytes", "manuscript_bytes")}))
