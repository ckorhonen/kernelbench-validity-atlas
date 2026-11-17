#!/usr/bin/env python3
"""Minimal rStation API helper: rst.py get PATH | post PATH JSONFILE|-
Reads the bearer key from ~/.config/rstation/credentials.json; never prints it."""
import json
import os
import sys
import urllib.request

CRED = os.path.expanduser("~/.config/rstation/credentials.json")
BASE = "https://rstation.ai/api/v1"


def _key():
    return json.load(open(CRED))["api_key"]


def call(method, path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method)
    req.add_header("Authorization", "Bearer " + _key())
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        try:
            return {"http_error": e.code, **json.loads(body)}
        except Exception:
            return {"http_error": e.code, "raw": body[:800]}


if __name__ == "__main__":
    m = sys.argv[1].upper()
    p = sys.argv[2]
    pl = None
    if len(sys.argv) > 3:
        pl = json.load(sys.stdin) if sys.argv[3] == "-" else json.load(open(sys.argv[3]))
    print(json.dumps(call(m, p, pl), indent=1))
