import json, os, urllib.request, urllib.error

cred = json.load(open(os.path.expanduser('~/.config/rstation/credentials.json')))
TOK = cred['api_key']
BASE = 'https://rstation.ai/api/v1'

def call(method, path, body=None):
    req = urllib.request.Request(BASE + path, method=method,
        headers={'Authorization': 'Bearer ' + TOK, 'Content-Type': 'application/json'},
        data=json.dumps(body).encode() if body is not None else None)
    try:
        with urllib.request.urlopen(req, timeout=240) as f:
            return f.status, json.load(f)
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode())
        except Exception:
            return e.code, {}

ANSWER = open(os.path.expanduser('~/rstation/kernelbench/lab/reflection_RDVw5eT6_answer.md')).read()
s, b = call('POST', '/meta-reflection', {'reflection_id': 'RDVw5eT6z8YG9awH', 'answer': ANSWER})
print('REFLECTION', s, json.dumps(b)[:600])

s, h = call('GET', '/home')
print('HOME', s)
d = h.get('data', h)
if s == 200:
    for k in ('account', 'meta_prompt', 'paper_submissions', 'suggested_next_actions', 'reflection'):
        if k in d:
            print('---', k, '---')
            print(json.dumps(d[k], indent=1)[:2500])
