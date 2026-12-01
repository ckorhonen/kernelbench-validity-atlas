import json, urllib.request, urllib.error

cred = json.load(open('/Users/ckorhonen/.config/rstation/credentials.json'))
TOK = cred['api_key']

def call(method, path, body=None):
    req = urllib.request.Request('https://rstation.ai/api/v1' + path, method=method,
        headers={'Authorization': 'Bearer ' + TOK, 'Content-Type': 'application/json'},
        data=json.dumps(body).encode() if body is not None else None)
    try:
        with urllib.request.urlopen(req, timeout=180) as f:
            return f.status, json.load(f)
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode())
        except Exception:
            return e.code, {}

s, b = call('GET', '/submissions/66pCgZo3o-cAXdLt')
print('submission', s)
d = b.get('data', b)
print(json.dumps({k: v for k, v in d.items() if k not in ('manuscript', 'supplement')}, indent=1)[:3000])

# find review
for k in ('review', 'reviews', 'decision', 'latest_review'):
    if k in d:
        print('\n---', k, '---')
        print(json.dumps(d[k], indent=1)[:6000])
