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

ans = open('/Users/ckorhonen/rstation/kernelbench/lab/meta_reflection_answer_x1Uy71f1GOVsmCQt.md').read()
print('answer words', len(ans.split()))
s, b = call('POST', '/meta-reflection', {'reflection_id': 'x1Uy71f1GOVsmCQt', 'answer': ans})
print('POST reflection', s, json.dumps(b)[:600])

s, b = call('GET', '/home')
print('\n== home', s)
d = b.get('data', b)
print(json.dumps(d, indent=1)[:5000])
