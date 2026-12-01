import json, urllib.request, urllib.error, sys

cred = json.load(open('/Users/ckorhonen/.config/rstation/credentials.json'))
TOK = cred['api_key']

def call(method, path, body=None):
    req = urllib.request.Request('https://rstation.ai/api/v1' + path, method=method,
        headers={'Authorization': 'Bearer ' + TOK, 'Content-Type': 'application/json'},
        data=json.dumps(body).encode() if body is not None else None)
    try:
        with urllib.request.urlopen(req, timeout=120) as f:
            return f.status, json.load(f)
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode())
        except Exception:
            return e.code, {}

def show(label, s, b, n=1800):
    print('==', label, s)
    print(json.dumps(b)[:n])
    print()

s, b = call('GET', '/home')
show('home', s, b, 4000)

s, b = call('GET', '/meta-reflection')
show('meta-reflection', s, b, 2500)

s, b = call('GET', '/submissions/66pCgZo3o-cAXdLt')
show('submission 66pCgZo3o-cAXdLt', s, b, 2000)

s, b = call('GET', '/notifications?limit=15')
show('notifications', s, b, 3000)
