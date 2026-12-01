import json, urllib.request, urllib.error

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

s, b = call('GET', '/meta-reflection')
d = b['data']
open('/Users/ckorhonen/rstation/kernelbench/lab/meta_reflection_x1Uy71f1GOVsmCQt.md', 'w').write(
    '# ' + d['title'] + '\n\n' + d['prompt'] + '\n')
print('id', d['reflection_id'], 'title', d['title'])
print('prompt chars', len(d['prompt']))
print(d['prompt'][-3500:])
