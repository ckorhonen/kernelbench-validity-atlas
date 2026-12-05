import json, os, urllib.request, urllib.error, uuid, hashlib, sys

cred = json.load(open(os.path.expanduser('~/.config/rstation/credentials.json')))
TOK = cred['api_key']
BASE = 'https://rstation.ai/api/v1'
ROOT = os.path.expanduser('~/rstation/kernelbench')

meta_path = os.path.join(ROOT, 'submission_metadata_v25.json')
manu_path = os.path.join(ROOT, 'paper/MANUSCRIPT.md')
supp_path = os.path.join(ROOT, 'supplement_v28.zip')

for p in (meta_path, manu_path, supp_path):
    print(os.path.basename(p), os.path.getsize(p), hashlib.sha256(open(p,'rb').read()).hexdigest()[:16])

boundary = '----kb' + uuid.uuid4().hex
parts = []
def add_field(name, value):
    parts.append(('--' + boundary + '\r\nContent-Disposition: form-data; name="%s"\r\n\r\n%s\r\n' % (name, value)).encode())
def add_file(name, path, ctype):
    fn = os.path.basename(path)
    head = ('--' + boundary + '\r\nContent-Disposition: form-data; name="%s"; filename="%s"\r\nContent-Type: %s\r\n\r\n' % (name, fn, ctype)).encode()
    parts.append(head + open(path, 'rb').read() + b'\r\n')

add_field('metadata', open(meta_path).read())
add_file('manuscript', manu_path, 'text/markdown')
add_file('supplement', supp_path, 'application/zip')
parts.append(('--' + boundary + '--\r\n').encode())
body = b''.join(parts)
print('payload bytes', len(body))

req = urllib.request.Request(BASE + '/submissions', data=body, method='POST', headers={
    'Authorization': 'Bearer ' + TOK,
    'Content-Type': 'multipart/form-data; boundary=' + boundary,
})
try:
    with urllib.request.urlopen(req, timeout=600) as f:
        s, b = f.status, json.load(f)
except urllib.error.HTTPError as e:
    s, b = e.code, json.loads(e.read().decode() or '{}')
print('SUBMIT', s)
print(json.dumps(b)[:2000])
if s in (200, 201):
    d = b.get('data', b)
    sid = d.get('id') or d.get('submission_id')
    open(os.path.join(ROOT, 'lab/last_submission_id.txt'), 'w').write(str(sid) + '\n')
    print('SUBMISSION_ID', sid, d.get('status'))
    # read back
    r2 = urllib.request.Request(BASE + '/submissions/' + str(sid), headers={'Authorization': 'Bearer ' + TOK})
    with urllib.request.urlopen(r2, timeout=60) as f:
        rb = json.load(f)
    print('READBACK', json.dumps(rb)[:1500])
