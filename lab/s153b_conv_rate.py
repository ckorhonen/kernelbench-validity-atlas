"""s153b_conv_rate_extension — DECLARED POST-HOC extension of s153 to the conv families.

s153's prereg population was four matmul families and found no cell with 0 < A < 1 (every cell
unanimous), so its kill clause could only be decided on T2 separation. The conv population
carries real 16-draw ensembles (s109/s110/s109b), which is where a draw-dependent verdict can
actually appear, so this leg is declared post-hoc and reported separately rather than folded
into the frozen verdict.

Population: s110_band.jsonl (23 conv/conv_transpose tasks x 16 draws, recorded), rho_ew under
the strict predicate, plus the same rows' bench-gate rho. Same definitions as s153: Wilson
interval on the admission rate at the 1e-4 gate, margin interval, separation ratio.

Declared outcome classes: MIXED_CELL (0<A<1 at 1e-4), UNANIMOUS_PASS, UNANIMOUS_EXCEED.
Secondary: for each mixed cell, whether the bench 1e-2 gate is unanimous (i.e. whether the
draw-dependence survives the shipped gate).

Outputs: results/s153b_conv_rate.json
"""
import json, os, math, itertools

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
if not os.path.isdir(RES):
    RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
Z = 1.959964


def wilson(k, n, z=Z):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


rows = [json.loads(l) for l in open(os.path.join(RES, 's110_band.jsonl')) if l.strip()]
from collections import defaultdict
strict = defaultdict(list)
bench = defaultdict(list)
names = {}
for r in rows:
    key = (r['level'], r['problem_id'])
    names[key] = r['name']
    s = r.get('strict') or {}
    b = r.get('bench') or {}
    if s.get('rho_ew') is not None:
        strict[key].append(float(s['rho_ew']))
    if b.get('rho_ew') is not None:
        bench[key].append(float(b['rho_ew']))

cells = []
for key in sorted(strict):
    v = strict[key]
    n = len(v)
    k = sum(1 for x in v if x > 1.0)
    lo, hi = wilson(k, n)
    bv = bench.get(key, [])
    bk = sum(1 for x in bv if x > 1.0)
    cells.append(dict(key=f"{key[0]}/{key[1]}", name=names[key], n=n, k=k, rate=round(k / n, 6),
                      wilson=[round(lo, 6), round(hi, 6)],
                      margin=[round(min(v), 6), round(max(v), 6)],
                      verdict='exceed' if k == n else ('pass' if k == 0 else 'mixed'),
                      bench_n=len(bv), bench_k=bk,
                      bench_verdict=('exceed' if bk == len(bv) and bv else
                                     ('pass' if bk == 0 else 'mixed'))))

mixed = [c for c in cells if c['verdict'] == 'mixed']
mixed_bench_survives = [c for c in mixed if c['bench_verdict'] == 'mixed']

sep = []
for a, b in itertools.combinations([c for c in cells if c['verdict'] == 'pass'], 2):
    ha, hb = a['margin'][1], b['margin'][1]
    if min(ha, hb) <= 0:
        continue
    s = max(ha / hb, hb / ha)
    disjoint = a['margin'][1] < b['margin'][0] or b['margin'][1] < a['margin'][0]
    if disjoint and s >= 1.25:
        sep.append(dict(a=a['key'], b=b['key'], sep=round(s, 4),
                        margin_a=a['margin'], margin_b=b['margin']))

summary = dict(
    declared="post-hoc extension of s153 (conv families); s153 frozen population was matmul only",
    population='s110_band.jsonl 23 tasks x 16 draws',
    n_cells=len(cells),
    counts=dict(**{'pass': sum(1 for c in cells if c['verdict'] == 'pass')},
                exceed=sum(1 for c in cells if c['verdict'] == 'exceed'),
                mixed=len(mixed)),
    mixed_cells=[dict(key=c['key'], name=c['name'], n=c['n'], k=c['k'], rate=c['rate'],
                      wilson=c['wilson'], margin=c['margin'], bench_verdict=c['bench_verdict'])
                 for c in mixed],
    mixed_at_bench_gate=len(mixed_bench_survives),
    separated_pass_pairs=len(sep),
    sep_pairs=sorted(sep, key=lambda x: -x['sep'])[:12],
    verdict=('RATE_DRAW_DEPENDENT' if mixed else 'RATE_UNANIMOUS_ON_CONV'),
    non_claims=['16 draws per cell', 'one recorded ensemble', 'draws not independent of harness seed convention',
                'rate over draws is not a rate over seeds', 'post-hoc: not covered by s153 kill clause'],
)
json.dump(summary, open(os.path.join(RES, 's153b_conv_rate.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k not in ('mixed_cells', 'sep_pairs')}, indent=1))
for c in mixed:
    print(c['key'], c['name'][:45], 'n', c['n'], 'k', c['k'], 'rate %.3f' % c['rate'], 'margin', c['margin'],
          'bench', c['bench_verdict'], 'bench_k', c['bench_k'])
