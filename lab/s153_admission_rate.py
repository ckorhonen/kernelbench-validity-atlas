"""s153_admission_rate_audit — does a draw-ensemble admission RATE representation separate
tasks that the scalar point verdict calls identical?

PREREG (frozen before computation; this docstring is the prereg, committed pre-run).

Motivation: the program's artifact set reduces every benchmark run to a binary verdict at one
input draw on one reference realization. The harness does not require that: it reports a trial
state over freshly drawn inputs. The meta-reflection RDVw5eT6z8YG9awH ("Change the
representation") proposes admission as a rate over a declared ensemble with the reference's own
error co-measured, and commits to this audit as its first meaningful investigation.

Population (recorded, committed artifacts only; no GPU, no new draws):
  F1 s95_draw_repeat.jsonl      8 draws x 4 K levels, rho_ref at the 1e-4 gate (matmul 1024x1024xK)
  F2 s96_amplitude_mechanism.jsonl  32 draws, K=4096, rho_ref
  F3 s99_conditioning.jsonl     5 draws x 5 conditioning levels, rho_ref
  F4 s100_depth_ladder.jsonl    16 draws x 5 tree depths, rho_vs_ref
Cells = (family, level). Draws within a cell are the recorded ensemble.

Definitions:
  A(cell)      admission rate = #{rho > 1} / n, with a Wilson 95% interval (z = 1.959964).
  M(cell)      margin interval = [min rho, max rho] across draws.
  V(cell)      point verdict = "exceed" if A > 0.5 else "pass"; "mixed" if 0 < A < 1.
  prox(cell)   max rho (the worst draw's distance from the gate; >1 means at least one draw fails).
  sep(c1,c2)   max(M(c1).hi / M(c2).hi, M(c2).hi / M(c1).hi) — margin separation ratio.

Tests:
  T1 STRUCTURAL: for every pair of cells sharing the same V, report whether the Wilson
     intervals are disjoint. Unanimous cells (A=0 or A=1) have intervals that overlap by
     construction whenever n and the outcome agree, so this is reported as a measured fact
     about the population, not asserted as a finding.
  T2 SEPARATION: among same-V pairs, list pairs whose margin intervals are disjoint AND whose
     separation ratio >= 1.25. These are the tasks the scalar verdict cannot distinguish.
  T3 EXPOSURE: count cells with 0 < A < 1 (verdict genuinely draw-dependent) and cells with
     prox >= 1 but V = "pass" (a draw-robust pass would be prox < 1; prox >= 1 with A < 0.5
     means some draws fail while the majority pass — the exposure the column cannot express).

KILL CLAUSE (predeclared): if T2 finds no same-V pair with separation ratio >= 1.25 in any
family, then on these families the scalar verdict is adequate, the rate representation ships as
a NEGATIVE result, and no rate column is added to the deliverable. Conversely, if T3 finds at
least one cell with 0 < A < 1, the verdict is draw-dependent somewhere in the recorded corpus
and the rate column ships with its Wilson interval and its n.

Non-claims: one recorded ensemble per cell; the draws are not independent of the harness's seed
convention; a rate over draws is not a rate over seeds (sylve exchange, unresolved); families
are matmul/conv only, not the full benchmark.

Outputs: results/s153_admission_rate.json
"""
import json, os, math, gzip

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
if not os.path.isdir(RES):
    RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')

Z = 1.959964


def rows(name):
    p = os.path.join(RES, name)
    op = gzip.open if name.endswith('.gz') else open
    out = []
    with op(p, 'rt') as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def wilson(k, n, z=Z):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def cellify(family, records, level_key, rho_key):
    cells = {}
    for r in records:
        if r.get('status') not in (None, 'ok'):
            continue
        lv = r.get(level_key)
        rho = r.get(rho_key)
        if lv is None or rho is None:
            continue
        cells.setdefault(lv, []).append(float(rho))
    out = []
    for lv, v in sorted(cells.items(), key=lambda kv: str(kv[0])):
        n = len(v)
        k = sum(1 for x in v if x > 1.0)
        lo, hi = wilson(k, n)
        out.append(dict(family=family, level=lv, n=n, k=k, rate=k / n,
                        wilson=[round(lo, 6), round(hi, 6)],
                        margin=[round(min(v), 6), round(max(v), 6)],
                        prox=round(max(v), 6),
                        verdict='exceed' if k == n else ('pass' if k == 0 else 'mixed')))
    return out


f1 = rows('s95_draw_repeat.jsonl')
f2 = rows('s96_amplitude_mechanism.jsonl')
f3 = rows('s99_conditioning.jsonl')
f4 = rows('s100_depth_ladder.jsonl')

cells = []
cells += cellify('s95_K', [r for r in f1], 'K', 'rho_ref')
cells += cellify('s96_K4096', [{**r, 'lv': 'K4096'} for r in f2], 'lv', 'rho_ref')
cells += cellify('s99_kappa', f3, 'level_kappa', 'rho_ref')
cells += cellify('s100_depth', f4, 'D', 'rho_vs_ref')

# T1: same-verdict pairs and whether Wilson intervals are disjoint
t1 = []
for i in range(len(cells)):
    for j in range(i + 1, len(cells)):
        a, b = cells[i], cells[j]
        if a['verdict'] != b['verdict'] or a['verdict'] == 'mixed':
            continue
        disj = a['wilson'][1] < b['wilson'][0] or b['wilson'][1] < a['wilson'][0]
        t1.append(dict(a=f"{a['family']}:{a['level']}", b=f"{b['family']}:{b['level']}",
                       verdict=a['verdict'], wilson_disjoint=disj))

# T2: same-verdict pairs with disjoint margin intervals and separation >= 1.25
t2 = []
for i in range(len(cells)):
    for j in range(i + 1, len(cells)):
        a, b = cells[i], cells[j]
        if a['verdict'] != b['verdict'] or a['verdict'] == 'mixed':
            continue
        hi_a, hi_b = a['margin'][1], b['margin'][1]
        sep = max(hi_a / hi_b, hi_b / hi_a) if min(hi_a, hi_b) > 0 else float('inf')
        disjoint = a['margin'][1] < b['margin'][0] or b['margin'][1] < a['margin'][0]
        if disjoint and sep >= 1.25:
            t2.append(dict(a=f"{a['family']}:{a['level']}", b=f"{b['family']}:{b['level']}",
                           verdict=a['verdict'], sep=round(sep, 4),
                           margin_a=a['margin'], margin_b=b['margin']))

# T3: draw-dependent verdicts and prox>=1 passes
mixed = [c for c in cells if c['verdict'] == 'mixed']
exposed_pass = [c for c in cells if c['verdict'] == 'pass' and c['prox'] >= 1.0]

kill_fired = len(t2) == 0
summary = dict(
    prereg='s153_admission_rate_audit (this docstring, frozen pre-run)',
    families=dict(s95=len(f1), s96=len(f2), s99=len(f3), s100=len(f4)),
    n_cells=len(cells),
    cells=cells,
    T1_same_verdict_pairs=len(t1),
    T1_wilson_disjoint=sum(1 for r in t1 if r['wilson_disjoint']),
    T2_separated_pairs=len(t2),
    T2_pairs=t2,
    T3_mixed_cells=[f"{c['family']}:{c['level']}" for c in mixed],
    T3_exposed_passes=[f"{c['family']}:{c['level']}" for c in exposed_pass],
    verdict='RATE_REPRESENTATION_NEGATIVE' if kill_fired else 'RATE_REPRESENTATION_SUPPORTED',
    kill_fired=kill_fired,
    non_claims=['one recorded ensemble per cell', 'draws not independent of harness seed convention',
                'rate over draws is not a rate over seeds', 'matmul/conv families only'],
)
out = os.path.join(RES, 's153_admission_rate.json')
json.dump(summary, open(out, 'w'), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k not in ('cells', 'T2_pairs')}, indent=1)[:2500])
print('cells:')
for c in cells:
    print(' ', c['family'], c['level'], 'n', c['n'], 'k', c['k'], 'rate %.3f' % c['rate'],
          'wilson', c['wilson'], 'margin', c['margin'], c['verdict'])
print('T2 pairs:')
for p in t2[:20]:
    print(' ', p['a'], p['b'], 'sep', p['sep'], p['margin_a'], p['margin_b'])
