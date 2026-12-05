"""s170b — declared POST-HOC reading of s170 (committed rows only, no new measurement, no frozen clause reopened).

s170 returned K2_RATE_ONLY: the two-parameter per-draw column beat a constant per-task fail rate by .0008
(split A) and .0007 (split B) in Brier, while its AUC (.991/.994) was nearly identical to the constant rate's
(.989/.989). So s169b's .993 was task-level separability, not per-draw discrimination. This script computes
what the surviving structure actually is, so the shipped stability field can be built from the right object.

Three quantities:
  B1 per-op-class distribution of sd(ln rho) across the 16 declared draws (the draw spread). K3 in s170 said a
     leave-one-task-out family spread scored within .03 Brier of the task's own, i.e. the spread is family-level.
     This reports the medians and the within-class range.
  B2 the implied per-task flip rate from the borrowed family spread, compared with the observed rate.
  B3 the rate's own interval: Wilson 95% on the observed fail count per task, since a rate with no interval is
     the thing s169b was trying to avoid.

No frozen s170 clause is reopened. Bars here are descriptive, declared in advance of the numbers being printed.
"""
import json, math, os, collections


# PACKAGE-PORTABLE ARTIFACT ACCESS (r27 repair; the v6 defect class re-entering through new producers):
# inside the supplement the artifacts live in <package>/results and may ship gzipped or inside the
# evidence archive, so a bare open() on lab/results dies from inside the zip. This resolver keeps the
# script byte-identical in both layouts: reads go loose -> .gz -> evidence tar; writes go to the
# resolved results directory, which is lab/results in the repo and <package>/results in the package.
import builtins as _bi, gzip as _gzmod, io as _iomod, tarfile as _tfmod

_RES_LOCAL = None
for _cand in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"),
              os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")):
    if os.path.isdir(_cand):
        _RES_LOCAL = _cand
        break
if _RES_LOCAL is None:
    _RES_LOCAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
# ROOT OF THE ARTIFACT TREE: the directory that CONTAINS results/. In the repo that is lab/; in the
# package that is the package root. Every OUT path derives from this, never from the script's own dir,
# or a packaged run creates kernels/results/ and every later auditor resolves to the empty copy.
_ROOT = os.path.dirname(_RES_LOCAL)
HERE = _ROOT


def _kb_resolve(path):
    """Return (readable_text_stream_or_path, is_stream)."""
    if os.path.exists(path):
        return path, False
    if os.path.exists(path + ".gz"):
        return path + ".gz", False   # a PATH, not a stream; the caller gz-opens it
    _tar = os.path.join(os.path.dirname(_RES_LOCAL), "results", "evidence_v7.tar.gz")
    if os.path.exists(_tar):
        with _tfmod.open(_tar, "r:gz") as _tf:
            for _m in _tf.getmembers():
                if _m.isfile() and os.path.basename(_m.name) in (os.path.basename(path),
                                                                 os.path.basename(path) + ".gz"):
                    _data = _tf.extractfile(_m).read()
                    if _m.name.endswith(".gz"):
                        _data = _gzmod.decompress(_data)
                    return _iomod.StringIO(_data.decode("utf-8", "replace")), True
    raise FileNotFoundError(path)


def open(path, mode="r", *a, **kw):
    if "w" in mode or "a" in mode:
        d = os.path.dirname(os.path.abspath(path))
        if d and not os.path.isdir(d):
            os.makedirs(d, exist_ok=True)
        return _bi.open(path, mode, *a, **kw)
    got, is_stream = _kb_resolve(path)
    if is_stream:
        return got          # already an open text stream (archive member or decompressed)
    if got.endswith(".gz"):
        return _gzmod.open(got, "rt")
    return _bi.open(got, mode, *a, **kw)


def _kb_res_dir():
    for c in (os.path.join(HERE, "results"), os.path.join(HERE, "..", "results")):
        if os.path.isdir(c):
            return c
    return os.path.join(HERE, "results")
RES = _kb_res_dir()

def sd(xs):
    n = len(xs)
    if n < 2:
        return float("nan")
    m = sum(xs) / n
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))

def median(xs):
    s = sorted(xs); n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])

def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)

rows = [json.loads(l) for l in open(os.path.join(RES, "s110_band.jsonl")) if l.strip()]
by_task = collections.defaultdict(dict)
for r in rows:
    if r.get("status") != "ok":
        continue
    by_task[(r["level"], r["problem_id"])][r["draw"]] = r

per_class = collections.defaultdict(list)
tasks = []
for k, d in sorted(by_task.items()):
    lr = [math.log(max(float(r["strict"]["rho_ew"]), 1e-12)) for r in d.values()]
    sp = sd(lr)
    nf = sum(1 for r in d.values() if float(r["strict"]["rho_ew"]) > 1)
    op = d[0]["op_class"]
    per_class[op].append(sp)
    tasks.append(dict(task=f"{k[0]}/{k[1]}", op=op, spread=sp, n=len(d), fails=nf, rate=nf / len(d),
                      wilson=wilson(nf, len(d)), median_rho=math.exp(median(lr))))

b1 = {op: dict(n=len(v), median=median(v), min=min(v), max=max(v),
               log10_span=math.log10(max(v) / max(min(v), 1e-12))) for op, v in per_class.items()}
print("B1 draw-spread by op class:", json.dumps(b1, indent=1))

fam_spread = {op: median(v) for op, v in per_class.items()}
b2 = []
for t in tasks:
    s = fam_spread[t["op"]]
    implied = 0.5 * (1 + math.erf((math.log(t["median_rho"]) / s) / math.sqrt(2)))
    b2.append(dict(task=t["task"], op=t["op"], observed_rate=t["rate"], implied_rate=implied,
                   abs_err=abs(implied - t["rate"])))
err = [x["abs_err"] for x in b2]
print("B2 implied-vs-observed rate: median abs err %.4f max %.4f n=%d" % (median(err), max(err), len(err)))
worst = sorted(b2, key=lambda x: -x["abs_err"])[:5]
print("B2 worst:", json.dumps(worst, indent=1))

# B3: is the observed rate itself stable enough to ship? report interval widths on the 5 contested tasks
contested = [t for t in tasks if 0 < t["fails"] < t["n"]]
b3 = [dict(task=t["task"], fails=t["fails"], n=t["n"], rate=t["rate"],
           wilson_lo=t["wilson"][0], wilson_hi=t["wilson"][1],
           width=t["wilson"][1] - t["wilson"][0]) for t in contested]
print("B3 contested tasks:", json.dumps(b3, indent=1))

out = dict(input="s110_band.jsonl", B1_draw_spread_by_class=b1, B2_rate_prediction=b2,
           B2_summary=dict(median_abs_err=median(err), max_abs_err=max(err), n=len(err)),
           B3_contested=b3, per_task=tasks)
json.dump(out, open(os.path.join(RES, "s170b_reading.json"), "w"), indent=1)
print("WROTE results/s170b_reading.json")
