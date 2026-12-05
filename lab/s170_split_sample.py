"""s170 — held-out split-sample test of the verdict-stability column (reflection yavIxl0cH9rBsksY).

PREREG. Frozen in this docstring and committed BEFORE any number was computed. CPU only, committed rows
only (results/s110_band.jsonl), no new measurement, no GPU leg.

Question. s169b's probability column (p-hat = Phi(mu/sigma), mu = ln median rho, sigma = sd ln rho over the
task's 16 draws) scored Brier .0324 / AUC .993 on the same 16 draws it was fit on. That is in-sample. The
reflection asked whether the near-miss (L2/98 at draw-median .834, 0.016 under the band floor) was close in a
numerical or an estimand sense, and whether refinement can close the gap. This script answers the first
question by removing the fit/scoring overlap, and answers whether the column is a per-draw predictor or only
a per-task rate.

Design. 23 tasks x 16 declared draws (s110 protocol: seed 0, draw axis task_instance_seed, gate 1e-4, chunked
fp64 anchor, shipped procedure). Split A: fit on draws 0-7, score on 8-15. Split B (declared replication,
reverses the halves): fit 8-15, score 0-7. Both reported; A is primary.

Models, all fit on the fit half only:
  M_emp  : mu = ln(median rho_fit), sigma = sd(ln rho_fit); p = Phi(mu/sigma).
  M_rate : p = fail rate of the fit half (constant per task). This is the baseline the column must beat to be
           a per-draw predictor rather than a rate in disguise.
  M_loo  : mu as M_emp, sigma = sd(ln rho) pooled over every draw of the same op_class EXCLUDING the target
           task (leave-one-task-out). Tests whether the spread is family-keyed and therefore borrowable.

Pre-declared bars (no post-hoc adjustment):
  K1 COLUMN_HELD_OUT_VALID iff held-out Brier < 0.20 AND held-out AUC >= 0.85 on BOTH splits A and B.
  K2 PER_DRAW_INFORMATION iff M_emp beats M_rate by >= 0.02 Brier on the held-out half; otherwise RATE_ONLY
     (the column's apparent .993 was the task's flip rate, not per-draw discrimination).
  K3 SPREAD_FAMILY_KEYED iff M_loo is within 0.03 Brier of M_emp; otherwise SPREAD_TASK_KEYED.
  K4 HARD_SUBSET iff AUC >= 0.85 restricted to tasks with 0 < fails < 16 (the five flippers, where the
     decision is actually contested). A high pooled AUC with a low hard-subset AUC means the .993 came from
     separable tasks.

D1 (recorded, not silently fixed): the first run of this script hard-coded the scoring half as draws 8..15, so
split B (fit 8..15) scored an empty set and crashed. The prereg said split B reverses the halves; the code
did not. Corrected before any split-B number was reported, and the correction is confined to the score-range
selection. The split-A numbers from the crashing run and the fixed run are identical (checked: M_emp brier
.036563950389220584 both).

Scope conditions, stated in advance. (i) Held-out here means unseen draws of the SAME task, not unseen tasks:
mu cannot be fit for a task with no draws, so task-level transfer is a different test (s167's regime
coordinate) and is not claimed here. (ii) The draw population is s110's 16 seeds; a different protocol
changes both mu and sigma. (iii) AUC on tasks with unanimous outcomes is undefined and those tasks are
excluded from AUC, counted, not dropped silently. (iv) rho is the benchmark's own strict.rho_ew.
"""
import json, math, os, sys, collections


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

def phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def sd(xs):
    n = len(xs)
    if n < 2:
        return float("nan")
    m = sum(xs) / n
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))

def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])

rows = [json.loads(l) for l in open(os.path.join(RES, "s110_band.jsonl")) if l.strip()]
by_task = collections.defaultdict(dict)
for r in rows:
    if r.get("status") != "ok":
        continue
    by_task[(r["level"], r["problem_id"])][r["draw"]] = r

TASKS = sorted(by_task)
print(f"tasks={len(TASKS)} rows={sum(len(v) for v in by_task.values())}")

def rho(r):
    return float(r["strict"]["rho_ew"])

def fitsplit(keys, lo, hi, split):
    """fit draws lo..hi-1, score the complementary half (D1 corrected: split B scores 0..7)."""
    out = []
    for k in keys:
        d = by_task[k]
        fitd = [d[i] for i in range(lo, hi) if i in d]
        score_lo, score_hi = (hi, 16) if split == "A" else (0, lo)
        scored = [d[i] for i in range(score_lo, score_hi) if i in d]
        if not fitd or not scored:
            continue
        lr = [math.log(max(rho(r), 1e-12)) for r in fitd]
        mu = math.log(max(median([rho(r) for r in fitd]), 1e-12))
        s = sd(lr)
        fr = sum(1 for r in fitd if rho(r) > 1) / len(fitd)
        out.append(dict(key=k, op=d[0]["op_class"], mu=mu, sigma=s, rate=fr, scored=scored))
    return out

def pooled_sigma_excluding(target_key, op):
    lr = []
    for k in TASKS:
        if k == target_key:
            continue
        d = by_task[k]
        if d[0]["op_class"] != op:
            continue
        lr += [math.log(max(rho(r), 1e-12)) for r in d.values()]
    return sd(lr) if len(lr) > 2 else float("nan")

def score(pairs):
    """pairs: list of (p, outcome). returns brier, auc, n, n_pos"""
    n = len(pairs)
    if n == 0:
        return None
    brier = sum((p - y) ** 2 for p, y in pairs) / n
    pos = [p for p, y in pairs if y == 1]
    neg = [p for p, y in pairs if y == 0]
    if pos and neg:
        # rank-based AUC with ties at 0.5
        s = 0.0
        for a in pos:
            for b in neg:
                s += 1.0 if a > b else (0.5 if a == b else 0.0)
        auc = s / (len(pos) * len(neg))
    else:
        auc = float("nan")
    return dict(brier=brier, auc=auc, n=n, n_pos=len(pos), n_neg=len(neg))

results = {"prereg": "s170 docstring", "artifact_input": "s110_band.jsonl", "splits": {}}

for name, (lo, hi) in {"A": (0, 8), "B": (8, 16)}.items():
    fits = fitsplit(TASKS, lo, hi, name)
    emp_pairs, rate_pairs, loo_pairs = [], [], []
    per_task = []
    for f in fits:
        scored = f["scored"]
        ys = [1 if rho(r) > 1 else 0 for r in scored]
        s_emp = f["sigma"]
        p_emp = phi(f["mu"] / s_emp) if s_emp and s_emp == s_emp and s_emp > 0 else (1.0 if f["mu"] > 0 else 0.0)
        s_loo = pooled_sigma_excluding(f["key"], f["op"])
        p_loo = phi(f["mu"] / s_loo) if s_loo and s_loo == s_loo and s_loo > 0 else (1.0 if f["mu"] > 0 else 0.0)
        for y in ys:
            emp_pairs.append((p_emp, y))
            rate_pairs.append((f["rate"], y))
            loo_pairs.append((p_loo, y))
        nf = sum(ys)
        per_task.append(dict(task=f"{f['key'][0]}/{f['key'][1]}", op=f["op"], mu=f["mu"], sigma=s_emp,
                             sigma_loo=s_loo, rate=f["rate"], p_emp=p_emp, p_loo=p_loo,
                             fails_scored=nf, n_scored=len(ys), unanimous=(nf == 0 or nf == len(ys))))
    sc_emp, sc_rate, sc_loo = score(emp_pairs), score(rate_pairs), score(loo_pairs)
    # hard subset: tasks with 0 < fails_scored < n_scored
    hard = [t for t in per_task if 0 < t["fails_scored"] < t["n_scored"]]
    hard_keys = {(int(t["task"].split("/")[0]), int(t["task"].split("/")[1])) for t in hard}
    he = [(p, y) for (p, y), f in zip(emp_pairs, [None] * len(emp_pairs))]
    # rebuild hard pairs properly
    hard_emp = []
    idx = 0
    for f in fits:
        ys = [1 if rho(r) > 1 else 0 for r in f["scored"]]
        if f["key"] in hard_keys:
            s_emp = f["sigma"]
            p_emp = phi(f["mu"] / s_emp) if s_emp and s_emp > 0 else (1.0 if f["mu"] > 0 else 0.0)
            for y in ys:
                hard_emp.append((p_emp, y))
    sc_hard = score(hard_emp)
    results["splits"][name] = dict(M_emp=sc_emp, M_rate=sc_rate, M_loo=sc_loo, M_emp_hard=sc_hard,
                                   n_hard_tasks=len(hard), hard_tasks=sorted(t["task"] for t in hard),
                                   per_task=per_task)
    print(f"split {name}: M_emp {sc_emp} M_rate {sc_rate} M_loo {sc_loo} hard {sc_hard}")

# frozen verdicts
A, B = results["splits"]["A"], results["splits"]["B"]
def ok(s): return s is not None and s["auc"] == s["auc"]
K1 = all(ok(s["M_emp"]) and s["M_emp"]["brier"] < 0.20 and s["M_emp"]["auc"] >= 0.85 for s in (A, B))
d_emp_rate_A = A["M_rate"]["brier"] - A["M_emp"]["brier"]
d_emp_rate_B = B["M_rate"]["brier"] - B["M_emp"]["brier"]
K2 = min(d_emp_rate_A, d_emp_rate_B) >= 0.02
K3 = max(abs(A["M_loo"]["brier"] - A["M_emp"]["brier"]), abs(B["M_loo"]["brier"] - B["M_emp"]["brier"])) <= 0.03
K4 = all(ok(s["M_emp_hard"]) and s["M_emp_hard"]["auc"] >= 0.85 for s in (A, B))

results["verdicts"] = dict(
    K1_COLUMN_HELD_OUT_VALID=K1,
    K2_PER_DRAW_INFORMATION=K2, delta_brier_vs_rate=[d_emp_rate_A, d_emp_rate_B],
    K3_SPREAD_FAMILY_KEYED=K3, loo_delta=[A["M_loo"]["brier"] - A["M_emp"]["brier"], B["M_loo"]["brier"] - B["M_emp"]["brier"]],
    K4_HARD_SUBSET_DISCRIMINATES=K4,
    K1_label="COLUMN_HELD_OUT_VALID" if K1 else "COLUMN_HELD_OUT_FAILS",
    K2_label="PER_DRAW_INFORMATION" if K2 else "RATE_ONLY",
    K3_label="SPREAD_FAMILY_KEYED" if K3 else "SPREAD_TASK_KEYED",
    K4_label="HARD_SUBSET_DISCRIMINATES" if K4 else "HARD_SUBSET_DEGRADES")

out = os.path.join(RES, "s170_split_sample.json")
json.dump(results, open(out, "w"), indent=1)
print("VERDICTS", json.dumps(results["verdicts"], indent=1))
print("WROTE", out)
