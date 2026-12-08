#!/usr/bin/env python3
"""s208b — key-concentration diagnostic for the s208 CELL_DOMINATES verdict.

Prereg frozen here before the run. CPU only, same rows as s208 (results/s208_dispatch_key.json inputs
re-read from the committed profiler rows). Motivation: s208's verdict compares eta^2 between models with
different parameter counts (20 cells vs 26 dispatch keys) and reports BIC. A verdict of CELL_DOMINATES
is only a claim about cell identity if the dispatch key is not simply a FINER partition of the cell
(a coarsening of the cell model, which mechanically cannot fit worse). This leg asks whether the
dispatch key is finer, crossing, or unrelated to the cell.

Predeclared measurements (declared before run):
 M1 partition order: for every row, is its dispatch key nested inside a single recorded cell? Nested means
    every dispatch key's rows lie in ONE cell. n_keys_nested / n_keys. If nested, eta^2_dispatch <=
    eta^2_cell by construction and the s208 comparison is a granularity comparison, not a key comparison.
 M2 cell-level key entropy: for each recorded cell with n>=2, report the number of distinct dispatch keys,
    their shares, and the normalized entropy (H/log(k_max)). A cell whose rows split into many keys with
    near-uniform shares means dispatch identity varies WITHIN the cell (mechanism: per-shape engine choice).
 M3 within-cell dispatch variance: for cells with >=2 rows and >=2 keys, compare the within-cell variance
    of log10 rho (s206's within_var) against the between-key variance of key means inside that cell. A
    cell whose internal variation is between-key carries a dispatch signal; one whose internal variation
    is within-key does not.
 M4 the decisive comparison the s208 verdict needed: fit the cell model on the rows whose dispatch key is
    a singleton (key appears once), i.e. rows where dispatch identity cannot be estimated. If the cell
    eta^2 survives on singletons alone, the cell effect is not a dispatch proxy.

Frozen verdict rules, in order:
 NESTED_KEY if n_keys_nested == n_keys (dispatch key is a refinement of cell => s208's CELL_DOMINATES is
    a granularity artifact and must be restated as "dispatch key does not separate verdicts better than
    the cell at equal granularity").
 KEY_CROSSES_CELL if n_keys_cross > 0 and M4 singleton-cell eta^2 is within 0.05 of the full-cell eta^2
    (cell effect present without dispatch estimability => cell is not a dispatch proxy).
 DISPATCH_CARRIES if M4 singleton-cell eta^2 is >= 0.05 lower than the full-cell eta^2 (the cell effect
    lives in rows where dispatch identity is estimable).

Output: results/s208b_key_concentration.json. Exit 0 always.
"""
import json
import math
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
if not os.path.isdir(RES):
    RES = os.path.join(os.path.dirname(HERE), "results")

import s208_dispatch_key as S  # reuse the frozen derivation (module import re-runs its analysis)

recs = S.recs
vals = [x["log"] for x in recs]
cell_keys = ["|".join([x["op_class"], x["engine_class"]]) for x in recs]
dkeys = [x["key"] for x in recs]

# M1 nesting
key_to_cells = {}
for x in recs:
    key_to_cells.setdefault(x["key"], set()).add("|".join([x["op_class"], x["engine_class"]]))
n_keys = len(key_to_cells)
n_nested = sum(1 for s in key_to_cells.values() if len(s) == 1)
n_cross = n_keys - n_nested

# M2 cell-level key entropy
cells = {}
for x in recs:
    cells.setdefault("|".join([x["op_class"], x["engine_class"]]), []).append(x)
entropy = {}
for c, rs in cells.items():
    if len(rs) < 2:
        continue
    counts = {}
    for x in rs:
        counts[x["key"]] = counts.get(x["key"], 0) + 1
    n = len(rs)
    H = -sum((k / n) * math.log(k / n) for k in counts.values())
    kmax = len(counts)
    entropy[c] = dict(n=n, n_keys=kmax, shares=sorted([k / n for k in counts.values()], reverse=True),
                      H=H, H_norm=(H / math.log(kmax)) if kmax > 1 else 0.0,
                      keys={k: v for k, v in sorted(counts.items(), key=lambda kv: -kv[1])})

# M3 within-cell dispatch variance
m3 = {}
for c, rs in cells.items():
    if len(rs) < 2:
        continue
    by_key = {}
    for x in rs:
        by_key.setdefault(x["key"], []).append(x["log"])
    if len(by_key) < 2:
        continue
    w_total = st.variance([x["log"] for x in rs]) if len(rs) > 1 else 0.0
    multi = [g for g in by_key.values() if len(g) >= 2]
    w_within_key = st.mean([st.variance(g) for g in multi]) if multi else None
    means = [st.mean(g) for g in by_key.values()]
    b_key = st.variance(means) if len(means) >= 2 else 0.0
    m3[c] = dict(n=len(rs), n_keys=len(by_key), var_all=w_total, var_within_key=w_within_key,
                 var_between_key_means=b_key,
                 dispatch_fraction=(b_key / w_total) if w_total > 0 else None)

# M4 singleton-only cell model
single = [x for x in recs if sum(1 for y in recs if y["key"] == x["key"]) == 1]
sing_cell = S.decompose([x["log"] for x in single],
                        ["|".join([x["op_class"], x["engine_class"]]) for x in single],
                        "singleton_key_rows_cell_model")
full_cell = S.decompose(vals, cell_keys, "full_cell_model")

delta = None
if sing_cell.get("eta2") is not None and full_cell.get("eta2") is not None:
    delta = full_cell["eta2"] - sing_cell["eta2"]

if n_nested == n_keys:
    verdict = "NESTED_KEY"
elif delta is not None and abs(delta) <= 0.05:
    verdict = "KEY_CROSSES_CELL"
elif delta is not None and delta > 0.05:
    verdict = "DISPATCH_CARRIES"
else:
    verdict = "UNDETERMINED"

out = dict(script="lab/s208b_key_concentration.py", prereg="docstring, frozen before run",
           M1_nesting=dict(n_keys=n_keys, n_nested=n_nested, n_cross_cell=n_cross),
           M2_cell_entropy=entropy, M3_within_cell_dispatch_variance=m3,
           M4_singleton=dict(n_singleton_rows=len(single), singleton_cell=sing_cell,
                             full_cell_eta2=full_cell.get("eta2"), delta=delta),
           verdict=verdict)
print(json.dumps(out, indent=1)[:9000])
with open(os.path.join(RES, "s208b_key_concentration.json"), "w") as f:
    json.dump(out, f, indent=1)
