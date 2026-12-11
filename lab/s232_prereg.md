# s232 prereg — per-task interval column packaging: audit extension (D14) + column artifact (frozen before execution)

**Tick:** 2026-12-11 ~11:40 EST. **Lane:** realization-conditioned atlas — the packaging debt the reflection named
(hJm_fJs63eRHYD0H: "the publishable missing object is a per-task interval column with a declared unattributed
residual"). CPU only, on committed records; no GPU, no new measurement.

**Two deliverables, both declared before any code runs.**

## A. D14 — extend s220_floor_audit.py to cover §3.2's s231 sentences

FLOOR_MANUSCRIPT §3.2 now quotes: Jaccard 0.9987 median (range 0.6997-0.9995) on 11 failing tasks, residue 0.25%
of failing elements with neither arm over budget, and "candidate bit-exact to the fp64 anchor on 24/25". The audit
must RECOMPUTE these from the committed s231 artifacts, not string-match them (the s220 convention is regeneration).

Frozen checks to add (numbers computed from lab/results/s231_joint_mask_summary.json and s231_joint_mask.jsonl,
then compared to the manuscript text):
- J1: median jaccard_BA_R over finite tasks == 0.997313 (1e-6 rel); min 0.699686, max 0.999481.
- J2: frac_BA_and_R_of_BA median == 0.998652 (1e-6 rel).
- J3: nBA_outside_both total / nBA_total == 0.002461 (1e-6 rel) and manuscript quotes 0.25%.
- J4: n_vacuous_S_B == 24 and manuscript states bit-exactness on 24 of 25.
- J5: finite-task count for Jaccard_BA_R == 11 and manuscript quotes 11 failing tasks.
- J6: the §3.2 sentence "Set identity is unverifiable rather than asserted" is present (the correction this tick
  made must survive regeneration).

Outcome policy: any J-check failing means §3.2 text is wrong or stale; the audit exits non-zero and the packaging
stops. No threshold is adjusted in this tick.

## B. The per-task interval column artifact (results/s232_interval_column.json)

Population: the 17 s229 dgrad rows (results/s229_dgrad_sampling_summary.json), which is the only population with a
measured draw-distribution on composite tasks. The column ships, per task:
- `name`, `level`, `census_rho` (the single census draw), `n_draws`, `rho_interval` = [min, max] measured across the
  12 declared draws (F1/F4 x 6 seeds), `rho_median`, `family_effect` = F1/F4 median ratio when both families present,
  `scale_term` = the s230 log-log slope where measured (L2/26 1.150, L2/16 0.977) else null with a reason,
  `engine_instance` = the single compute kernel string observed, `excluded_reason` = null or the declared reason.
- Two tasks carry a declared exclusion, not a silent drop: L?/58 and L2/93 have F4 saturation cells (rho exactly 0.0
  under clamp/LogSumExp saturation, s229 declared effect a / D12); their interval is computed on F1 cells only and
  `excluded_reason` names the F4 saturation. The gemm row L?/68 has the largest spread (6.389x) with median rho 0.065,
  i.e. it never exceeds the gate in any draw; it is reported but flagged `below_gate_all_draws`.
- `residual` = the declared unattributed component: the census span (16.825x across tasks at the census's own scale)
  is NOT explained by any of the four failed keys (engine class s75b, geometry s85/s86, depth+extent s225,
  dispatch/allocator s226/s227) and sampling reaches only 38% of it (s229). The column states this as a number, not
  a claim: `unexplained_span_ge` = 10.4x, `sampling_explained_frac` = 0.38.

Frozen verdict rule (coded before the script is written):
- COLUMN_PACKAGEABLE if (a) all 17 rows have a finite interval with n_draws >= 6, (b) every exclusion names a reason,
  and (c) the two interval quantities are computed, not copied: interval width per task recomputed from the row stream
  and matched to s229's recorded spread within 1e-6.
- COLUMN_INCOMPLETE otherwise, with the failing rows named.

Kill clauses: K1 interval width tie-out to s229 spread (per task, 1e-6 rel) — a mismatch means the column re-derived
the wrong statistic; K2 census_rho tie-out to the s224/s225 committed census value (1e-6 rel); K3 the residual number
(10.4x, 0.38) must be recomputed from s229's S_max and census_span, not quoted.

**Non-claims.** The column is a description of 17 conv-transpose composite tasks at one flag configuration and one
arch; it carries no magnitude law (s225/s229 killed four candidate coordinates), no timing claim, and the scale term
is measured on two of the 17 tasks only. The interval is a draw-distribution, not a confidence interval over shapes.
