# s129 PREREG — M2 reference cards: per-task declaration, draw protocol, deviation at both gates, engine instance, verdict kind

Frozen before any card is emitted. Commit precedes the run. The runner reads only committed artifacts
(`results/s107_rekey_map.jsonl`, `s107b_rekey_rest.jsonl`, `s110_band.jsonl`, `s109b_draw_boundary.jsonl`,
`s114_engine_relabel.jsonl`, `s112_conv_profile.jsonl`, `s105_map_base_rate.json`) plus one harness grep.
No GPU, no timing, no new measurement.

## Why

The reflection's decision (FcGwBirBql-BpX1o follow-up) names the map's validity domain as under-specified by
the benchmark's own declaration, and M2 as the contribution a reader would use. A card is the smallest object
that states, per task, what was declared, what was measured, on which draw protocol, under which engine, and
what kind of verdict the number supports. Cards are a re-presentation of committed rows, so no new claim is
created by generating them — the scored questions are coverage, the declaration gap, and the draw-vs-flag
decomposition that the reconsider-if names.

## Card schema (frozen)

```
task{level,problem_id,name}, op_class,
declaration{harness_declares_tf32:false|true, scan:{command,rev,hits},
            process_defaults{cudnn_tf32,matmul_tf32,float32_matmul_precision},
            shipped_procedure{cudnn_tf32,matmul_tf32,status:"producer_chosen_not_declared"|"declared"}},
draw_protocol{id:"s110", seed:int, order:"init->inputs->Model", provenance:[str]},
deviation{gate_1e-4:{A:{rho_ew,frac,maxabs,total}|null, B:{...}},
          gate_1e-2:{A,B}, anchor:"chunked_fp64", ref_max_abs, n_elements},
type_b{a_b_bit_identical:bool, rho_ratio_B_over_A:float|null},
type_a{n_draws,cv,min,max,exceed_rate,draw_axis,source}|null,
reference{label_B, top1_B, label_basis:"profiler_top1_dominance",
          measured_engine{name,class,share,source}|null},
verdict{kind:"label"|"rate"|"unmeasured_rate"|"diagnostic", value, rule},
scope{arch:"sm_120", repo_rev:"423217d", n_draws:int, notes}
```

Nulls carry an explicit reason string; a null without a reason is an instrument failure.

## Scored clauses (bars frozen now)

- **Q1 COVERAGE.** Cards emitted for all 191 `status=="ok"` rows of the committed map; every required key
  present; deviation present for procedure B at both gates on every card; procedure A deviation present
  exactly where measured (the 85 s107 rows; null+reason on the 106 s107b rows by design); verdict kind
  assigned on every card. Kill: any missing key or unlabeled null => INSTRUMENT_FAILED, no aggregate quoted.
- **Q2 DECLARATION.** Record the harness flag scan at rev 423217d (`grep -rn 'allow_tf32|
  set_float32_matmul_precision|matmul_precision'` over the repo) and the process defaults measured in
  `~/kernelbench/.venv`. Branch `DECLARATION_ABSENT` iff hits==0; `DECLARATION_PRESENT` otherwise. This is a
  provenance measurement, run before freezing (the scan and the defaults were observed pre-prereg and are
  recorded as provenance, not as a scored prediction). If ABSENT, the card's `shipped_procedure.status` is
  `producer_chosen_not_declared`, and the map's count is a property of a process state the benchmark does
  not declare — that is the card's headline field, not a caveat.
- **Q3 DRAW_VS_FLAG.** On the 23 rows with a 16-draw band (s110) plus the 2 s109b rows, compute per-row CV
  of strict-gate frac across draws (CV = std/mean, mean>0; a row with mean frac 0 is `stable_zero`). A row is
  `draw_dominated` iff CV >= 0.20. Branch `DRAW_DOMINATED` iff >= 50% of banded rows are draw-dominated
  (reconsider-if (b) fires: per-row admissibility under a declared realization is not well defined, atlas
  ships rates only); `FLAG_DOMINATED` otherwise. Cross-tab by op_class. Prediction P3: conv/convT banded
  rows are majority draw-dominated (s122c L2/25 frac swing 846x on one engine; s112 L2/48 rho 0.669->2.971 on
  one engine), gemm banded rows stable. Falsifier: conv CVs mostly <0.20 => the draw-dominated reading fails
  and the flag axis carries the card.
- **Q4 COUNT_REPRO.** Card-level point counts at strict 1e-4 and benchmark 1e-2 gates must reproduce s111
  (83 exceed at 1e-4, 2 at 1e-2). Kill: mismatch => INSTRUMENT_FAILED.
- **Q5 KIND_DISTRIBUTION.** Report verdict-kind counts; assert the 180-rows-are-diagnostics rule holds and
  name which rows carry label/rate. No bar; descriptive.

## Predictions

P1 191/191 cards, 0 missing keys. P2 ABSENT (already observed: 0 hits; defaults True/False/highest).
P3 conv-majority draw-dominated. P4 exact 83/2. P5 diagnostics = 191 - (rows with type_a).

## Provenance

Every card carries artifact paths for each number. The generator is deterministic and re-runnable from the
committed tree; sha256 of the card file and summary recorded and read back.

## Addendum 1 (committed before v1 run, after v0) — declared instrument defect and schema rule 1

v0 joined the draw band by task key only, so 2/77 (present in both s110_band and s109b on the same
seeds 0-15 with identical fracs) entered twice and read n_draws=32. Duplicating a dataset exactly leaves
mean and stdev unchanged, so no CV moved; the defect is the draw count and the double-counted row.
v1 dedupes on (level, problem_id, draw, seed) with s110 priority. Also applied: MAP_ROW_SCHEMA rule 1 —
the two s109b rows with 8 draws (1/72, 1/77) are `unmeasured_rate` when inside rho [0.85,1.30], not `label`.
v0 artifacts kept as results/s129_reference_cards_v0.jsonl and s129_summary_v0.json.
Declared diagnostic added, no clause changed: gate_flipping_n counts banded rows with 0<exceed_rate<1,
i.e. rows where the draw axis moves the gate verdict itself rather than only the magnitude.
