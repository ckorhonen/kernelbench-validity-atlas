# ATLAS A21 — M2 reference cards: the map's domain is undeclared, and the flag that moves the count is class-selective (s129)

Date 2026-11-28. Prereg `lab/s129_prereg.md` frozen pre-run (commit b6973e4), addendum 1 (dedupe + schema
rule 1 + gate-flip diagnostic) at `0a145a4` before the v1 run. Generator `lab/s129_reference_cards.py`,
CPU-only, reads committed rows. Artifacts: `results/s129_reference_cards.jsonl` (191 cards, sha256
bfe4417a9d5132daa8b1ff481559168f0e2e133d2e0db19b521f69aea688cc2d), `s129_summary.json`,
`s129_harness_flag_scan.json`; v0 kept as `s129_reference_cards_v0.jsonl` / `s129_summary_v0.json`.

## What a card is
One record per ok row of the 191-task map: task identity and op_class; the declaration block (harness
flag scan, measured process defaults, the shipped procedure and its status); the draw protocol with its
provenance; reference deviation at 1e-4 and 1e-2 under both procedures where measured (procedure A null
with a reason on the 106 s107b rows by design); type_b flag sensitivity; type_a draw band where one exists;
the reference engine instance (top-1 dominance, plus a measured engine where a restricted profile exists);
and a verdict kind under MAP_ROW_SCHEMA. A card creates no new claim; it re-presents committed rows with
their provenance attached, so a reader can see which process state each number belongs to.

## Q1 COVERAGE
191/191 cards emitted, zero missing required keys, zero unlabeled nulls. Deviation for procedure B is
present at both gates on every card; the anchor self-check is 0.0 on every s107 row (K2) and 23/23 tie-outs
are exact. Verdict kinds: 20 `label`, 5 `rate`, 166 `diagnostic`. This supersedes the schema's status line
(11 rows, 180 diagnostics) — the band now covers 25 rows, and the schema doc is corrected accordingly.

## Q2 DECLARATION — ABSENT
`grep -rn -E 'allow_tf32|set_float32_matmul_precision|matmul_precision' --include=*.py` over rev 423217d
returns **0 hits**. The benchmark declares nothing about tf32, so a reported count is a property of a
process state the benchmark does not specify. Measured defaults in `~/kernelbench/.venv` (torch
2.14.1+cu130): cudnn tf32 **True**, matmul tf32 **False**, float32_matmul_precision **highest**. The
shipped 83/191 count was produced under matmul tf32 **ON** (`s107_rekey_map.py:145`, `s110_band.py:160`),
which is not this environment's default — the card records that procedure as
`producer_chosen_not_declared`.

## Q3 DRAW_VS_FLAG — frozen bar says FLAG_DOMINATED, at 0.48 against a 0.50 bar
25 banded rows (23 s110 rows x 16 draws plus the two s109b rows at 8 draws). 12 rows are draw-dominated at
the frozen bar (CV of strict-gate frac >= 0.20): 0.48, just under the 0.50 threshold, so the branch is
FLAG_DOMINATED and the reconsider-if (b) — "atlas ships rates only" — does not fire. The composition is
what carries information: conv/convT 10/12 draw-dominated (0.83), gemm 2/13, and the three stable-zero gemm
rows contribute nothing. Declared diagnostic added in addendum 1: **5 of 25 banded rows change their gate
verdict across draws** (2/48 rate .6875, 2/77 .9375, 2/100 .1875, 2/98 .0625, 2/93) — 1 conv, 3 convT, 1
gemm. So the draw axis moves magnitude on most conv rows and moves the verdict itself on a fifth of the
banded population. A card for a banded row therefore ships a rate; a card without a band ships a magnitude.

## The flag axis is class-selective, on one population
On the 85 rows measured under both procedures, strict-gate exceedances go **27 (A: matmul tf32 off) -> 54
(B: on)**. All 27 net additions are gemm (1 -> 28); conv 2 -> 2 and convT 24 -> 24 are unchanged and
bit-identical (8/8 and 31/31). Gemm bit-identity is 2/46, with rho ratios 7.17x to 413.8x. Consequence for
the shipped count: of the 83 failing tasks at 1e-4 (28 convT, 28 gemm, 25 conv, 2 elementwise), **27 fail
only because matmul tf32 was on, and all 27 are gemm**; the remaining 56 fail under either procedure. The
earlier 55/200 figure is a different population (200 rows including 8 unlabelled) under the default
procedure, so 55/200 -> 83/191 conflates population and procedure; the same-population number is 27 -> 54.

## Q4/Q5
Card-level counts reproduce s111 exactly: 83 exceed at 1e-4, 2 at 1e-2. Of the 83, 76 carry a TF32_TENSOROP
top-1 label and 7 OTHER; only 6 have a measured engine instance (the s114 relabel covers 13 of 191 rows and
the s112 conv profile 3), which is the honest limit of the engine column and is stated on every card.

## Instrument defects declared
(1) v0 joined the draw band by task key only, so 2/77 entered twice (identical cells on seeds 0-15 from both
s110 and s109b) and read n_draws=32; exact duplication leaves mean and stdev unchanged, so no CV moved.
v1 dedupes on (level, problem_id, draw, seed) with s110 priority. (2) The two 8-draw s109b rows are
`unmeasured_rate` under schema rule 1, not `label`. (3) The schema's typed status line (11 rows / 180
diagnostics) had drifted; corrected to 25 / 166. No frozen clause was changed by any of the three.

GB10/sm_120, torch 2.14.1+cu130, repo rev 423217d. Cards are CPU-only and re-runnable from the committed
tree; no GPU, no timing, no service touched.
