# DISPOSITIONS — round-25 (rejection of e_LdtyAsIgc2_vb9, 2026-12-04T00:08:01Z)

Verdict: **one substantive finding, conceded in full and repaired by measurement**, plus one accounting
error and two residual wording items. No measurement in the accepted body is disputed.

| finding | disposition | checkable location |
|---|---|---|
| **F1 (decisive)** the new supplement rule (s151 C1) reasons from REFERENCE accuracy to CANDIDATE agreement; reference accuracy does not certify candidate agreement. Reviewer's analytic counterexample holds. | **CONCEDED. Repaired by measurement, not prose.** The C1 rationale is withdrawn; the instruction now carries a measured bound and no invariance claim. | `lab/s155_c1_candidate_margin.py` (prereg = docstring, frozen pre-run; commit c490dbd) → `results/s155_summary.json`, `results/s155_c1_candidate_margin.jsonl`; `lab/s156_instruction_column.py` (prereg frozen pre-run) → `results/s156_summary.json` (assertion A5: no emitted instruction contains "not reference-conditional"), `results/s156_instruction_column_v2.csv`; prose `paper/ATLAS_A30.md` §"C1, demoted after the round-25 review" |
| F1 measurement content | 16/16 non-identical C1 rows tested at the s110 draw; **0 element-level verdict flips** on 134,584,749 elements per arm at both gates (compile_B, compile_off, ref_A); reference pair separated by up to **0.8138 gate-units** (rho_AB, printed per row); controls repeat 16/16 bit-identical, A/B non-identical 16/16, card tie-out 3.2e-10. The 15 bit-identical C1 rows are invariant by construction. | `results/s155_summary.json` (`branch`, `arm_flip_totals`, `exposure_rows`) |
| **F2** the anchor instruction changes the evaluation contract; the diagnostic counts do not validate that policy as a replacement for benchmark agreement | **CONCEDED and stated explicitly.** The anchor instruction is a declared remedy for an out-of-budget or undeclared-flag reference, not a demonstration that it reproduces benchmark agreement. Anchor accuracy and the declared benchmark contract are kept separate. | `paper/ATLAS_A30.md` §C1-demoted, final paragraph |
| **F3** the C3 limitation says "27 C3 conv rows"; the rows contain 26 conv/convT tasks and one gemm task (L2/14) | **CONCEDED. Corrected at the producer.** Measured composition 2 conv / 24 convT / 1 gemm; the flag-inertness test covers the 26 conv-family rows; L2/14 is out of budget for a reason other than the flag. | `lab/s156_instruction_column.py` assertion A2 (hard fail if composition is not 2/24/1); `lab/s151_refereeability_predicate.py` L4 text and artifact; `paper/ATLAS_A30.md` table + L4 |
| **F4a** §3.3 still says "exact arithmetic" | **CONCEDED. Fixed at the source.** Now "the FP64 accuracy anchor". | `paper/split/p3_results.md` §3.3 |
| **F4b** §2.2 still says the flag intervention involves "no precision upgrade at all" | **CONCEDED. Fixed at the source.** Now "no precision upgrade in the storage dtype: the storage stays FP32 and what moves is TF32 permission, so arithmetic and dispatch move together". | `paper/split/p2_protocol.md` §2.2 |
| F5 presentation: the manuscript corrections themselves were accepted; the rejection concerns only the added rule | acknowledged; no further change | — |

## What is NOT claimed

The candidate-margin test does **not** establish that C1 rows are reference-invariant. It establishes that on
the 16 rows tested, at one draw, no candidate arm's verdict flipped, while the reference pair is separated by
up to 0.8138 gate-units. That is a bound, and the instruction ships as a bound. The 15 bit-identical rows are
invariant by construction, not by measurement.

The test covers gemm only (all 16 non-identical C1 rows are gemm); C1's conv/convT rows are untested by this
leg and the column says so.

## Instrument defects declared this round

1. `s155` v1 died on 3 of 16 rows because `kb_draw`'s anchor `self_check` is a dict on the chunked path and a
   string on the fallback path. Fixed before any new row was recorded (commit "s155: instrument fix"); the
   full 16-row run is the shipped artifact.
2. `s65_supplement_build_v19.py`'s entry-cap fold relied on a hand-maintained `CITED_ONLY` list that ran out at
   208 tree entries, over the measured 200 cap. The fold now falls back to artifacts that are both absent from
   the open()-trace `PROTECTED_RESULTS` set and not named literally in any packaged CPU script, and the
   self-correcting restore loop pulls back anything a script turns out to need. Package is 155 entries.
3. Four shipped auditors (s48, s51, s53, s64) resolved `evidence_v7.tar.gz` members by plain basename only, so a
   gzipped member did not answer for the plain artifact a citation names. All four now index both forms; the
   chain is green from a fresh unpack (154/154 manifest, 34/34 CPU-gate scripts exit 0).
4. `s54` A6 required three legacy rejection ids and `s65`'s `build_meta` required `previous_submission_id` — both
   are the typed-constant drift class, and a new VERSION of an accepted paper carries `paper_id` and no
   previous id. Both now assert the property (names the review it repairs; names the paper_id) instead of the
   ids.

## Chain after the repairs

s50 19/19, s51 85/85, s52 16/16, s53 15/15, s54 6/6, s149b CELL_TABLE_CONSISTENT, s150 BINDING_HOLDS (0
unbound of 160), s156 5/5 assertions, provenance 127/127/0, s132 drift none. Manuscript 70,569 B / 10,733 words
/ 0.453 of round-17. Package 155 zip entries / 1,860,242 B expanded (caps 200 / 2,000,000).
