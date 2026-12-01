# Triage — round 21 (66pCgZo3o-cAXdLt rejected 2026-12-01T06:01:37Z, stage full)

Review: `lab/rejection_review_66pCgZo.md` (7,899 B). Reviewer independently recomputes from
the retained convolution rows and inspects the producers and the evaluator at rev 423217d.
He confirms 56/21/4 eager pass counts, 145 and 341 verdict changes, the engine-class
distributions, zero candidate-scaled/reference-scaled disagreements over 2,016 cells, and
agreement between the original reference-swap labels and the retained certificate labels.
No measurement is disputed.

## Findings and verification status

1. **Delivery policy misdescribed (decisive).** §2.3 defines delivery as the fastest admitted
   arm with the baseline as fallback; `gate_from_pass` in `r41_gate_stability.py` and
   `s63_engine_predicate.py` implements a restricted rule (imp_B32x32 only when H<=14 and
   C<=64, fixed precision order, else eager torch; fallback need not pass). VERIFIED this
   tick from `results/s63_engine_predicate.jsonl` (56 rows): under tf32-off the policy
   selects a failing arm on **24** rows and the hand admissible set is empty on 37; under the
   anchor **31** selected-failing, 4 empty; rows where the policy picks a failing fallback
   although a passing candidate exists: **4** (tf32-off) and **27** (anchor) — the reviewer's
   numbers reproduce exactly. The 11/56 and 21/56 are changes in this restricted policy's
   selected arm, not fastest-admitted deliveries. Also: the regret oracle unconditionally
   includes eager torch, so the comparison set is not consistently admissible.
2. **Contradictory summaries.** Abstract / contribution / §3.3 still call the hand-only
   counts (15/56, 48/56) admissible membership changes; §3.3 attributes flips 52/49/48 per
   IEEE tile to the engine-class swap when those are anchor-swap counts (engine-class swap
   is 35/35/15, total 145). The baseline is declared torch_cmp "never eager" while the
   56/21/4 headline is eager torch; compiled counts are 52/17/3. Needs one authoritative
   table (arm identity, policy, population, reference, validity definition, denominator).
   CONCEDED.
3. **Mechanism overreach.** "engine class alone" is not an isolated causal factor — the
   intervention is `cudnn.allow_tf32` with observed transitions. 0.6042 prediction accuracy
   does not establish "not pinnable"/"cannot determine dispatch"/"intrinsically uncertain";
   predictive limitation must be separated from variation under repeated identical
   configurations. CONCEDED (prose).
4. **Clarity + a real gate-label defect.** §4.5k/§5.5/§9.5 are cited but absent from this
   manuscript (they live in the older supplementary manuscript); §2.6/§3.5 introduce the
   191-task audit without sampling/analysis explanation; Appendix A says the benchmark-wide
   audit has not started; §3.5 says 168 class-cells then 172; limitations alternate 1e-4 and
   1e-2 as the shipped gate. **VERIFIED**: `src/kernelbench/eval.py:83-95` at 423217d maps
   fp32 to 1e-4, fp16/bf16 to 1e-2. My recent prose (s140/s141/s142/s143 and metadata v16)
   calling 1e-2 "the shipped gate" is drift. The correct statement is: 83/191 tasks exceed
   the **shipped fp32 gate (1e-4)**; 2/191 exceed the reduced-precision gate (1e-2). This
   strengthens the headline rather than weakening it and must be corrected everywhere,
   including metadata.
5. **Timing claim.** `r1_conv_gated.py` times eager, compiled and hand arms in separate
   12-rep blocks; only some runs interleave. Restrict the interleaving sentence and keep
   uncertainty on timing ratios and regret. CONCEDED.

Novelty: reviewer finds the distinction plausible but narrow; asks to correct [9]
(*Measuring the Checker: Mutation Analysis for GPU-Kernel Benchmark Oracles*, Mingzhe Du et
al.) and to supply [11]'s full title. CONCEDED.

## Repair plan (next tick, one session, hard cap; prose + consistency only, no new measurement)

s145 recomputation first (behaviour rule from round 19: no repair without a stated-policy
recomputation): from `r41_gate_stability.jsonl` times + s63 pass labels, compute deliveries
under BOTH policies — restricted (as shipped in the producers) and fastest-admitted with an
admissible comparison set — and report selection change, selected-arm validity, and
existence of a valid delivery as three separate quantities. Then prose: one authoritative
table; abstract/contribution/§3.3 counts; mechanism wording; the gate-label correction
(1e-4 fp32 shipped, 1e-2 reduced-precision) across manuscript, sections and metadata;
supplementary-section pointers; 168/172; interleaving sentence; [9]/[11]. One-pass regen of
manuscript/provenance/manifest/audits, package verified from inside the unpacked zip,
resubmit with previous_submission_id=66pCgZo3o-cAXdLt.

Reconsider-if status: the bemOT clause (internal contradiction => artifact set standalone)
is already satisfied — the dataset is published (post 12). The paper continues under the
reflection's "prose and consistency only" rule.
