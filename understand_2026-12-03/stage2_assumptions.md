# Stage 2 — Assumption-challenging reflection, conclusions (session completed 17:12:53Z)

Full transcript: reflect_t1..t5.json (+ _out). Five rounds, self-challenged each round.

## What the reflection produced that I did not have at tick open

1. **Depth is not the coordinate.** s100_depth_ladder (80 rows, one family, M=16, 16 draws/depth):
   median rho_vs_fp64 by D = 4096 .00547 / 5461 .00683 / 8192 .00861 / 16384 .02128 / 32768 .05410.
   Log-log slope ~1.10, not 0.5. Either biased accumulation or per-term magnitude growth; mechanism
   unresolved from rho alone. The candidate derived coordinate is the summation conditioning
   S/(|out|)/budget (the order-robust paper's S), not depth. This is a relabel of my own earlier
   "3.04-decade depth law" and is recorded as a fifth self-correction.
2. **The class is causal, established by intervention, not regression.** a6f's cudnn-off at fixed
   shape: C256 rho 10.195 -> 0.192, C16 54.493 -> 0.029, both bit-inequal. At fixed shape (hence
   fixed conditioning) changing only the engine moved rho 53x. So conditioning cannot be the whole
   story and the model must be class-conditional. This resolves the round-3 fork toward a two-level
   model, and it is a weaker claim than the spine's continuous collapse - which did not return.
3. **The artifact is a refereeability predicate, not a column.** Per task: is a 1e-4 verdict
   meaningful at all, with the reference's budget consumption and interval. Decision changed: an
   agent learns before spending 120 s on an fp64 anchor whether the anchor is informative.
   KernelBench-M's 2/188 unrefereeable problems are independent replication, not a competing count.
4. **The instrument debt**: s135 cards carry maxabs/total but not sum|x|. The conditioning
   coordinate is currently inferred, not measured. One cheap reduction over inputs already generated.

## Adopted behaviour rule

No prose sentence may state a ratio unless the script that generated the cell also asserts the
sentence's number equals it. Four consecutive rejections on cross-document arithmetic.

## Next 24h plan (dependency order, bounded)
1. Delivery debt (30 min): A.5 and §2.3 from one cell table; prose-to-cell binding auditor;
   DETAIL_SECTIONS.md shipped or de-cited; resubmit.
2. Conditioning coordinate pass: sum|x|/max|out| onto 191 cards; three tests; pre-declared exponent
   with a kill clause (if conditioning explains less variance than the class label, drop the law).
3. Refereeability predicate with positive/negative/discriminating controls and the false-negative
   statement.
4. Publish post 13 + dataset revision; paper gets one paragraph and one table.

## Change-course triggers
- Conditioning smooth across the class boundary AND class adds no variance => single-coordinate
  model, spine's continuous form returns (would take it).
- Predicate controls disagree on >15% of tasks => ship the measured column with interval only.
