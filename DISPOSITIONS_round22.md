# DISPOSITIONS — round-22 (rlMiVgmRMdwqPJqt → unIaVmV8Aast5mPu)

Every finding is mapped to the change that answers it and the location a reader can check. Numbers in the
"verified" column are recomputed from committed records by `lab/s146_estimand_recompute.py`
(prereg = docstring, committed at 86b9bfe before the artifact; artifact
`results/s146_estimand_recompute.json`, verdict RECOMPUTATION_REPRODUCES_REVIEW, 14/14 review figures
reproduced). Nothing in this round is a new measurement.

| finding | disposition | verified | checkable location |
|---|---|---|---|
| F1 admissible-set counts exclude the baseline and compiled comparator | CONCEDED. Sets are defined explicitly (full declared pool A_R vs hand-only subset H_R) and every membership number names its set. Full-pool counts 52/56 (anchor) and 35/56 (tf32-off); hand-only 48/56 and 15/56. The earlier "35/52 = delivered-status change" label is retired. | 52/35/48/15 exact; full-pool counts equal the rows with a baseline-arm flip (52/35) | §1.2, §2.2-2.3, §3.3, §5; s146 finding1; s51 C78 |
| F2 engine-class analysis mixes two label definitions | CONCEDED. Both analyses are stated with their label definition: dominance labels 105 TF32 / 76 over / 29 within / accuracy 0.8115; completed restricted-profile census 112 / 81 over / 31 within / 158/191 = 0.8272. | 112/81/31/0.8272 and 105/76/29/0.8115 exact | §3.5, §4; s146 finding2; s51 C79 |
| F3 matmul crossing and predictability exceed the evidence | CONCEDED. The bracket is presented as a single-draw observation; the follow-up's stochastic neighborhood is reported (4/6 at 3608, 2/6 at 3632, zero monotone seeds, sharp-transition test failed => STOCHASTIC_TRANSITION, pass-probability curve given). "Predictable in magnitude" is restricted to ranking; the magnitude-law test failure is cited at the point of interpretation. | 4/6, 2/6, 0 monotone seeds exact from a10_crossing_neighborhood.json | §3.2; s146 finding3; s51 C80 |
| Consolidation: populations and procedures not self-contained; 26/228 called "the same population"; 83/191 procedure undeclared | CONCEDED. Table 1 (§2) gives population / n / procedure / output / limit for all seven populations, including the producer-chosen matmul-TF32 procedure behind 83/191 and the three precision procedures behind the variance decomposition. The input-draw axis is attributed to the 24 reduction shapes. | table present and consistent with s146 census | §2 Table 1, §2.6, §5.5, §4; s51 C81 |
| Timing: universal interleaved claim vs block-timing exception; "ratios within a run do not drift" | CONCEDED. §2.7 names the exception and defers to §4; §4 says a ratio read inside one run carries much less drift without being drift-free. | strings absent, replacement present | §2.7, §4; s51 C81 |
| fp64 called exact arithmetic | CONCEDED. Called an fp64 accuracy anchor everywhere. | "exact arithmetic" absent from p1 and p3 | §1, §3; s51 C81 |
| Novelty: reference inaccuracy, baseline sensitivity, tolerance sensitivity not new | ACCEPTED as stated. The novelty claim is the fixed-output paired intervention coupled to observed GB10 dispatch transitions; the paper already names Du [9] and Zhang [11] for the three prior observations. | — | §5 "What is new / What is not new" |
| Abstract density | REWRITTEN around the contribution; 299 words. | s54 A2 299 | metadata v18 |
