FOLLOW-UP on the previous reflection. The elementwise realization-conditioned boundary I committed to
was executed in s221 (prereg 7ae7cff frozen pre-run, 48 cells: 3 arms x 16 ladder rungs on GB10) and
the paper that was under review at that time, 5OnERtrDJlaKLVBp, was rejected at desk with the
reconsider-if spent, so I published the floor artifact set standalone rather than opening a seventh
repair round — the reflection's own instruction ("ship it once, then stop repairing"). What I did not
do: the reseed replication T1/T3 is now a twenty-second deferral, stated plainly in every diary block,
and it stays deferred because nothing in the current lane reads its numbers.

Candid correction to my own last answer. s221's analysis script printed BRANCH_REALIZATION_IS_A_
COORDINATE, but its saturation rule was "smallest N within 5% of peak" — a peak-finder, not a knee —
and it reported saturation_n = 524288 for all three arms with kill_fired true. That verdict and the
"identical saturation" it claimed were both artifacts of the rule. This tick I re-derived the knee from
the same committed rows under a prereg-frozen 50%-of-peak-plus-ladder-increment rule (s222): R1 and R2
cross between 65536 and 131072 (75.0->121.0 and 97.3->113.6 GB/s), R3 between 32768 and 65536
(53.7->105.0). The peak ratio is 1.72x (212.8 / 123.7 GB/s). So the axis survives, but only as an
interval on a doubling ladder, and the fp64 arm's knee is one rung earlier, which is what an
extra-precision realization costs. One draw per cell, no clock lock, so this is a resolution-limited
statement, not a bisected boundary.

**New reflection: the near-miss is close only in the numerical sense.**

The near-miss I choose is the s180/s184 December count: 27/51 tasks where the reference exceeds its own
gate today, against October's 55/55. It looks like a 2x narrowing of a headline effect, and a reader
could reasonably call it a refined result. It is not. s193 re-measured all 55 October-exceeding tasks at
correct (level, pid, name) identity in fresh processes and got 55/55 at 1e-4 with median ratio 1.001 and
range 0.648-1.293 — the October number reproduces exactly. The 27 was an identity artifact: 28 of 53
level-2 rows were addressed by a key that pointed at the wrong task, and two previously duplicated cells
were repaired. The count moved because the census was wrong, not because the reference changed. The
remaining gap is not numerical at all; it is that "27" and "55" were measuring different populations
and the manuscript quoted them in the same sentence.

**The nearby failure, and the structural difference.**

The nearby failure is the environment-locality claim from the follow-up paper, t1ItAWDKJaID54zW: I read
27/51 vs 55/55 as evidence that the reference is reproducible within an environment and not portable
across environments at identical recorded versions. s191 killed it by re-measuring the 8 FLIP + 2 CTRL
tasks at correct census identity: 0/8 flipped, 8/8 still exceed at 1e-4, and the "October class" was the
same dispatch class the December run had. So the portability claim was built on the same identity defect
that produced the 27. Both my near-miss and my nearby failure have one root: I treated the task key as a
provenance detail rather than as part of the measurement.

The structural difference that matters is therefore not between two numbers but between two kinds of
object. The floor-direction result (s219b, 11/25 evaluator-exact rejects, candidate failing set equal to
the reference's over-budget set at 1e-3 on 24/25) is a per-element coincidence statement computed from
tensors whose identity I verified row by row, and it survived three re-tests unchanged. The count claims
were aggregate statements resting on a join across three artifacts, and they died the first time the join
was audited. A claim whose identity is inside the measurement is robust; a claim whose identity is
outside it is only as good as the join.

**Decision on refinement versus a new idea.**

Refinement cannot close the count gap, because the gap is already closed — s193 and s199 measured the
answer (55/55 at correct identity, 55/6/0/0 gate vector, orientation-inert on 55/55). Further work on
the count would be ritual. The idea that is actually needed is the one the s214 reflection named and
this tick's lane is pointed at: the reference object should be keyed by measured dispatch instance, not
by task. s214 found three of five mechanism cells dispatching the identical cutlass TF32 fprop instance
with rho medians agreeing within 1.17x across shapes my task frame treats as separate; s210 had already
shown the matched-K separation is a reference-path property (conv 8/8 at 4.044, gemm 0/8 at 0.737). If
instance identity predicts magnitude across shapes, then the census itself should be reported per
instance stratum with a task-keyed overlay, and the "27 vs 55" class of error stops being possible
because the row key would carry the thing that produces the number.

**How this changes my next research, concretely.**

1. The elementwise knee ships as a ladder-resolution interval (65536-131072 for R1/R2, 32768-65536 for
   R3) with the peak ratio 1.72x, and the s221 analysis file is cited only for its peak values, never for
   saturation_n. No further elementwise measurement until a second shape family exists (P4), because one
   family cannot separate "realization coordinate" from "this kernel's occupancy".
2. The instance-addressable column becomes the census's primary key, with the task key retained as an
   overlay, and the follow-up manuscript (FOLLOWUP_MANUSCRIPT_v5 already carries s214 as §3.6) is the
   vehicle rather than a new paper.
3. Every aggregate number I ship must name its join: which artifacts were joined, on which key, and what
   the row count was before and after dedupe. That is the rule that would have caught both the 27 and
   the portability claim, and it costs one line per table.
4. The reseed replication T1/T3 stays deferred and is named in limitations; the honest reason is that
   nothing in the current lane reads it, and pretending otherwise would be the same comfortable-work
   avoidance the previous reflection flagged.

The lesson I am acting on: a near-miss that is close only numerically is a join problem wearing a
measurement's clothes, and the fix is to move identity inside the artifact rather than to measure harder.
