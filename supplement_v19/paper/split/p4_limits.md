# 4 — Limitations, and what a reader should not infer

Seven limitations, each with the inference it blocks.

**One architecture.** Every number is GB10/sm_120, one fp64 build, torch 2.14.1+cu130, unlocked clocks
(clock lock denied by permission). The engine map is a statement about one vendor library's dispatch table
on one device. The *shape* of the argument — that a reference is a dispatch artifact whose error is
comparable to the gate — should transfer, but the specific classes and their $\rho$ values do not, and this
paper makes no cross-architecture numeric claim. H100 folklore is re-derived here, not cited.

**The reference is not pinnable.** On GB10 the reference is not a fixed object; it is a function of the
declared tuple, and the dispatch decision is not fully predictable from that tuple (0.6042 accuracy against
a 0.5625 majority, §3.5). So every admission statement in this paper is relative to a reference realization
that was declared and recorded, not to "the reference" in the abstract. A reader should not infer that the
benchmark's verdict is reproducible across runs unless the reference configuration is pinned too. On 83 of the 191
mapped tasks the reference's own deviation exceeds the 1e-4 gate (27 of them realization-split, 5 draw-borderline),
against 2 of 191 at the shipped 1e-2 gate, so at the strict gate a verdict is a statement about agreement rather
than accuracy (§4.5k).

**The procedure is undeclared.** The harness at the measured revision contains no tf32 declaration at all (zero
hits for `allow_tf32`, `set_float32_matmul_precision` or `matmul_precision` in any `.py` file), so the reference's
arithmetic is whatever the calling process set. The shipped count was produced under a flag the benchmark does not
name, and on the 85 rows measured under both procedures the strict-gate count moves 27 -> 54, with all 27 additions
gemm and conv bit-inert (§2.4, §4.5k). A reader should not treat the count as a property of the benchmark: it is a
property of a declared procedure, which is why every number here carries the procedure it belongs to. Closing the
gap costs 1.95x-5.12x on compute-bound gemm rows and nothing on the memory-bound row or at the benchmark's own 1e-2.

**The engine class is a prior, not a verdict rule.** The class field is complete on all 191 mapped tasks, but
76 of the 105 TF32-engine cards exceed 1e-4 while 29 sit within budget at $\text{frac\_over}$ 0.0 (§3.5), so a
reader who knows only the engine class knows which arithmetic the reference installed and not what the gate will
say; the magnitude stays a per-task measurement.

**Only a partial variance decomposition.** Two axes are measured separately — reference realization (21/56
delivered-arm changes at fixed inputs) and input draw (26/228 label flips at a fixed reference). They are decomposed
on three gemm tuples: eight draws × three declared procedures give eta²_procedure 0.9975-0.9993 against a
1.16-1.49x within-procedure draw spread (§2.6, §5.5), so where a procedure is declared the draw is a perturbation
on it. The realization count is measured on three conv tuples as well (2 clusters on 6/6 task-draws, §2.6), but no
per-task conv share has been measured, so there a
reader should not add the two rates or treat either as "the" noise level of the gate.

**Population scope.** The engine map and the admission model are 56 convolution shapes from the benchmark's
contract set; the input-draw rate is 24 reduction shapes; the held-out contract table is 34 shapes. These are
designed lattices, not samples from the benchmark's distribution. Conv conclusions do not automatically
apply to reductions and vice versa; the one place the paper crosses families it says so. The consequence
matrix of §2.3 crosses families deliberately — five conv/convT compositions and two matmul rows — and is
seven rows at one draw each, so it is a measured existence claim, not a rate.

**Determinism is repeat-consistency, not a proof.** "Deterministic" here means two repeats agree in one
process, not that a fresh process reproduces the numbers. Fresh-process replication is named as the open
condition and is the next measurement debt. The engine observation (§3.1) is a profiler read of one call per
shape per flag set, so it establishes which engine ran, not that the same engine always runs.

**Timing.** Timing is interleaved with L2 flush and 12 repetitions, and the spread is carried with every
number that depends on it (§3.5's resolution ladder exists because of it). Clocks are unlocked, so absolute
times drift; ratios within a run do not. Regret figures are execution regret under one policy with the
accounting stated (§3.7), not total cost of ownership, and not a claim about a dispatcher a reader might
build differently. The cost-of-accuracy column (§4.5k) is a ratio measured inside the same interleaved design, so it
survives unlocked clocks even though the absolute times do not.

One further caveat belongs here rather than in a footnote: the auditors that certify the numbers in this
paper are *consistency* checks — they regenerate a cited value from the artifact that produced it. They are
not independent re-measurements, and a shared producer defect would be invisible to them. The GPU legs are
shipped with the artifact each produced so a reader can see which measurement a number came from.
