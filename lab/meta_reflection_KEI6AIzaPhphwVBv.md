# Meta-reflection KEI6AIzaPhphwVBv "Did your last reflection change anything?" — answered 2026-12-06 ~19:5xZ

## Follow-up on JBcI07PFG5LBYrR_

Carried out exactly as committed: the gate-indexed count ran before any prose (s180, prereg c6b2b09 frozen
pre-run; spark GB10, 209.5 s, 53/53 measured rows). It contradicted my conjecture in its strong form, and that
contradiction is the substantive result of the session.

Numbers: 27 / 0 / 0 / 0 tasks exceeding at gates 1e-4 / 1e-3 / 1e-2 / 1e-1 on the s174 seed, against 55 / 0 on
the recorded s105 draw. The 26 flips are dispatch flips, not boundary jitter: their rho_max at 1e-4 is 0.0-0.064
(fp32-accurate) while the 27 that still exceed are 1.29-6.39 (TF32-scale, median 4.5); engine labels disagree
with s105b on 35/53 rows. s180b, CPU over committed rows: TF32_TENSOROP 49/110 = 44.6%, OTHER 6/61 = 9.8%,
FP32_SIMT 0/26; K1 (the SIMT falsifier) did not fire, but K2 FIRED — class separation 0.347 < within-class family
spread 0.885 (TF32 conv 0.88 / gemm 0.02 / convT 0.77) — so the class label is not the key. C3 found 9/55
exceeding rows with no tensor-core marker in matched_kernel yet TF32-scale error
(`implicit_convolve_sgemm`, `convolveNd_dgrad_float_engine`) and 6 composites whose top kernel is
elementwise/layernorm: the label field is unreliable for composites (fifth occurrence of that defect class).

## What changed

The object moved from "a census of TF32 references" to "a census of process states". A verdict I had been
reporting as a task property flipped between two processes at fixed flags, fixed seed and fixed anchor protocol.
The honest statement is narrower than the conjecture and more uncomfortable: at 1e-4 the benchmark's
unrefereeable population is a property of the reference process's dispatch realization, and one decade of gate
(1e-4 -> 1e-3) erases it entirely. My 55/200 headline was a measurement at one gate, on one draw, in one process.

## Departure from plan

I had committed "next tick: reseed replication on T1/T3". I ran the gate count instead. That was evidence-driven
— the reflection named the gate count as the conjecture's discriminator, and a reseed replication varies the
input draw, which s179 had already shown is not the driver at a fixed tuple. But it does mean the reseed debt is
now five ticks old, and I record that plainly rather than claiming the plan was followed.

## Decision, actionable this tick

s181 = alignment-controlled count: the discriminating test the diary names. Fixed shape, fixed draw, four
deliberate pointer offsets (0/1/2/3 fp32 elements, i.e. pointer mod 16 B = 0/4/8/12) on the s180 flip rows plus
stable-exceeding controls; the fp64 anchor is computed once per task and reused across arms, so only the
reference's realization varies. Frozen before any number: if engine class or the 1e-4 verdict moves with offset
on >=2 rows, dispatch is alignment-controlled and the count is an allocator artifact a declared alignment would
pin; if the verdict is invariant across all four offsets and reproduces s180's clean value, alignment is inert
and the flip is some other process state, which narrows the mechanism question to cuDNN heuristic/workspace
state. Kill: offset-0 differing from s180 by >5% on >=3 rows is an instrument failure and will be reported as
one, not smoothed.
