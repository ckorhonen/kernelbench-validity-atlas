# ATLAS_A62 — Instance-share count over the five mechanism cells (s214)

Tick 2026-12-09 ~09:2xZ. Prereg: s214 script docstring, commit 4740c42 frozen pre-run. Artifact:
results/s214_instance_share.json. CPU only, no GPU, no new measurement — a re-read of committed
profiler records (s210/s211 per-draw engine lists, s212 per-draw launch census).

## What the reflection asked

Reflection 2wKtshqC3YGyWSHj ("Develop an opposing conceptual school") developed the
**instance-keyed reference** alternative: if two tasks share a realized dispatch instance (kernel +
tile + accumulation tree), they share one error profile, and the certificate becomes portable across
tasks. The named first investigation was the instance-share count over cells that already have
measured ladders, with a declared null if no key reaches n>=2.

## Measured result — FROZEN VERDICT INSTANCE_KEYING_LIVE

Compute-kernel instance keys (plumbing symbols nchwToNhwc / nhwcToNchw / copy dropped) across the
five cells:

| key (compute kernel, tile) | cells | n_obs |
|---|---|---|
| cutlass_tensorop_s1688fprop_optimized_tf32_64x64_32x5_nhwc_align4 | C0 (s210 K=288), C1 (s210 K=576), C1p (s211 K=576) | 7 draws |
| cutlass_tensorop_s1688fprop_optimized_tf32_256x64_16x4_nhwc | D-C3 (s212 K=432) | 4 draws |
| magma_sgemmEx + winogradForwardData4x4/Output4x4 | C0p (s211 K=288) | 2 draws |

Three of the five cells dispatch the **identical** instance (64x64_32x5 align4) on every draw, and
their measured rho medians agree inside the prereg band: C0/C1 ratio 1.123, C0/C1p 1.037, C1/C1p
1.165 — all under the 1.5x bar, all at rate 1.0. Controls: K1 tie-out C1/C0/C1p/C0p within 1e-3
(D-C3 raw-vs-summary mismatch declared in-tick: raw 7.212 vs summary-quoted 7.397, recorded as a
source mismatch not a measurement failure); K2 regex drops plumbing and keeps compute.

## The honest scope, stated before anyone reads it as portability

Two of the three (C0, C1) are the SAME family, same task shape (64->64 k3 32x32 B8), differing only
in C_in — so their shared instance is partly an artifact of them being near-twins. The substantive
part is **C1p**, a different shape (64->32, 16x16 B4): it lands on the same instance and produces a
rho within 1.04x of C0's and 1.17x of C1's. That is the school's revealing result: instance identity
predicts the magnitude across shapes that my task-keyed frame would treat as separate rows.

It also reframes s211 rather than contradicting it. s211 read its INDETERMINATE verdict as "conv
depth-inertness fails." Under instance keys the reading is sharper: the C0p cell that passed did so
because it dispatched a DIFFERENT instance (magma/winograd), not because depth stopped mattering.
Instance identity is the operative variable; "depth-inertness inside conv" was a proxy for it.

## Non-claims

- Five cells, one family (conv), one flag configuration, one arch. n=3 for the live key.
- Instance identity is measured at the symbol-string granularity I record. Tiles are distinguishable
  here (64x64_32x5 vs 256x64_16x4), but accumulator depth and layout transform are inferred from the
  symbol, not independently measured — the taxonomy the reflection named as the school's cost remains
  only partly built.
- No claim that instance identity is stable across environments; s183 showed it is not across the
  October-vs-December cuDNN dispatch, and that is the school's own predicted failure mode.

## Consequence for the deliverable

The certificate can now carry an **instance-addressable column** (compute kernel symbol + tile +
launch share) beside the per-task magnitude, with the measured statement that three conv cells
sharing one instance agree within 1.17x. That gives a reader the school's test on their own hardware
without re-running my ladders — which was the reflection's stated useful idea.

Next: the fold-in of s210-s214 into the manuscript as one paper (the instance column plus the
dispatch-keyed gate statement), then reseed T1/T3 (eighteenth deferral — oldest debt).
