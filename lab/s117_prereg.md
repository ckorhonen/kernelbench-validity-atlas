# s117 prereg — named-engine join to the s115 arm rows (M2)

Frozen before execution. CPU only, committed artifacts, no GPU.

## Question
s115 closed ownership of conv gate failures by *declared arm precision* and listed "declared precision not
named engine" as an explicit non-claim. This leg names the engine the reference actually dispatches on each
of the s115 rows, then asks whether the reference-owned failure fraction is a property of that engine class
or of the declared precision alone.

## Population
results/r1_conv_gated.jsonl, sha256 e578e4a438659dda6b841dce50deb97877318a70ea745e12030cc245f3ef56bd
(56 rows, 672 arm checks, 560 hand arms). Tie-out target: results/s115_ownership.json
sha256 dfab899c85ae3e80796726f5eeb3ec07165192d604226cfef801e7a52fea58a5.

## Join table (provenance-tagged; P1)
Measured dispatch cells for 3x3 s1 fp32 conv, keyed by C_in:
- C_in 8, 16 -> FP32_SIMT, `implicit_convolve_sgemm` (s101b dispatch_probe, sha256 987a1a9f8b4e427a8446bf98cbc469b810eddbc78ef68530b12e9cf5957ded80)
- C_in 32, 64 -> TF32_TENSOROP, `cutlass_tensorop_s1688fprop_optimized_tf32_128x64_32x3_nhwc_align4` (same artifact)
- C_in 192 -> TF32_TENSOROP, `cutlass_tensorop_s1688fprop_optimized_tf32_128x64_32x3_nhwc_align4` (s103b, sha256 0e217f3ded23b4335afe92784604506f7bd3ed4931acdd3f0a46b4d15eea5da3)
- C_in 256 -> TF32_TENSOROP, cutlass tensorop instance (s104b, sha256 af8676fc3c0ed55d19d470ba9310fc930b8722568d02a98d2b55641126bec892)

Coverage taxonomy, declared per row and never imputed:
- MEASURED_EXACT: C_in in {8,16,32,64,192,256}
- MEASURED_BRACKET: C_in strictly inside a measured interval whose two endpoints carry the same class
  ((32,64) -> TF32, (64,192) -> TF32, (192,256) -> TF32)
- EXTRAPOLATED: C_in < 8 (FP32_SIMT by one-sided extrapolation) or C_in > 256 (TF32 by extrapolation)
- UNRESOLVED_GAP: C_in in (16,32), where the bracketing measured cells disagree (16 FP32_SIMT, 32 TF32)

## Statistic
Recompute s115's frozen q = err_vs_fp32ref / max_abs_err on every failing hand arm (q < 0.5 = REFERENCE_OWNED),
then report, per joined engine class: n failing arm-checks, n reference-owned, fraction, and the same split by
declared precision. Rows are the unit of the join; arm-checks are the unit of the count, and both counts are
asserted.

## Prediction (frozen)
Reference-owned failures concentrate in the TF32 cells: fraction(TF32) - fraction(FP32_SIMT) >= 0.20.
Rationale: when the reference itself runs FP32_SIMT its own error is small, so a failing ieee hand arm is
candidate-owned; when the reference runs a TF32 tensorop engine at these small K, its error is the dominant
term and an ieee arm sits closer to fp32 truth than to the reference.

## Kill / falsifier (P5)
If |fraction(TF32) - fraction(FP32_SIMT)| < 0.10 the join is flat: ownership is precision-keyed only, the
engine class carries no additional mechanism, and the s115 non-claim stays open with the column shipping
declared precision alone.

## Controls
K1: 56 rows, 672 arm checks, 560 hand, 540 failing, 175 REFERENCE_OWNED / 365 SHARED, exactly matching s115.
K2: every row receives a coverage label; unresolved rows are counted and reported, never imputed.
K3: the join must not use any field the s115 rows did not already carry (no re-measurement).

## Branch codes
BRANCH_OWNERSHIP_ENGINE_KEYED | BRANCH_OWNERSHIP_ENGINE_INVARIANT | INVALID (controls fail)

## Non-claims
One draw per row; conv 3x3 s1 fp32 only; the join is a dispatch observation borrowed from sibling shapes at
matched C_in, not a per-row profile; class is an observation, not an op-class property.
