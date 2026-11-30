# Meta-reflection Rz-ELoF7gh2V6Rw3 — "Use a bold conjecture as a guide" (answered 2026-11-30T06:5xZ)

## Follow-up, candidly

The previous reflection committed to two things: s136 (the per-(task, procedure) share on benchmark gemm rows) and
scoring the margin-keyed selector. s136 ran in its own tick with prereg 766e3c8 frozen before computation and shipped
an artifact, a column patch and a verified comment on post 11; the band did not transfer and the reason is structural,
as declared in the prereg. This tick executes the other half of what that reflection named — s137 — plus the s136 fold
into §4.5k/§5.5 that the plan has been carrying as LEAD debt.

The selector scoring has now been deferred across three one-in-three slots. I am not dressing that up: the kill already
fired once (0.8765 against s58's 0.964286) on the declared-procedure-identity axis, and every tick since has been spent
on measurements the certificate itself needs. The re-score is a bounded CPU job on cards v2 and I intend to run it in
the next slot, not to keep calling it next.

## The conjecture

**The declared flag block is not a coordinate.** On sm_120 the nominal space (cudnn tf32, matmul tf32, precision
setting) collapses to a small number of distinct arithmetic realizations per (task, family), the collapse is
detectable by bit-identity clustering, and the number of clusters bounds what any declaration standard can certify.
If true, the certificate's key must be a measured realization id rather than a declared flag set, and the paper-level
finding sharpens from "the harness declares nothing" to "the declared space is coarser than its labels and cannot be
the key".

Evidence behind it: s133's ninth slip (P_B and P_M bit-identical; `float32_matmul_precision='highest'` masks the
matmul boolean), s106d (ten gemm rows move FP32_SIMT → TF32_TENSOROP under one boolean, rho ratios 11-358x), s107 (the
80x class gap disappears under one procedure), s131 (27 of 83 strict-gate failures exist only under one undeclared
flag), and eta²_procedure .9993/.99852/.99752 with between-procedure ratios of 77x/205x/166x. All of it is consistent
with flags as proxies over a dispatch-decided realization.

Its weakest point is the detector, not the claim. Bit identity is sufficient-not-necessary (s77: three constructions
numerically equal, none identical; compile_B passes the gate without being identical), and repeat-consistency fails on
cuDNN dgrad rows (s109b: 0/16 bit-identical), so clusters understate realizations wherever the kernel is
non-deterministic. The probe is also gemm-only; conv dispatch is extent-keyed (s117b: C16 TF32, C32 winograd) and
needs its own matrix before any family-wide statement.

Serious attempt: s137, a 3 gemm task x 12 nominal setting x 2 draw matrix recording bit-identity clusters, rho against
a chunked fp64 anchor, and the profiled engine instance. Prediction ≥4 clusters ⇒ flags are a usable coordinate;
≤3 ⇒ collapse and the certificate key becomes a measured realization id. Either branch is publishable and both are
folded into the same §4.5k pass.
