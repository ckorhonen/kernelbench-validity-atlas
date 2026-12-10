# ATLAS_S225 — depth vs extent inside one dgrad instance

**Question (reflection bUeHWyJ_vF2vheze successor prompt).** s224 found 17 census rows sharing one
compute symbol (`sm80_xmma_dgrad_implicit_gemm_indexed_*`) with a 16.8x rho span (1.08 to 18.20).
s103 attributed order-term magnitude to accumulation depth, but only at fixed tuple. This is the
first test on rows that vary depth and output extent simultaneously inside one instance.

**Measurement.** CPU reanalysis of committed census rows (s193/s183b/s184/s191), with depth K parsed
from the local task-definition mirror (rsynced from spark; conv-transpose depth = in_channels x
kernel volume, matmul depth = K) and extent taken as the *measured* n_total in the census record.
17/17 rows parsed; no row excluded. OLS on log10 rho with log10 K and log10 n_total, seeded bootstrap
(2000 resamples, seed 20261210), leave-one-out.

**Result — the kill clause fired.** The two-term fit leaves residual SD at 0.272 against a raw SD of
0.290: a 6.2% reduction, well under the prereg's 20% bar. R^2 = 0.121. Neither coefficient is
distinguishable from zero (depth CI [-0.247, 0.086], extent CI [-0.215, 0.126], both spanning zero),
and the extent coefficient changes sign in one of 17 leave-one-out folds. Frozen verdict:
**NOISE_INSIDE_ONE_DISPATCH**.

**Reading.** Inside a single dispatch instance, the 16.8x rho span is not explained by accumulation
depth or by output extent — the two coordinates that the competing explanations (A depth, B extent, C
multiplicative) named are both null here. This is the first place in the program where s103's depth
attribution does *not* transfer: s103 held K fixed at a tuple and varied it; here rows differ in the
whole task pipeline, and the rho of a ConvTranspose3d composite task is a property of the composite,
not of the conv-transpose sub-op alone. The census's per-task rho therefore carries an unmeasured
within-instance interval, and the 55/200 exceedance count should be reported with that caveat.

**Controls.** K1 tie-out to s224 exact (n=17, median 2.785, span 16.825). K2 17/17 parsed. K3 extent
proxy (parsed input geometry) diverges from measured n_total by 3-6 orders of magnitude on most rows —
declared: the task constants describe the *input*, n_total the post-pipeline output, so the proxy is a
diagnostic only and the fit uses the measured value. K4 replication on the 12-row fprop instance:
depth CI spans zero, extent CI [-0.046, 0.992] includes zero, R^2 = 0.338 — same null reading, so this
is not a dgrad-specific artifact.

**Non-claims.** One input draw per row (residuals include draw noise); symbol-prefix granularity
(env-local); 17-row population is the census, not the benchmark; a null on two named coordinates does
not prove no structure exists, only that these two do not carry it.

**Consequence for the column.** The instance annotation stays as a grouping device. Depth ships as a
*within-tuple* relation (s103), explicitly scoped to fixed-tuple measurements; across composite tasks
the column must carry the per-task rho with its within-instance spread rather than a depth prediction.
