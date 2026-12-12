# s235 prereg — composition-structure grouping of the >=10.4x dgrad residual

Status: FROZEN before lab/s235_composition_residual.py exists. Committed first.
Origin: reflection BAGPJvL5-3l9uKFg (be different from peers) answer; s234's Next (1). CPU only, committed records.

## Question
The 16.825x census span inside one measured dgrad dispatch instance (17 tasks, s224/s225) survives sampling
(s229: 6.39x explainable, >=10.4x unexplained), scale (s230: interval width does not inflate), depth/extent
(s225) and input family (s229/s230). Does composition structure — number of stages after the conv, and the
kind of the stage adjacent to the conv (normalization-like vs pure elementwise) — group the residual?

## Population
The 17 s229 tasks (results/s229_dgrad_sampling_summary.json tasks). Stage classification from the task source in
lab/tasks/ (exact-filename resolution; L?/79 -> level1/79_conv_transposed_1D_...py). Parsing rule frozen:
split the forward() body into statements; count non-conv compute statements; classify each stage into
{NORM (batch/layer/group/instance norm, logsumexp, softmax, avgpool/mean over a spatial dim), ELEMENTWISE
(add/sub/mul/div/min/max/clamp/relu/gelu/silu/hardswish/tanh/scaling), GEMM (matmul/linear/gemm), OTHER}.
conv stage = Conv*/Gemm stage that dispatches the reference engine (s224/s225 kind conv_Cin_x_kvol or gemm).
Groups by predeclared rule:
  G1 = single conv-like stage with <=1 elementwise stage
  G2 = conv-like stage followed by >=1 NORM stage
  G3 = >=3 non-conv stages with no NORM stage
  G4 = other (gemm-family or unparsed)

## Quantities
residual = per-task (census_rho / rho_median_s229) as a within-task location ratio; spread = s229 spread.
Group statistics: median and max of census_rho, median spread, and the group-level span (max/min census_rho).
Unexplained residual per task: rho_max_s229 - rho_min_s229 (measured) vs sampling-explained (6.389 global).
ANOVA-style eta^2 of log10(census_rho) on group membership, and a leave-one-group-out check.

## Frozen verdict rule
kill_flat: if eta^2 < 0.30 AND every group's median census_rho is within 2x of the population median =>
BRANCH_COMPOSITION_FLAT => composition is not the coordinate; the >=10.4x residual stays unattributed and the
interval column ships as s232/s234 decided.
group_split: if eta^2 >= 0.30 and at least one pair of groups differs by >=3x in median =>
BRANCH_COMPOSITION_SPLITS => composition is a candidate coordinate (declared descriptive only; no law).
otherwise BRANCH_PARTIAL.
Both coded values (eta^2, every pairwise median ratio) must be printed by the rule; no silent thresholds.

## Controls / non-claims
K1: task count 17 and census_span 16.825 reproduced exactly from s229.
K2: classification reproducibility — the parse is deterministic; a second regex pass must agree 17/17 or the
disagreement is named (no threshold repair).
Non-claims: n=17, one arch, one flag config; rho is arithmetic error against an fp64 anchor; eta^2 on 17 rows is
descriptive, not inferential; stage count is syntactic, not a measured dispatch count.
