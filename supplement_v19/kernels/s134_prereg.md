# s134 prereg — procedure-keyed variance decomposition on two further gemm tuples (Moonshot M2 leg 1)

Frozen before any run. Runner: lab/s134_procedure_decomp.py. Analysis: lab/s134_analysis.py.
Tasks: L2/39 and L2/62 (both gemm rows in the 27-row strict-gate stratum measured by s129/s130).

Design: 8 draws per task under the s110 draw protocol (get_init_inputs -> get_inputs ->
Model(*init) -> cuda), three declared procedures (P_B = float32_matmul_precision 'high' with
cudnn tf32 on, i.e. the shipped procedure; P_A = 'highest', fp32 matmul; P_M = 'medium'),
one fp64 anchor per draw (whole-model or streamed), gates 1e-4 and 1e-2.

Primary endpoint: eta^2_procedure on log rho_ew at 1e-4, per task, 2000 draw-bootstrap resamples,
seed 0, 95% percentile CI.

Prediction (from s133's L1/14: eta^2 0.9993): eta^2 >= 0.90 on both tasks.

Kill: eta^2 < 0.10 on BOTH tasks => the declared procedure is not a coordinate for the gemm
family, the (task, procedure) anchor cache is not justified, and Route C is the floor.

Secondary: per-arm rho median/min/max, frac at 1e-4 and 1e-2, exceed-draw counts.
Controls: K0 cudnn-flag inertness (P_OFF vs P_A, draw 0, expect bit-identical on gemm);
K1 repeat bit-identical (P_B twice, draw 0); anchor self-check rel where the streamed path runs.

Declared non-claims: two tuples, one arch (GB10 sm_120), one process per draw; the draw term was
small on L1/14 and is not claimed small elsewhere (s122's 846x conv swing stands); P_M may
reproduce P_B to 4 decimals (mantissa not separated), which is an observation not a claim.

Tie-out: none binding against s129 cards (cards used seed 0 under the s107 protocol; the s110
draw is a different (weights, inputs) pair, s122d). Recorded, not used as a gate.
