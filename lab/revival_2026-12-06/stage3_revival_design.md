# Stage 3 — Revival design (Deep Reflection session 2, completed 02:56:50Z 12-06)

Three candidates were compared on mechanism-extraction value, not convenience:

- **A. Construction grammar (error-field alignment).** Old positive: compile inherits passes by bit identity
  (s73, 25/52); s100 TREE_OWNS shows identity is set by the arithmetic tree, not the estimator. Scoped
  negatives: s77 (identity not necessary on reference-clean families), s98 (compile wins on time), s173
  (5-14% ladder spread). Mechanism: admission is governed by alpha = ||e_c||/||e_r|| and tail alignment rho;
  tree pins rho, engine pins rho ~ 0, accumulator width sets alpha. Open regime: the interior (faster, less
  accurate, aligned) and the relaxed gate. PRIMARY.
- **B. Pool behavioural content.** Old positive s83 (12 nominal arms -> 3-5 behavioural entries); scoped
  negative s60 strong form falsified (speed axis distinct). Mechanism: dispatch aliasing. Mostly shipped
  already; open regime (language-spanning pool) is a refinement, not a revival. SECONDARY.
- **C. Ratio-coordinate collapse.** Old positive s91 (u collapses across tuples at fixed gate, 1.017/1.051),
  s167 (regime coordinate transfers). Scoped negative: five recorded failures of continuous coordinates;
  BRANCH_GATE_ONLY. Mechanism: only dimensionless decision ratios collapse. Open regime: cross-gate
  composition + third family. Theory-heavy, gate-specific constant. TERTIARY, and its cheapest leg
  (cross-gate recomputation) folds into the gate-indexed count.

## Why A is primary
Only A's old positive was dismissed for a reason the extracted mechanism directly overturns (shared engine
class -> tree as construction), its falsifier is decisive and cheap (a more-accurate arm failing where the
reference fails), and its payoff is on the main task: which constructions are admissible, and at what cost.

## Law statement (as it will ship)
The gate is an elementwise inequality on |e_c - e_r|, so admission is a pair property. Two construction
properties govern it: alpha (accuracy ratio) and rho (tail alignment on the top-k |e_r| elements). Predictions:
alpha ~ 0 arms inherit the reference's verdict (pass iff the reference passes); rho ~ 1 arms pass by
construction; rho ~ 0, alpha ~ 1 arms add sqrt(2) to the reference's magnitude. Ordering claims are model-free;
absolute fractions carry the s166 tail factor (Gaussian bound under-predicts max by 1.74x/1.54x).

## Recorded weaknesses (from rounds 2 and 4)
1. Engine-class attribution for compile is circular until compile arms are profiled (s75 profiled references only).
2. The interior regime is unpopulated in my records: s101 arms were alpha << 1, s94 rho ~ 0, s100 rho ~ 1 but slower.
3. "Preserve the tree" is not directly expressible in Triton; the grammar must be stated as tile/chunk parameters.
4. A3's chunking may flip the engine class (the s101 confound); declare the scope if it does.
5. Draw variance: a verdict is a sample; predictions are over the draw ensemble.

## Behaviour plan carried into the plan
1. CPU positive-control reconstruction on committed rows (ordering must match before any GPU run).
2. s174 GPU leg: T1 conv/TF32 + T2 matmul, arms A0 reference / A1 compile / A2 fp64-rounded / A3 chunked
   interior, per-arm profiling, frozen alpha/tail-rho estimator, both predicates, relaxed-gate readout.
3. Gate-indexed refereeability count at 1e-4/1e-3/1e-2/1e-1 (CPU), reconciling Du et al.'s 2 with 55/200 and 0/200.
4. paper/ATLAS_A44.md construction grammar note with the measured cost column.
5. The scaling/spatial follow-up submission stays owed and separate.
