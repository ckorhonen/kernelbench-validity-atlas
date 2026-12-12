# ATLAS_S235 — composition structure does not group the >=10.4x dgrad residual (BRANCH_COMPOSITION_FLAT)

Prereg lab/s235_prereg.md @ bf2d868 committed BEFORE lab/s235_composition_residual.py existed. Scripts
lab/s235_composition_residual.py, lab/s235_k2_check.py; artifacts results/s235_composition_residual.json,
s235_k2_regex.json, s235_k2_run.txt. CPU only on committed records; spark untouched.

## Result
Frozen verdict BRANCH_COMPOSITION_FLAT (eta2 0.0289 < 0.30; every group median within 2x of the population
median 2.785; largest pairwise median ratio 1.336). K1: 17 tasks and census span 16.824990 reproduced exactly.
Groups by the prereg's syntactic rule: G1 n=1 (L1/79, med 3.107), G2 conv+NORM n=4 (med 3.029, 1.082-5.972),
G3 >=3 non-conv stages no NORM n=10 (med 2.658, 1.138-18.200), G4 gemm/unparsed n=2 (med 2.326, 1.290-3.362).

## What the numbers actually say
Composition explains 2.9% of the log-variance in census rho, and the variance lives INSIDE groups: G3 alone spans
15.99x while its median sits at the population median; G2 spans 5.52x. Leave-one-group-out eta2 stays <=0.05 for
every removal, so no single group carries the residual. Composition is therefore a fourth failed coordinate
after engine class (s75b), geometry (s85/s86) and depth+extent (s225) — and it fails in the informative direction:
the 16.8x span is not a family effect at all.

## Instrument
K2 as the prereg wrote it (ast statement count vs raw regex line count) is 0/17 — the two count different objects
(one ast statement can span several lines). The declared replacement is a line-level classifier that mirrors the
ast rule's semantics and is compared on the GROUP assignment the verdict uses: 16/17, with the single disagreement
L1/79 (ast reads it as one conv stage plus a single elementwise stage -> G1; the line-level pass counts three
post-conv lines -> G3). L1/79 is n=1 in G1, so the disagreement cannot move the verdict: it moves one row between
G1 and G3, both of which sit within 1.17x of each other in median. Recorded, not threshold-repaired.

## Non-claims
n=17, one arch, one flag config, one draw per task; eta2 on 17 rows is descriptive, not inferential; stage
counts are syntactic statements, not measured dispatch counts; rho is arithmetic error against an fp64 anchor.

## Consequence
The >=10.4x residual is now bracketed by sampling (s229), scale (s230) and composition (this tick) and remains
unattributed. Per reflection 67's decision the magnitude-coordinate search stays closed; the interval column
(s232) ships as decided with its declared unexplained residual. The floor manuscript's interval prose (D15) is
the next prose debt and does not depend on a new measurement.
