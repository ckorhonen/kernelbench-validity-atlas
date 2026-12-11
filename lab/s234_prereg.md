# s234 prereg — discordant-stratum FR/FA calibration map on the s229 dgrad cells
# Committed BEFORE lab/s234_discordant_map.py exists. Frozen; amendments recorded, never threshold-repaired.
#
# QUESTION (from reflection 66 / s233): the strict-gate (1e-4) false-reject/false-accept map was not
# estimable on s219b's 25-task stratum because 24/25 near-truth arms are bit-exact to the fp64 anchor
# (denominator 1). s233 named the s229 dgrad cells as a population where BOTH arms have nonzero
# fail-fractions. This leg estimates the map there and adjudicates each discordant task by the
# reference's own measured deviation, per the discordant-pair design.
#
# POPULATION: lab/results/s229_rows/*.json (204 committed rows, 17 tasks x 2 families x 6 seeds).
#   Each row already carries, against the fp64 anchor: rho_max (extremum ratio), frac_over (element
#   fraction over the 1e-4 predicate), exceeds_1e-4. The s229 run replaced ONLY the declared input
#   tensors; weights, flags and the compute instance were fixed, and the s229 summary records one
#   compute instance per task (engine_stable 17/17), so per-task family/seed is the only variation.
#   No GPU is run in this leg: all quantities are read from committed records.
#
# DEFECTS ALREADY KNOWN AND MUST BE HANDLED, NOT DISCOVERED:
#   (a) s229 declared saturation: L?/58 and L2/93 return rho exactly 0.0 and max_dev 0.0 on all 12 F4
#       cells (D12). These are instrument artifacts (clamp/LogSumExp saturation), and this leg EXCLUDES
#       the F4 cells of those two tasks from the discordance population, with the exclusion counted.
#   (b) s229's K2 (fp64 anchor repeat) is non-deterministic on composite dgrad tasks (D13). The leg
#       therefore uses rho_max/frac_over as recorded, without assuming anchor repeatability.
#   (c) The s229 rows do NOT carry the near-truth arm's own fail-fraction; the near-truth arm identity
#       is the tf32-off candidate of s219b/s231, which this leg joins by task name only (pid-level
#       join, family/seed not present there). If a task has no s219b/s231 near-truth row, it is
#       counted as "near-truth unmeasured" rather than imputed.
#
# DEFINITIONS (written before any arithmetic):
#   discordant task  := a task with at least one s229 cell that exceeds 1e-4 against the anchor AND
#                       a near-truth arm that does NOT exceed 1e-4 (i.e. the gate would reject a
#                       candidate that is closer to truth). This is the FR candidate set.
#   FR (false reject) := a discordant task whose reference deviation rho_max at that cell is > 5.0.
#                       (5.0 is the s219 median reference exceedance, predeclared from that record.)
#   gate-side reject := a discordant task whose reference rho_max at that cell is <= 5.0 (the gate's
#                       cutoff, not the reference, is what failed).
#   conv-only dominance := >= 90% of discordant tasks are conv/convT family (per the task names).
#
# KILL / VERDICT RULE (frozen):
#   If conv-only dominance holds (>=90%) => SCOPE_NOTE: the map collapses to a one-number statement
#   about conv reference exceedance and does not ship as a separate calibration artifact.
#   Else if FR share >= 0.80 => REFERENCE_SIDE: the gate's defect is reference-side, and the map
#   reduces to a reference-exceedance statement (smaller but honest).
#   Else if FR share <= 0.50 => GATE_SIDE: the cutoff itself is miscalibrated on this stratum and the
#   map is a real instrument-calibration result.
#   Else => MIXED, report both shares and the per-task adjudication, no single-number claim.
#
# CONTROLS (declared):
#   K1: recompute each task's exceed_rate from s229_rows and tie out to the s229 summary's exceed_rate
#       field (tolerance 1e-9 on the rate).
#   K2: recompute the census span from the s229 summary and confirm it equals 16.825 (the value the
#       paper carries).
#   K3: the count of discordant tasks with a zero near-truth fail-fraction must equal the count of
#       tasks where the near-truth arm is bit-exact to the anchor; any task where the near-truth arm
#       is NOT bit-exact and still does not exceed must be flagged as a genuine FR candidate.
#   K4: every excluded F4 saturation cell is listed by (level,pid) in the output.
#
# NON-CLAIMS: one arch (GB10), one flag config, one draw per cell, rho/frac are anchor-normalized
# diagnostics (not evaluator-exact statements); the 5.0 threshold is borrowed from s219's median, not
# calibrated here; family/seed variation is the s229 declared families only.
