# ATLAS A37 — the extremum grows with N faster than the exchangeable functional predicts (s165/s165b)

**Question.** s164 routed the fraction movement to within-bin exceedance rate at large |R64| and killed E2.
That leaves the branch the strategic reflection xC5kWF9PQKlEx1uX named as load-bearing: is the extremum an
exchangeable extreme-value event (max/sigma ~ sqrt(2 ln N) with N_eff ~ N, so a quantile bound ships) or an
accumulation/patch-structure event (N_eff << N, so the operation's accumulation structure is the coordinate)?
My own round-4 objection was that N_eff is weakly identifiable — a 100x error moves the functional only ~1.4x
— so the decisive form tests the functional's shape across N, not its point value.

**Measurement.** s165, prereg in the docstring committed at 6c4fd52 before the artifact. Committed rows only:
the 8 cells / 116 draws of s160, no GPU leg, no new measurement. Per cell: median and draw-CV of
max|C-R64|/sigma_meas, N, family, sigma, frac, anchor self-check.

**Verdict: MIXED (S3), and the reason is substantive rather than a coding artifact.**

- **Within-family movement exceeds the Gaussian functional.** Measured implied movement in max/sigma across
  each family's N span versus what sqrt(2 ln N) predicts over the same span: conv 1.82x vs 1.08x over a 13.3x
  span; gemm 2.63x vs 1.52x over an 8192x span; conv_transpose 3.01x vs 1.64x over a 424,175x span (after the
  L2/93 exclusion below). Every family rises faster than the exchangeable functional predicts, so the
  exchangeable branch's first clause fails everywhere.
- **The second clause fails too.** The frozen rule required family residual spread < 1.3x for EXCHANGEABLE;
  measured within-family spreads are 1.82x (conv), 2.63x (gemm) and 3.01x (convT), so family separates cells
  that N does not. Neither EXCHANGEABLE nor PATCH_STRUCTURED fires; the tuple ships as a measured per-task
  table with the mechanism open, which is the branch my plan pre-declared as the fallback.
- **s165b sensitivity, declared post-hoc.** L2/93 has rms|C|/rms|X| = 6.8e-5 — the cancellation cell s160
  already flagged as having a structurally invalid u*rms|C| denominator — and its max/sigma is 2324 against
  2.9-12.2 everywhere else, so it drove the convT spread to 801x. Recomputing the frozen rule with the
  measured-criterion exclusion (rms|C|/rms|X| < 1e-3) leaves the verdict at MIXED and only shrinks convT's
  spread to 3.01x. The exclusion is recorded with both numbers, not substituted.
- **The re-check that mattered.** My plan's change-course trigger was "if max/sigma is not draw-stable on the
  added cells, the extremum-is-stable framing is wrong." On the 7 cells that survive the denominator check,
  draw-CV of max/sigma is 0.095 median and 0.235 maximum. The extremum IS the draw-stable object; s164's
  reading holds, and L2/93's 0.58 is the one cell whose ratio is arithmetically meaningless.

**What this changes.** The scale column keeps its status as the transferable quantity and the extremum keeps
its status as the stable extreme, but the "how does the extremum scale with tensor size" question is not
answered by an extreme-value law at this population size: three families, two or three cells each, with N
confounded against shape. The honest deliverable is the tuple — (family, depth, N, measured scale,
draw-stable max/sigma, declared flag status, gate) — populated per task, with the cross-cell law marked open
and one named successor test: a within-family N sweep at fixed shape (same kernel, varied batch) rather than
across shapes, which is the only design that separates N from depth.

**Limits.** 8 cells (7 after the denominator exclusion), one seed family, sm_120, rev 423217d,
harness-default reference, max/sigma as a kurtosis proxy rather than a tail index, N_eff deliberately not
estimated, chunked fp64 anchor as an approximation (self-check 0.0 on 7 cells, 3.07e-4 on L2/100 which is
anchor-limited for chain claims). Within-family "N" varies by changing the task shape, so N and depth are
partially confounded — the declared reason a within-family N sweep is the successor test.
