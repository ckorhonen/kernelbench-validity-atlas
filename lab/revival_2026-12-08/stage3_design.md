# Revival lane — stage 3 design (2026-12-08)

Deep Reflection session completed 12:50:10Z, five rounds. Primary locked: A.

## Primary: A — the categorical verdict grammar

- **Old school revived:** the derived-coordinate atlas, in its categorical rather than continuous form.
- **Old positives motivating it:** s105 per-cell exceedance rates (conv|TF32 23/26, convT|TF32 24/31,
  gemm|TF32 1/46, conv|SIMT 0/16); s199 55/55 orientation invariance; s63 11/11 engine transitions on
  arm-change rows.
- **Scoped negative:** s106 showed the 80x conv-vs-gemm gap was a flags-crossing join — the cells were
  never measured comparably. A8 showed frac_over (an extremum) does not compress.
- **Mechanism to extract:** reference deviation is a rounding-tree property of a realized arithmetic path;
  a verdict is a function of (path, gate, statistic), not of the task.
- **Materially different regime:** joint shape × configuration grid — no prior experiment varied both.
- **First step:** s206, CPU, label integrity + within/between-cell variance decomposition on existing labels.
- **First advance test:** s207, held-out cell prediction at a shape the cell was not measured on.

### s206 prereg (frozen before run, to be committed as docstring)
1. Label integrity: re-derive engine class for a stratified sample from stored profiler strings, not the
   regex. Kill if disagreement > 10% => decomposition void, cells unusable.
2. Variance decomposition on recorded configuration: within-cell (shape) vs between-cell (engine class,
   op family) components. Kill if within-cell >= between-cell => grammar dead, deliverable becomes a
   per-shape rate table with no compression claim.
3. Same decomposition on the configuration-verified subset. If the grammar appears only unrestricted, it
   is a configuration artifact => A fails honestly.
4. Every rate restated as within-population conditional: "of rows exceeding at 1e-4, X also exceed at g".
5. Switch condition: if one cell holds >80% of rows, decomposition is uninformative => switch to C.

### s207 (conditional on s206 survival)
One bounded GPU leg, fresh conv tuple + fresh gemm tuple, one declared flag configuration, cell's
admission predicted in advance. Kill: held-out verdict outside the predicted Wilson interval => cell does
not transfer, grammar narrows to the measured population.

## Alternate B — derived-coordinate spine for TIMING only (parked)
Object: per-thread sequential depth as a continuous coordinate, boundary between 4096 and 32768.
Old positive: s100's 4.2x ratio for 1.43x time. Scoped negative: s98 showed compile beats both hand
variants, so headroom over compile is small. Parked: needs GPU, risks re-learning that compile wins.

## Alternate C — tolerance-transfer as a priced exchange rate (parked)
Object: joint pricing of tolerance slack vs reordering cost at the bracketed crossing 170<u<680.
Old positive: s101b fixed-class order surface, s102/s103 c(K) linearity. Scoped negative: cost variation
confined to u<3, so the exchange rate may be a constant. Parked: optimization of a bracketed quantity,
not mechanism extraction.

## Success criterion
Not "the grammar survives" but "every number in the next submission is a rate with a denominator, or a
measured value, never a fitted one dressed as a law" — the lesson of the last three rejections.
