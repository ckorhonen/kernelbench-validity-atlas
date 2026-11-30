# Stage 0 — wrap-up and reset (2026-11-30)

Active line: portable numerical-realization certificate on GB10 sm_120, rev 423217d.
Completed this period: s133/s134/s135 (procedure coordinate, cards v2), s136 (per-task share, ONE_SIDED_ATTRIBUTION),
s137 (gemm 12→2 realizations, precision-keyed), s139 (conv 12→2, cudnn-tf32-keyed, kill unfired), s138 (selector killed
formally, route C), s140 (fold + guard band: 83/191 reference-side exceedance at 1e-4, 108/191 decision power vs 189/191
at 1e-2).
Reusable artifacts: s129/s135 cards v2 (191 rows), s137/s139 grids, s140 guard band, s132 generated audit counts.
Scoped stop conditions: no new families; no selector work; the certificate is per-task measured, not a population band.
Lessons: declaration≠key; dominance labels are not classes; typed numbers drift unless generated from artifacts.
