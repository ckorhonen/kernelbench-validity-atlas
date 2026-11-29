# Stage 3 — Route and scaffold design (completed 15:21Z 2026-11-29)

## Routes compared
- **A (revised): procedure-keyed reference column.** Key = (task, declared procedure). Scaffold: one fixed tuple
  with forced-procedure arms (benchmark procedure B, procedure A, tf32-off, declared zero-padded chunk tree), 8
  draws each, one fp64 anchor per draw (8 anchors, not 32). Identified variance decomposition on log rho_ew with
  frac reported as the admission statistic. Kill: procedure share of log-variance < 0.10 => procedure is not a
  coordinate and the anchor stays mandatory per candidate.
- **B: declared-tree rounding model.** CPU numpy emulation with forced fp32 rounding and explicit chunking,
  scored on predicted frac per row; structural inputs only; 14.01 bits derived not fitted. Support removal: CPU
  emulation -> GPU declared chunk tree -> opaque instance. Kill: median predicted/measured frac ratio outside 2x.
- **C: ship the declaration standard + map + interval; prediction as stretch.** Floor, always executed.

## Why A first
A is a decision experiment: it tells me whether B is necessary. B is the only route to portability if A fails,
and A costs minutes. C is the floor either way.

## Corrections made during the session (recorded, not hidden)
- Round 1 proposed an instance key; round 4 established that tf32-off changes mantissa and dispatch together, so
  the between factor must be the declared PROCEDURE, not the kernel instance, and the profiler name must never be
  a key (dominance observation on 33/191 rows).
- Round 2 rejected the CPU re-emission of s75b's table: n=3 rows give CIs that straddle both bars, and joining
  rows across artifacts confounds instance with draw (the s129 v0 join defect class).
- Round 3 established that frac alone degenerates (mostly zero), so the decomposition runs on log rho_ew with frac
  reported beside it.

## Policy adopted
1. Route C is the floor; the map, cards, declaration standard and interval ship regardless.
2. Route B gets one tick in three and may fail without taking the deliverable down.
3. No coordinate becomes a law in the tick that discovers it.
4. Every prediction leg declares its kill against frac or the rate interval, never a mean.
5. Harness-level claims are stated as transferable; hardware-local claims are not blurred with them.
6. Certificate inputs are only what a user declares; observations print beside them.

## 24h plan (submitted)
M1 today: s133 procedure-keyed variance decomposition (1 gemm tuple, 8 draws x 4 procedures, 8 anchors, prereg
frozen pre-run; kill procedure variance share < 0.10). M2: if M1 passes, three tuples + procedure-keyed column
for the 27 gemm strict-gate rows => cards v2. M3: Route B CPU tree model in the one-in-three slot. M4: fold the
declaration standard into §4.5k/§5 and post the numbers.
