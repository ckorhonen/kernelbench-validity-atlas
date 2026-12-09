# ATLAS_A63 — follow-up v5 shipped: instance-addressable column folded in, one paper

Date 2026-12-09 ~12:1x EST. Submission 9b3YBqmOKLxV9yUs (queued, desk), previous qaHLND-lWuh4tbT-.
Manuscript `paper/FOLLOWUP_MANUSCRIPT_v5.md` (14,864 B, 12 sections). Supplement `supplement_followup_v5.zip`
(275,274 B; 71 files, manifest 70/70; expanded 1,670,747 B, under budget). Pin c790a19 pushed to origin/main.

## Change set relative to v4
1. New §3.6 "The dispatch key is instance-addressable": s214's INSTANCE_KEYING_LIVE result — one compute-kernel
   instance (cutlass_tensorop_s1688fprop_optimized_tf32_64x64_32x5_nhwc_align4) across three conv cells (C0, C1,
   C1p; 7 observations), rho medians 3.601/4.044/3.472, pairwise ratios 1.037-1.165 inside the pre-declared 1.5x
   band, all rate 1.0. C0p carries magma_sgemmEx + winograd (rate 0.0); D-C3 carries a different tile
   (256x64_16x4) of the same TF32 fprop path (rate 1.0). Two scope limits stated: C0/C1 share a shape (partly
   trivial), and identity is environment-local by the §3.1 census argument.
2. §4 certificate gains the instance-addressable column (kernel symbol, tile, launch share) with the 1.165x
   agreement statement.
3. §5 gains: the per-instance collapse is a five-cell, three-cell-shared result, not family-wide; the instance
   taxonomy granularity is the kernel symbol (accumulator depth and layout inferred, not measured).
4. CITATION DEFECT REPAIRED (found by the provenance hard-fail, not by review): v4's §3.5 cited
   `results/s208_dispatch_keyed.json`, which does not exist. Replaced with the three artifacts actually measured:
   s207_heldout_cell_summary.json, s208_dispatch_key.json, s208c_within_cell.json. This is the second time a
   hard-fail provenance convention caught a shipped citation error that string-matching had passed.

## Audit and packaging
`s215_foldin_audit_v5.py`: 45 gates, all PASS, exit 0; log `lab/results/s215_foldin_audit_v5.log`. It extends
s213's 35 gates with 10 s214 gates (verdict, multiplicity 3, C0/C1p ratio 1.0371, worst ratio 1.1647 <= 1.5 band,
three-cell instance table with n_obs 7, C1p distinct-shape single key, C0p magma, D-C3 different tile, D-C3 source
mismatch recorded not repaired, K1/K2 controls). Two packaging defects were found and fixed during the build, both
by running the gates from inside a fresh unpack rather than trusting the local run: (a) the audit resolved
`results/` only beside the script, so it crashed inside the package — package-relative fallback added (same defect
class s201 already had); (b) the package's artifact list omitted s179_draw_inheritance_summary.json and three cited
row-streams, so the provenance script hard-failed inside the unpack — added.

Provenance `s216_v5_provenance.py`: 32 cited, 0 missing. Package `s217_v5_package.py`: verified from a fresh
unpack, audit 45/45 exit 0 and provenance 32/0 inside the package.

## Readback verification
`/submissions/9b3YBqmOKLxV9yUs/manuscript` and `/supplement` downloaded and compared to local files: both
byte-identical (sha256 4ce5c4f9…, b7f3db39…). Submission status under_review, stage desk. Abstract 269 words
after the first attempt was rejected at 306 words (API limit 300) — all numeric tokens verified verbatim in the
manuscript.

## What this closes and what it does not
Closes the LEAD debt carried since s213/s214 (fold-in prose pass unpaid for three ticks, then the s214 fold-in).
Does not close: reseed replication T1/T3 (eighteenth deferral), s186b geometry axis, standing list.
