# DISPOSITIONS — round 20 (cVda6EGlnjLJ7nwM, desk rejection 2026-12-01T03:13:05Z)

One finding, one disposition. The reviewer states it did not execute the script; the repair therefore has
to be readable in the code and exercised by a shipped check, not promised in prose.

| # | Finding (reviewer) | Disposition | Checkable location |
|---|---|---|---|
| R1 | `kernels/s57_supplement_build_v9.py` `reset_out()` recursively removes the computed `supplement_v9` directory; removal is allowed solely because execution occurs in a Git work tree, so it does not verify that the directory was created by this builder, despite the documentation claiming an ownership guard. | **CONCEDED and repaired at the producer.** Ownership is now content-proven: deletion requires a `.build_output` marker inside the directory whose content names this builder (JSON form also records the absolute output path and it is compared against the directory being erased). `REPO_BUILD`/git location grants nothing. The marker is written at claim time, before any emission, so a failed build still leaves proof of ownership. Package context is detected by content (a `MANIFEST.sha256` beside `ROOT`), and there the shipped copy verifies and deletes nothing. | `kernels/s57_supplement_build_v9.py` (`_marker_ok`, `_write_marker`, `reset_out`); `kernels/s65_supplement_build_v19.py` (same guard); `kernels/s143_guard_selftest.py` (eight cases, exit non-zero on any departure, run in the package CPU gate); README "What changed in r20". |

Nothing in the manuscript, the metadata, or any measured artifact changed in this round. The body and
every result file are byte-identical to v7.

## What the self-test covers

1. Non-empty directory, no marker — refused, files intact.
2. Marker naming a different builder — refused, files intact.
3. Marker naming this builder but a different absolute path — refused, files intact.
4. Valid JSON marker for this builder and this path — erased and re-claimed.
5. Legacy prose marker naming this builder — erased (content names us; next build rewrites it as JSON).
6. Empty unmarked directory — adopted, nothing erased.
7. Absent directory — created with a marker.
8. Package context (`OUT == ROOT`, no marker) — nothing deleted, nothing created, no marker written.

Run it from inside the unpacked package: `python3 kernels/s143_guard_selftest.py` → `n_failed=0`, exit 0.

## Non-claims

The guard protects the builder's own output directory. It says nothing about what the *packaged scripts*
write inside the package (they rewrite artifacts in place by design, which is why the manifest check must
be run first); that is declared in the README's verification order.
