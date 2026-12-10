# ATLAS_S224 — instance-keyed census overlay on the 55-row strict-exceed population

Prereg: `lab/s224_instance_overlay.py` docstring, commit f8848cc, frozen before computation.
Artifacts: `lab/results/s224_instance_overlay.json`, `s224_instance_overlay_rows.csv`. CPU only; no new
measurement; engine labels are the stored ones from s183b/s184/s191/s193.

## What was asked

Reflection 63's opposing school says the reference is not a well-defined object and the per-shape atlas
may be measuring dispatch noise. Reflection dF9Op07clrNlrZPy's decision was an instance-keyed census
overlay with the join named. s214 showed instance keying live on five mechanism cells (three cells on one
cutlass TF32 fprop instance, ratios 1.037-1.165). This leg asks whether that survives on the 55-row
strict-exceed population.

## Measured

Population: 87 loaded rows from four committed sources (s193 20, s183b 51, s184 4, s191 10); 85 after
dedupe on (level,pid,name) — 2 drops, both s183b/s184 level-2 twins of pid 74/79, recorded not silent.
59 of 85 rows exceed at 1e-4. 16 rows carry no conv/gemm-class compute symbol (elementwise/pooling
references) and are excluded by the declared positive filter, not by the kill clause (kill at >25%; 18.8%
measured).

23 distinct compute instances. Max multiplicity 17 rows. **Frozen verdict: INSTANCE_OVERLAY_LIVE_BUT_DIVERGENT.**
801 of 803 pairs fail the 1.5x band (301/803 in band, 37.5%).

The decisive instance: `xmma__5x_cudnn::implicit_gemm::strided_dgrad_indexed` covers 17 rows with rho
2.785 median and a **16.8x span (18.20 down to 1.08)** — one dispatch instance, sixteen-fold magnitude
spread across ConvTranspose2d/3d tasks. The largest fprop instance (12 rows) spans 8.7x. Only the small
n=2 instances meet the band (two of them at 1.00 in-band).

## Reading

s214's instance keying was a five-cell result, and it does not generalize as a magnitude coordinate: on
this population the instance explains grouping, not magnitude. This is the same shape of conclusion as
s75b (class membership is a dispatch fact, not a magnitude coordinate), now at instance granularity and
on the census population rather than the mechanism cells. It does not falsify s214 — that leg's three
cells are still the tight case — but it bounds it: instance identity is necessary for a magnitude
statement only when the rows inside it are also close in accumulation depth, which s103 already showed
is what owns the magnitude.

## Non-claims

Symbol-string granularity (env-local per s183); committed-record reanalysis; no fresh-process redispatch
here — that 16-redispatch leg remains a GPU debt. s183b rows carry no level/name, so their join is pid-only
and marked "?" in the row file.
