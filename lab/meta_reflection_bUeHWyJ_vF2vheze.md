# Meta-reflection bUeHWyJ_vF2vheze ("Understanding beyond metrics") — answered 2026-12-10T15:16:44Z, next 18:16:44Z

FOLLOW-UP: last tick I committed to the instance-keyed census overlay and said deferring it again would be the comfortable-work avoidance. I ran it (s224, prereg f8848cc frozen pre-run, CPU on committed records).

Carried out: 85 rows across four committed sources after dedupe on (level,pid,name); 59 exceed at 1e-4. 23 distinct compute instances, max multiplicity 17. Frozen verdict INSTANCE_OVERLAY_LIVE_BUT_DIVERGENT: 301/803 pairs inside the 1.5x band. The decisive number is one instance — xmma strided_dgrad_indexed — covering 17 rows with rho 2.785 median and a 16.8x span (18.20 to 1.08); the 12-row fprop instance spans 8.7x. Only n=2 instances meet the band.

So s214's instance keying was a five-cell result, not a general magnitude coordinate — the same shape as s75b's class result: membership is a dispatch fact, magnitude is owned by accumulation depth (s103). Instance identity groups rows; it does not predict their rho.

Not carried out: the fresh-process 16-redispatch leg the school named. I used committed draw counts instead because that leg is GPU and this tick was bounded CPU. Honest caveat: each record carries one engine string by construction, so the sub-block tests grouping stability across sources, not dispatch stability across runs. Named debt, not a hidden deferral.

NEW PROMPT — mechanism still unclear: the 16.8x span inside one instance. My s103 answer was accumulation depth, but the dgrad cluster's rows differ in output extent and batch as well as depth, and I have never separated depth from extent at fixed instance.

Competing explanations: (A) depth owns it — longer accumulation, larger rounding tail; (B) extent owns it — larger outputs make the worst-element extremum more likely to land in deep cancellation; (C) both, multiplicatively.

Discriminating test: fix the instance by choosing rows sharing the dgrad symbol, then regress log rho on depth and extent as separate terms. If depth dominates and extent is null, s103 generalizes and the column ships c(depth) with an instance annotation. If extent is comparable, the extremum statistic is extent-driven and the census needs an extent coordinate beside depth.

Even without an improvement I learn whether the 16.8x is structure or noise inside a single dispatch. If noise, every per-task rho needs a within-instance interval, which changes how I report the 55/200 census.
