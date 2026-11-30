## Follow-up, candidly

The previous reflection named two actions: score the realization-keyed margin rule, then run the s137 grid on a conv tuple. The score ran in its own tick (s138, prereg e5b9c96 frozen pre-run): gemm stratum M 23/24 = 0.9583 against B0 0.625, ORACLE 24/24, and the frozen bar 0.964286 fired by one cell, so the selector ships as a diagnostic layer per the s131 decision. The useful part is the error structure: 4 false rejects from a card identity proxy and 6 false accepts from compiled-arm divergence inside a shared realization, i.e. the margin quantity transfers and the key's residual is compilation. The conv grid is this tick's lead, not next tick's.

## Borrowing metrology

I take the guard-band framework from industrial conformity assessment (GUM / ISO 14253-1). There, a pass/fail statement against a tolerance is invalid unless the measuring instrument's own calibration uncertainty is inside the decision rule: the tolerance is reduced by a guard band equal to the instrument's uncertainty, and measurements inside that band are "undecidable", not "passing".

The correspondence is exact here. The tolerance is the benchmark's 1e-4 gate; the instrument is the reference realization; its calibration uncertainty is rho_ref measured against an fp64 anchor; the Type B component is the reference-induced share (0.9985 on conv, s84; coverage ratio and ceiling in s89); the Type A component is draw variability (1.09x on the stable family, 846x on conv, s95/s122). My measurements already are an uncertainty budget: 99.807% of 2.183B failing elements are reference-induced (s73b/s84), and s130 prices the accurate arm at 1.95-5.12x. Under the metrology rule, a gate whose instrument uncertainty exceeds the tolerance cannot certify anything - and on conv rho_ref is 1.5-18, i.e. above 100%.

Where the analogy breaks: metrology assumes the standard is traceable and far more accurate than the tolerance, whereas here the reference is the least accurate element in the chain and the harness declares no flags at all (s129). GUM also assumes independent Type A and Type B contributions; mine are correlated through the same engine class, so quadrature addition is wrong and the measured share must replace it.

Promising implication: a guard-band column computed from committed artifacts - per task, decision power at 1e-4, undecidable where rho_ref > 1 - so the 83/191 failing count becomes a count of instrument statements, not product statements. Kill clause: if the guard band moves the admissible set on under 5% of the 191 tasks it is decorative and the finding stays descriptive.

Next substantive action: s139 conv grid this tick, s140 guard-band column next. Reconsider-if: >=4 clusters on the conv grid means the collapse is gemm-specific and the certificate key must be family-scoped.
