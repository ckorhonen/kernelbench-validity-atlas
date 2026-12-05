# s169 verdict-stability column (measured from committed rows, no new measurement)

Population: 23 tasks x 16 declared draws at gate 1e-4 under the shipped procedure (protocol s110: get_init_inputs -> get_inputs -> Model(*init) -> inputs.cuda(), seed 0, draw axis task_instance_seed).

| task | op | k_fail/16 | minority | rho med [min..max] | n_over RATE/EXTREMUM/NONE | measured | predicted |
|---|---|---|---|---|---|---|---|
| 1/1 | elementwise | 0/16 | 0.000 | 0.562 [0.550..0.583] | 0/0/16 | STABLE_PASS | STABLE PASS |
| 1/3 | elementwise | 0/16 | 0.000 | 0.686 [0.653..0.731] | 0/0/16 | STABLE_PASS | STABLE PASS |
| 1/8 | gemm | 0/16 | 0.000 | 0.569 [0.546..0.594] | 0/0/16 | STABLE_PASS | STABLE PASS |
| 1/10 | elementwise | 0/16 | 0.000 | 0.534 [0.504..0.576] | 0/0/16 | STABLE_PASS | STABLE PASS |
| 1/11 | elementwise | 16/16 | 0.000 | 1.341 [1.259..1.437] | 16/0/0 | STABLE_FAIL | STABLE FAIL |
| 1/13 | gemm | 0/16 | 0.000 | 0.551 [0.536..0.575] | 0/0/16 | STABLE_PASS | STABLE PASS |
| 1/17 | gemm | 0/16 | 0.000 | 0.755 [0.735..0.791] | 0/0/16 | STABLE_PASS | STABLE PASS |
| 1/81 | conv_transpose | 16/16 | 0.000 | 1.302 [1.225..1.470] | 16/0/0 | STABLE_FAIL | STABLE FAIL |
| 2/10 | conv_transpose | 16/16 | 0.000 | 1.391 [1.073..1.992] | 16/0/0 | STABLE_FAIL | STABLE FAIL |
| 2/15 | conv_transpose | 16/16 | 0.000 | 1.675 [1.500..2.028] | 16/0/0 | STABLE_FAIL | STABLE FAIL |
| 2/25 | conv | 16/16 | 0.000 | 1.725 [1.246..2.201] | 13/3/0 | STABLE_FAIL | STABLE FAIL |
| 2/26 | conv_transpose | 16/16 | 0.000 | 1.629 [1.520..1.867] | 16/0/0 | STABLE_FAIL | STABLE FAIL |
| 2/35 | conv | 16/16 | 0.000 | 1.880 [1.635..2.333] | 16/0/0 | STABLE_FAIL | STABLE FAIL |
| 2/48 | conv | 11/16 | 0.312 | 1.134 [0.669..2.971] | 6/5/5 | UNSTABLE | UNSTABLE |
| 2/53 | gemm | 16/16 | 0.000 | 1.508 [1.378..1.696] | 16/0/0 | STABLE_FAIL | STABLE FAIL |
| 2/55 | gemm | 0/16 | 0.000 | 0.747 [0.701..0.795] | 0/0/16 | STABLE_PASS | STABLE PASS |
| 2/68 | gemm | 16/16 | 0.000 | 1.795 [1.663..2.059] | 16/0/0 | STABLE_FAIL | STABLE FAIL |
| 2/77 | conv_transpose | 15/16 | 0.062 | 1.218 [0.958..1.648] | 1/14/1 | UNSTABLE | UNSTABLE |
| 2/81 | gemm | 16/16 | 0.000 | 1.484 [1.422..1.653] | 16/0/0 | STABLE_FAIL | STABLE FAIL |
| 2/93 | conv_transpose | 7/16 | 0.438 | 0.982 [0.608..1.542] | 0/7/9 | UNSTABLE | UNSTABLE |
| 2/95 | gemm | 16/16 | 0.000 | 1.980 [1.846..2.294] | 16/0/0 | STABLE_FAIL | STABLE FAIL |
| 2/98 | gemm | 1/16 | 0.062 | 0.834 [0.652..1.022] | 0/1/15 | UNSTABLE | STABLE PASS |
| 2/100 | conv_transpose | 3/16 | 0.188 | 0.969 [0.929..1.103] | 0/3/13 | UNSTABLE | UNSTABLE |

Frozen scoring: P1 4/5 recall, P2 0 false positives, P3 18/18 direction => **BAND_RULE_SUPPORTED**.

Pooled fail rate by draw class: RATE 1.0 (n=180), EXTREMUM 1.0 (n=33), NONE 0.0 (n=155).
