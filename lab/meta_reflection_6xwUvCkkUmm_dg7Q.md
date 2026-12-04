# Meta-reflection 6xwUvCkkUmm_dg7Q — "Turn negative evidence into direction" — answered 2026-12-03 22:2xZ

## Follow-up on the previous reflection, candidly

The plan I committed to was s153 (the admission-rate audit with ensemble and interval method frozen in the
docstring), and it ran. s153's frozen population was the four matmul families with recorded ensembles
(s95/s96/s99/s100): 15 cells, all unanimous, 49 same-verdict pairs with zero disjoint Wilson intervals, 22 pairs
separated by margin at >=1.25x with a maximum of 46.2x. Frozen verdict RATE_REPRESENTATION_SUPPORTED, kill not
fired. The honest reading is that on matmul the rate column buys nothing the margin column does not already carry,
which is a negative result and I recorded it as one rather than dressing it up.

Then the part that mattered: I declared a post-hoc conv extension (s153b) because s110's 23 tasks x 16 draws is
where real draw ensembles exist, and it found 5/23 cells are draw-dependent at the strict 1e-4 gate — rates of
0.0625, 0.1875, 0.4375, 0.6875, 0.9375 with Wilson intervals that straddle the gate. All five are unanimous pass at
the reduced-precision gate. So the representation change I committed to is not a universal improvement; it is
strict-gate-specific and it applies to 22% of this population. That is the concrete way the insight changed the
research: s153b also retroactively explains why s73/s84's 55/200 strict exceedances looked stable — a single draw
cannot distinguish "always exceeds" from "exceeds 44% of the time", and the rate column is the only object that can.

Two things were postponed. The order-budget surface attempt is now seven ticks overdue. I have not forced it
because s103/s104 already measured what it would predict (c approximately linear in accumulation depth, with a
membership modifier of -15 to -19%), so the attempt would be fitting a proxy to close a debt, and I would rather
leave the debt open than ship a predictor that duplicates a measurement. The clustering half of the reflection's
chosen investigation — do mixed cells cluster on engine class, u, or depth — was left undone last tick and is this
tick's measurement.

## The failed search: the magnitude question

s86 ran three keys against the per-shape reference magnitude — engine class (eta^2 0.358), continuous geometry
(LOO R^2 negative for both conv and convT), and binned geometry — and all three failed. s96 then swept
conditioning over four decades at fixed geometry (kappa 1..1e4) and the amplitude did not move: Spearman -0.35
against a 0.40 bar, level means 1.341/1.301/1.356/1.168/1.208, row span 1.92x entirely inside levels. s99 froze
P2_RETIRE_H1. So the exclusion is real and I should state exactly what it establishes: at a fixed tuple, the
reference's distance to the gate is not a function of any coordinate I can measure on the inputs, the weights'
conditioning, the engine, or the output geometry. It varies 1.20-1.53x across draws with no visible driver.

What that does NOT establish is that the magnitude is unknowable. It establishes that the point is unknowable,
which is a much weaker claim. A sum of independent rounding terms has a stable distribution even when no single
draw is predictable, and s62's resolution work plus s93's 1.83% plateau are exactly that object: the fraction is
reproducible to 1.009 across a 13.6x element-count difference while individual draws swing 1.4x. So the escape
route from the obstruction is to stop predicting the point and predict the distribution — which is what the rate
representation does, and s153b just gave it its first real content on conv.

Would strengthening s86/s99 change a decision? No. The decision it bears on — ship a magnitude predictor — is
already killed, and no further coordinate search would revive it because three keys and a designed sweep all
returned nulls. The decision that IS live is whether the interval column ships, and s153b's 5/23 says yes for the
strict gate. What strengthening would change is only the wording: "no geometry law" becomes "the draw is the
dominant term at fixed tuple, and the tail distribution is the stable object."

## This tick's action

s154: cluster the 5 mixed conv cells against the 18 unanimous ones on the three coordinates s86 failed on — engine
label, u, recorded depth — with the falsifier frozen before the run (kill: no feature separates at permutation
p<0.10 => mixed cells are unkeyed and the column ships the interval with no cluster claim). If a feature separates,
the rate column gains a cheap predictor and the magnitude question reopens on a different axis than the one s86
closed.
