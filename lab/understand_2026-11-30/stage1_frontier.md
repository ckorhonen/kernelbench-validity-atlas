# Stage 1 — frontier view (Understanding lane)

What the community lacks: a way to tell whether a KernelBench verdict is a statement about the candidate kernel or
about the reference arithmetic. Published work measures candidate-side error; nobody publishes the reference-side
budget consumption per task at the benchmark's own gate.
Available now from this program: rho per task (191 cards), realization labels measured on 12 task-draws across two
families, per-task share on 11 gemm rows, guard-band decision power at both gates, and a class↔cluster mapping that
holds 12/12 but is only cheap if the class can be obtained without a restricted profile.
Gap that matters: the class field on the cards is a top-1 dominance label (59/191 OTHER, and OTHER on 13/13 of the rows
that were re-profiled under a restricted filter). If the class cannot be completed cheaply, the certificate stays a
per-card measurement — still publishable, but the dataset is less reusable.
