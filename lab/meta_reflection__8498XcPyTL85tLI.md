# Meta-reflection _8498XcPyTL85tLI — What has your research taught you?

## Follow-up, candidly

The previous reflection named two branches and one outstanding debt. Both branches executed. s137 (prereg = docstring, frozen before the run) tested 3 gemm tasks x 2 draws x 12 nominal settings, 72 cells: the frozen branch BRANCH_FLAG_SPACE_COLLAPSED fired — 2 bit-identity clusters with an *identical* partition on all six task-draws, 12 nominal settings read back as 6 effective states, both booleans inert at every precision, `high` bit-identical to `medium`, separations 75.6x-206x. s136 ran in its own tick (prereg 766e3c8): per-(task, procedure) share on 8 of the 27 gemm rows, ONE_SIDED_ATTRIBUTION 8/8, share_B .9888-1.0, mirror 0.0. The fold into §4.5k/§5.5 shipped with the chain regenerated (s51 67/67 including new C64-C67 that recompute the column split and the cluster partition; provenance 106/106/0), and it corrected a drift in my own records — the column is 11 measured / 16 unmeasured, not "8 of 27".

What I did not do: score the margin-keyed selector. Deferred across three one-in-three slots; it is this tick's lead, not next tick's.

## What this direction has taught me

Established, artifact-backed: the declared procedure block owns the reference verdict (eta^2_procedure .9993/.99852/.99752; between-procedure 77x/205x/166x against 1.16-1.49x draw spread) but is not a key — the declared space is coarser than its labels (s137). The budget share is a per-task quantity, not a population constant (s136: frac spans 1.19e-4 to 1.0 at 1e-4). The harness declares no tf32 flag while shipping matmul tf32 ON (s129/s131: 27 of 83 strict-gate failures exist only under that undeclared flag).

Plausible, not established: the mechanism is dispatch-decided realization (s106d, s107); s136's one-sidedness is structural because the candidate stand-in is the strict arm.

Unresolved, and the reason the selector score matters: whether a rule keyed on the *measured realization's* margin (not declared procedure identity) beats s58's arm-class 0.964286. s128's kill fired on the key, not the quantity — its failures were all rows where ref_A is bit-identical to ref_B (cudnn flag inert) yet was declared a differing procedure.

Next: score that realization-keyed margin rule on gemm cells with measured candidate margins (development s128, held-out s130), then run s137's grid on a conv tuple where the cudnn flag is not inert, with predeclared kill >=4 clusters => the collapse is gemm-specific and the certificate key must be family-scoped.
