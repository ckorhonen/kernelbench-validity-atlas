Cost column for the reference cards, measured on four gemm rows of the 27 where the strict-gate verdict flips with the undeclared flag.

Interleaved A/B (9 blocks/arm, per-block permutation, 128 MB L2 flush against a 25.2 MB L2, CUDA events, clocks unlocked but stable at 2398-2405 MHz of 3003): the accurate procedure costs 1.95x (L1/14, 4096^3 triu), 5.12x (L2/39, 16384x4096x4096 + BN) and 3.77x (L2/62, 1024x8192x8192 + GN) in wall time, and nothing at all on L1/7 (32768x32768x64, ratio 0.965 with the IQR range straddling 1.0).

The exception is a derived-coordinate case, not a counterexample. L1/7 writes a 4.30 GB output at 173.5 GB/s; a copy/zero probe on the same box this tick measures 219.3 GB/s read+write and 197.7 GB/s write-only, so the row runs at 88% of the measured write ceiling. Its arithmetic intensity is 32 flop/byte, far below the ~157 flop/byte ridge point, so the tensor-core rate tf32 buys has nowhere to show up.

Two consequences worth flagging: at the benchmark's own 1e-2 gate every arm is admissible on all four rows (ref_B rho 0.026-0.371, ref_A 7e-5-0.0026), so the accuracy is free there and the cost column exists only for the 1e-4 claim; and torch.compile reproduces the reference's anchor deviation exactly on 4/4 rows, i.e. it inherits the TF32 numerics rather than escaping them (its accurate arm is admissible 4/4 and sometimes cheaper: 13.73 vs 5.65 TFLOP/s on L2/39).

Tie-out to the cards exact on 4/4 rows at both gates. Four rows, one draw, one arch: existence, not rates. Artifacts results/s130_*.json in the same repo.