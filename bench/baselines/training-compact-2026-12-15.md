# Training only the data's element rows (15 December 2026, #801)

`python -m bench.training_compact ~/models/omat-0-medium.tmace` with `TrainableProgram(program)` (dense) against
`TrainableProgram(program, elements=<the structure's elements>)` (compact) on MACE-OMAT-0 medium (89 elements, exact
radial MLP). One NVIDIA B200 (`--device cuda --dtype float32|float64 --repeats 12`, PyTorch 2.9.1) and a Xeon
Platinum 8568Y+ with 4 and 12 threads (`--device cpu --threads 4|12 --repeats 8`, PyTorch 2.8.0), Baskerville
`ncr-gpu10` (batch job 1014875). Each step: energies and forces with `create_graph=True`, energy + force MSE against
seeded targets, `backward()`, fused Adam at lr 1e-6. Raw rows: [`training-compact-2026-12-15.json`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/training-compact-2026-12-15.json).

Bytes are counted apart: trainable parameters, the executor's cached constants (a converted copy of every program
tensor on the device, kept between steps), gradients and Adam's state (both moments and the step) after the timed
steps. "Export difference" is the largest difference between the two modules' exported programs after the same
16 (B200) or 12 (CPU) steps.

| hardware | case | atoms | parameters | parameters MiB | constants MiB | gradients MiB | Adam state MiB | step ms | peak step MiB | export difference |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B200 fp32 | ethanol | 9 | 9,063,204 → 752,164 | 34.6 → 2.9 | 103.9 → 8.7 | 34.6 → 2.9 | 69.1 → 5.7 | 34.8 → 34.8 | 119 → 127 | 4e-07 |
| B200 fp32 | srtio3-5 | 5 | 9,063,204 → 752,164 | 34.6 → 2.9 | 103.9 → 8.7 | 34.6 → 2.9 | 69.1 → 5.7 | 35.2 → 35.3 | 170 → 176 | 5e-06 |
| B200 fp32 | srtio3-135 | 135 | 9,063,204 → 752,164 | 34.6 → 2.9 | 103.9 → 8.7 | 34.6 → 2.9 | 69.1 → 5.7 | 38.4 → 38.3 | 4458 → 4465 | 3e-06 |
| B200 fp64 | ethanol | 9 | 9,063,204 → 752,164 | 69.1 → 5.7 | 69.3 → 5.9 | 69.1 → 5.7 | 138.3 → 11.5 | 35.4 → 35.5 | 236 → 249 | 2e-14 |
| B200 fp64 | srtio3-5 | 5 | 9,063,204 → 752,164 | 69.1 → 5.7 | 69.3 → 5.9 | 69.1 → 5.7 | 138.3 → 11.5 | 34.8 → 34.5 | 344 → 351 | 2e-14 |
| B200 fp64 | srtio3-135 | 135 | 9,063,204 → 752,164 | 69.1 → 5.7 | 69.3 → 5.9 | 69.1 → 5.7 | 138.3 → 11.5 | 42.9 → 42.8 | 8892 → 8898 | 1e-14 |
| CPU 4 threads fp32 | ethanol | 9 | 9,063,204 → 752,164 | 34.6 → 2.9 | 103.9 → 8.7 | 34.6 → 2.9 | 69.1 → 5.7 | 74.4 → 74.6 | – | 1e-07 |
| CPU 4 threads fp32 | srtio3-5 | 5 | 9,063,204 → 752,164 | 34.6 → 2.9 | 103.9 → 8.7 | 34.6 → 2.9 | 69.1 → 5.7 | 101.8 → 99.3 | – | 7e-07 |
| CPU 4 threads fp32 | srtio3-135 | 135 | 9,063,204 → 752,164 | 34.6 → 2.9 | 103.9 → 8.7 | 34.6 → 2.9 | 69.1 → 5.7 | 2761.7 → 2738.3 | – | 9e-07 |
| CPU 12 threads fp32 | ethanol | 9 | 9,063,204 → 752,164 | 34.6 → 2.9 | 103.9 → 8.7 | 34.6 → 2.9 | 69.1 → 5.7 | 52.3 → 52.8 | – | 1e-07 |
| CPU 12 threads fp32 | srtio3-5 | 5 | 9,063,204 → 752,164 | 34.6 → 2.9 | 103.9 → 8.7 | 34.6 → 2.9 | 69.1 → 5.7 | 76.8 → 76.0 | – | 1e-06 |
| CPU 12 threads fp32 | srtio3-135 | 135 | 9,063,204 → 752,164 | 34.6 → 2.9 | 103.9 → 8.7 | 34.6 → 2.9 | 69.1 → 5.7 | 1339.3 → 1327.6 | – | 7e-07 |

## Findings

- **Persistent memory drops by 12×** for one to three elements: 9,063,204 → 752,164 trainable parameters, and the
  same factor for gradients and Adam's state (72.5 → 6.0 MB in fp32), as #801 found. The executor's constants, which
  held a second copy of every weight, drop from 104 to 9 MiB in fp32. Together that is about 242 → 20 MiB of state
  per module in fp32.
- **Step time is unchanged:** within ±2% on the B200 (ethanol to 135-atom SrTiO₃, fp32 and fp64) and on the CPU
  with 4 or 12 threads. The 15% CPU gain that #801 measured on an i7-14700KF did not reproduce here.
- **Peak memory of a step** on the B200 rises by 6–13 MiB: the renumbered species and the compact program's small
  tables are made per step. For 135-atom SrTiO₃ that is +0.1%.
- **Same training:** the exported programs equal the dense module's to 2e-14 in fp64 and to fp32 rounding (≤ 5e-6)
  after the same Adam steps.
