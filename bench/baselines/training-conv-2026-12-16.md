# Training step with the projected convolution and symmetric contraction (16 December 2026, #798)

`python -m bench.training_symcon ~/models/omat-0-medium.tmace DATA --device cuda --dtype float32 float64` on one
NVIDIA B200, and `--device cpu --threads 4 --dtype float32 --rounds 8 --warmup 2` on a Xeon Platinum 8568Y+
(Baskerville `ncr-gpu06`, PyTorch 2.9.1+cu130). The step and cases are #798's (the same as #799's), with
MACE-OMAT-0 medium and the exact radial MLP. "Reference" is `TrainableProgram(contraction="reference")`.
"Symcon + conv projected" is the default after this change. The #799 column (symmetric contraction only) is the
[#799 baseline](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/training-symcon-2026-12-15.md)'s run, made on the same node an hour earlier.

Raw rows: [`training-conv-2026-12-16.json`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/training-conv-2026-12-16.json).

## B200

| dtype | case | reference ms | symcon projected (#799) ms | symcon + conv projected ms | change | peak MiB: reference / #799 / both | force diff |
|---|---|---:|---:|---:|---:|---:|---:|
| float32 | ethanol | 34.92 | 35.60 | 31.74 | -9.1% | 121 / 67 / 55 (-55%) | 3.1e-06 |
| float32 | ethanol x8 | 35.36 | 35.84 | 32.24 | -8.8% | 939 / 530 / 429 (-54%) | 4.8e-06 |
| float32 | SrTiO3 40 | 36.14 | 36.27 | 32.74 | -9.4% | 1337 / 1172 / 579 (-57%) | 3.9e-06 |
| float32 | SrTiO3 135 | 38.85 | 38.31 | 32.89 | -15.3% | 4453 / 3904 / 1916 (-57%) | 6.4e-06 |
| float64 | ethanol | 35.34 | 35.71 | 32.04 | -9.3% | 243 / 135 / 111 (-54%) | 1.4e-14 |
| float64 | ethanol x8 | 35.54 | 35.76 | 32.03 | -9.9% | 1871 / 1055 / 852 (-54%) | 8.0e-15 |
| float64 | SrTiO3 40 | 35.93 | 36.46 | 32.14 | -10.6% | 2654 / 2325 / 1147 (-57%) | 1.0e-14 |
| float64 | SrTiO3 135 | 43.45 | 42.93 | 34.45 | -20.7% | 8885 / 7780 / 3811 (-57%) | 1.2e-14 |

## CPU, 4 threads

| dtype | case | reference ms | symcon projected (#799) ms | symcon + conv projected ms | change | force diff |
|---|---|---:|---:|---:|---:|---:|
| float32 | ethanol | 91.59 | 75.01 | 68.37 | -25.4% | 4.8e-06 |
| float32 | ethanol x8 | 530.67 | 361.34 | 299.08 | -43.6% | 3.5e-06 |
| float32 | SrTiO3 40 | 733.25 | 653.39 | 342.19 | -53.3% | 4.9e-06 |

## Findings

- **B200.** With the convolution packed as well, a full force-training step is 9–21% faster than the reference.
  The largest gain is on 135-atom SrTiO₃: 38.9 → 32.9 ms in fp32 and 43.5 → 34.5 ms in fp64. Peak step memory falls by
  54–57% in every case: 4,453 → 1,916 MiB for SrTiO₃ 135 in fp32. #799's change alone gave 12–44% less memory and no
  speed change.
- **CPU.** 1.3–2.1× faster: SrTiO₃ 40 takes 733 → 342 ms.
- **Same function.** Forces agree with the reference to 1e-14 eV/Å in fp64 and to fp32 rounding. The tests check
  energies, forces and every weight gradient on 14 architectures, and the op against the reference with duplicate
  couplings, zero features and no edges.

## Largest training step that fits

`python -m bench.training_capacity ~/models/omat-0-medium.tmace` on the same B200 (178 GiB), on the
branch with both projections. It runs one fp32 force-training step (energies, forces with `create_graph=True`, and
the backward pass of energy plus force MSE) on cubic SrTiO₃ n×n×n, rattled. Each contraction runs until a size
fails. Raw rows: [`training-capacity-2026-12-16.json`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/training-capacity-2026-12-16.json).

| SrTiO₃ n³ | atoms | edges | reference peak GiB | projected peak GiB |
|---:|---:|---:|---:|---:|
| 6 | 1080 | 79920 | 34.8 | 15.0 |
| 8 | 2560 | 189440 | 82.1 | 35.2 |
| 9 | 3645 | 269730 | 116.9 | 50.2 |
| 10 | 5000 | 370000 | 160.4 | 68.8 |
| 11 | 6655 | 492470 | out of memory | 91.5 |
| 12 | 8640 | 639360 | — | 118.8 |
| 13 | 10985 | 812890 | — | 151.1 |
| 14 | 13720 | 1015280 | — | out of memory |

- **Capacity.** The largest step that fits grows from 5,000 atoms with the reference contraction to 10,985 projected,
  2.2× more.
- **Plan size.** The projected plans take 319 KiB (symmetric contraction)
  and 1.9 KiB (convolution) in fp32 for MACE-OMAT-0 medium.

