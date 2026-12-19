# Training step with the projected symmetric contraction (15–16 December 2026, #799)

`python -m bench.training_symcon ~/models/omat-0-medium.tmace DATA --device cuda --dtype float32 float64` on one
NVIDIA B200, and `--device cpu --threads 4 --dtype float32 --rounds 8 --warmup 2` on a Xeon Platinum 8568Y+
(Baskerville `ncr-gpu06`, PyTorch 2.9.1+cu130). The cases are #799's: MACE-OMAT-0 medium with the exact
radial MLP; ethanol (rMD17 train split 01) as one frame and as eight; SrTiO₃ 2×2×2 (40 atoms) and 3×3×3 (135),
rattled 0.02 Å.

A step clears the gradients and evaluates energies and forces with `create_graph=True`. It back-propagates the
energy plus force MSE against seeded Gaussian residuals (0.03 eV, 0.1 eV/Å) and steps fused Adam at 1e-6. The
times are medians of 12 rounds after 4 warm-ups on the B200 (8 after 2 on the CPU), alternating the order of the two
contractions. Peak memory is the maximum allocation during the step above the allocation before it. Raw rows:
[`training-symcon-2026-12-15.json`](training-symcon-2026-12-15.json).

## B200

| dtype | case | atoms | reference ms | projected ms | change | peak MiB reference → projected | max force difference eV/Å |
|---|---|---:|---:|---:|---:|---:|---:|
| float32 | ethanol | 9 | 35.26 | 35.60 | +1.0% | 121 → 67 (-44%) | 2.1e-06 |
| float32 | ethanol x8 | 72 | 35.38 | 35.84 | +1.3% | 939 → 530 (-44%) | 6.0e-06 |
| float32 | SrTiO3 40 | 40 | 35.82 | 36.27 | +1.3% | 1338 → 1172 (-12%) | 4.1e-06 |
| float32 | SrTiO3 135 | 135 | 38.41 | 38.31 | -0.3% | 4457 → 3904 (-12%) | 4.3e-06 |
| float64 | ethanol | 9 | 35.27 | 35.71 | +1.2% | 243 → 135 (-44%) | 1.3e-14 |
| float64 | ethanol x8 | 72 | 35.25 | 35.76 | +1.4% | 1877 → 1055 (-44%) | 1.1e-14 |
| float64 | SrTiO3 40 | 40 | 35.58 | 36.46 | +2.5% | 2652 → 2325 (-12%) | 7.8e-15 |
| float64 | SrTiO3 135 | 135 | 43.26 | 42.93 | -0.8% | 8884 → 7780 (-12%) | 1.2e-14 |

## CPU, 4 threads

| dtype | case | atoms | reference ms | projected ms | change | max force difference eV/Å |
|---|---|---:|---:|---:|---:|---:|
| float32 | ethanol | 9 | 91.02 | 75.01 | -17.6% | 3.5e-06 |
| float32 | ethanol x8 | 72 | 529.19 | 361.34 | -31.7% | 6.4e-06 |
| float32 | SrTiO3 40 | 40 | 731.36 | 653.39 | -10.7% | 3.4e-06 |

## Findings

- **Memory.** Peak step memory falls by 43–44% for ethanol, one frame or eight, and by 12% for 40- and 135-atom
  SrTiO₃, in both precisions. The monomials are multiplied by a dense constant map onto the weight basis (174 columns
  per atom and channel for OMAT's vector block). This replaces expanding `[atoms, couplings, channels]` tensors that
  the force graph keeps.
- **CPU.** Faster: 18% for one ethanol, 32% for eight and 11% for SrTiO₃ 40.
- **B200.** Small steps are launch-bound at about 35 ms, and they change by +0.9 to +2.5%. At 135 atoms the step is
  0.3–0.8% faster.
- **Same function.** Forces agree to 1e-14 eV/Å in fp64 and to fp32 rounding (≤ 6e-6). The tests check energies,
  forces and every weight gradient against the reference contraction on ten architectures.
