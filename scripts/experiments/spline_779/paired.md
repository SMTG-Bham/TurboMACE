# Paired force, accuracy and MD measurements

Baskerville B200 jobs 1011719 and 1011746, rendered by job 1011764. See [qualification](qualification.md) for the decision, conditions and reproduction. Full uses ordinary storage at the listed precision. Mode 2 packs forward only. Mode 1 also enables eligible receiver kernels. Both keep the full table. Exact uses fp64 with the radial MLP.

Si4 and Si8 denote rattled Si512 and Si4096 with lattice constant 5.43 Å. Oxide is BaTiO₃ with 20,480 atoms, alloy is FeCoNiCu with 864. Contact compresses Si512 to a 4.20 Å lattice constant and moves atom 1 to 1.30 Å from atom 0. All five cases use 0.02 Å Gaussian displacements with seed 917 before that last adjustment. Cutoff is a Si dimer 0.001 Å inside the cutoff.

Each forward comparison runs full, packed, packed, full in separate processes on one GPU. The receiver comparison repeats this order. Each force time is the mean of the two medians of 40 wall times after 30 warm-ups. Positions change by up to 0.003 Å per axis on a resident graph with 0.015 Å skin. Each call returns energies, site energies, forces and the strain derivative. First call includes setup and possible compilation. Resident is live device memory after that call. Peak is the higher per-case peak across runs, including MD. Torch tracks engine allocations via `TM_CUDA_ALLOCATOR=torch` and excludes untracked context and library memory. Peak host RSS is cumulative within each process.

Differences are maxima over both orders. Energy per atom and site energy use eV, forces and finite differences use eV/Å, stress uses eV/Å³. FD compares central energy differences for atom 1 along x, with displacements ±0.002 Å (±0.0002 Å at cutoff). Own FD compares against the same calculation's analytic force. Single precision subtraction can lose significant digits here. The largest contact discrepancy is 0.0274 eV/Å even though the corresponding analytic force differs from exact by at most 1.44e-5 eV/Å.

The short NVE checks start from identical Gaussian velocities at 300 K with centre-of-mass motion removed. Each timed run restarts after a separate ten-step warm-up. Contact uses 200 steps of 0.1 fs, alloy 200 steps of 0.5 fs, Si512 and oxide 100 steps of 0.5 fs. Every five steps we log conserved energy. Drift and range give last minus first and maximum minus minimum per atom in eV for the first order. These checks cannot establish long-term stability.

## Tracked allocations and paired timings

| Model, case, precision, mode | Full µs | Packed µs | Change | Atom-steps/s | MD steps/s | First ms | Resident MiB | Peak MiB | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mpa0 si4 fp32 2 | 406.88 | 406.88 | -0.00% | 1,258,349 → 1,258,367 | 2,756.7 → 2,781.0 | 1,411.4 → 415.2 | 156.3 → 202.7 | 639.6 → 639.6 | 1,743 → 1,647 |
| mpa0 si8 fp32 2 | 1,460.33 | 1,468.18 | +0.54% | 2,804,844 → 2,789,844 | – | 326.8 → 325.5 | 396.4 → 443.0 | 649.7 → 649.7 | 1,861 → 1,765 |
| mpa0 oxide fp32 2 | 8,912.27 | 8,999.44 | +0.98% | 2,297,955 → 2,275,696 | 107.3 → 106.5 | 455.1 → 435.8 | 1,935.3 → 2,075.2 | 2,183.3 → 2,323.2 | 2,019 → 2,015 |
| mpa0 contact fp32 2 | 559.07 | 569.23 | +1.82% | 915,804 → 899,464 | 1,997.6 → 1,971.4 | 307.3 → 306.4 | 167.4 → 213.8 | 641.1 → 641.1 | 2,040 → 2,015 |
| omat alloy fp32 2 | 729.64 | 731.15 | +0.21% | 1,184,153 → 1,181,698 | 1,527.5 → 1,516.8 | 541.9 → 535.3 | 435.7 → 630.5 | 840.5 → 840.5 | 1,667 → 1,669 |
| omat contact fp32 2 | 565.18 | 563.07 | -0.37% | 905,901 → 909,298 | 2,001.8 → 1,982.4 | 344.4 → 340.3 | 179.8 → 235.4 | 653.2 → 653.2 | 1,753 → 1,755 |
| mpa0 si4 mixed 2 | 395.16 | 398.01 | +0.72% | 1,295,693 → 1,286,385 | 2,855.3 → 2,836.9 | 600.4 → 601.2 | 214.3 → 260.7 | 639.6 → 639.6 | 1,725 → 1,666 |
| mpa0 si8 mixed 2 | 1,361.18 | 1,366.84 | +0.42% | 3,009,160 → 2,996,696 | – | 551.5 → 557.5 | 454.4 → 501.3 | 649.7 → 649.7 | 1,881 → 1,823 |
| mpa0 oxide mixed 2 | 7,877.82 | 7,969.14 | +1.16% | 2,599,704 → 2,569,913 | 120.9 → 119.9 | 578.8 → 585.6 | 1,996.4 → 2,135.5 | 2,244.1 → 2,384.6 | 2,116 → 2,051 |
| mpa0 contact mixed 2 | 558.05 | 560.00 | +0.35% | 917,479 → 914,293 | 2,024.5 → 1,995.2 | 494.0 → 480.0 | 225.4 → 272.2 | 641.1 → 641.1 | 2,116 → 2,051 |
| omat alloy mixed 2 | 663.96 | 673.36 | +1.42% | 1,301,279 → 1,283,120 | 1,688.7 → 1,667.9 | 774.3 → 772.7 | 498.2 → 693.0 | 840.5 → 840.5 | 1,811 → 1,810 |
| omat contact mixed 2 | 553.78 | 559.22 | +0.98% | 924,553 → 915,564 | 2,033.9 → 2,017.1 | 520.8 → 524.7 | 237.8 → 293.4 | 653.2 → 653.2 | 1,897 → 1,895 |
| mpa0 si4 fp32 1 | 407.06 | 423.34 | +4.00% | 1,257,810 → 1,209,422 | 2,781.2 → 2,672.0 | 421.0 → 423.6 | 156.3 → 202.7 | 639.6 → 639.6 | 1,647 → 1,648 |
| mpa0 si8 fp32 1 | 1,461.71 | 1,583.88 | +8.36% | 2,802,207 → 2,586,061 | – | 328.4 → 326.9 | 396.4 → 443.0 | 649.7 → 649.7 | 1,765 → 1,766 |
| mpa0 oxide fp32 1 | 8,901.71 | 9,928.01 | +11.53% | 2,300,681 → 2,062,850 | 107.4 → 96.6 | 613.5 → 456.6 | 1,935.3 → 2,075.2 | 2,183.3 → 2,323.2 | 2,014 → 1,924 |
| mpa0 contact fp32 1 | 559.11 | 592.70 | +6.01% | 915,747 → 863,839 | 1,996.7 → 1,896.5 | 299.6 → 305.1 | 167.4 → 213.8 | 641.1 → 641.1 | 2,014 → 1,944 |
| omat alloy fp32 1 | 723.62 | 771.69 | +6.64% | 1,193,990 → 1,119,618 | 1,530.9 → 1,437.4 | 535.4 → 532.3 | 435.7 → 630.5 | 840.5 → 840.5 | 1,667 → 1,668 |
| omat contact fp32 1 | 560.53 | 597.15 | +6.53% | 913,425 → 857,406 | 2,007.5 → 1,888.4 | 343.5 → 343.7 | 179.8 → 235.4 | 653.2 → 653.2 | 1,753 → 1,753 |

## Maximum absolute differences

| Model, case, precision, mode | E exact | Site exact | F exact | Stress exact | FD exact | E full | Site full | F full | Stress full | FD full | Own FD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mpa0 si4 fp32 2 | 1.31e-07 | 9.66e-07 | 6.22e-07 | 3.7e-09 | 0.00176 | 2.16e-09 | 7.38e-07 | 3.08e-07 | 4.45e-10 | 0.000553 | 0.00176 |
| mpa0 si8 fp32 2 | 8.99e-08 | 1.15e-06 | 8.06e-07 | 4.25e-09 | 0.000817 | 1.89e-09 | 7.38e-07 | 3.43e-07 | 2.44e-10 | 0.000553 | 0.000813 |
| mpa0 oxide fp32 2 | 2.51e-08 | 3.83e-06 | 3.95e-06 | 6.89e-09 | 0.000629 | 2.92e-09 | 1.48e-06 | 1.11e-06 | 2.54e-10 | 0.000369 | 0.000609 |
| mpa0 contact fp32 2 | 5.14e-08 | 5.63e-06 | 1.12e-05 | 1.07e-07 | 0.0171 | 5.4e-09 | 1.75e-06 | 4.02e-06 | 7.48e-09 | 0.00364 | 0.0171 |
| mpa0 cutoff fp32 2 | 3.65e-13 | 3.65e-13 | 7.1e-10 | 7.3e-13 | 6.92e-10 | 0 | 0 | 0 | 0 | 0 | 1.49e-08 |
| omat alloy fp32 2 | 1.43e-07 | 1.49e-06 | 6.32e-07 | 1.28e-08 | 0.00119 | 1.71e-09 | 7.38e-07 | 2.39e-07 | 4.7e-10 | 0 | 0.00119 |
| omat contact fp32 2 | 2.6e-08 | 5.02e-06 | 1.44e-05 | 8.02e-08 | 0.0273 | 2.04e-08 | 1.66e-06 | 2.89e-06 | 1.78e-08 | 0.00101 | 0.0274 |
| omat cutoff fp32 2 | 4.33e-12 | 4.33e-12 | 1.38e-08 | 1.42e-11 | 1.35e-08 | 0 | 0 | 0 | 0 | 0 | 2.64e-08 |
| mpa0 si4 mixed 2 | 1.28e-08 | 7.36e-07 | 4e-07 | 1.48e-08 | 0.000541 | 8.14e-10 | 2.24e-07 | 3.06e-07 | 3.23e-10 | 0.00022 | 0.000536 |
| mpa0 si8 mixed 2 | 2.01e-08 | 8.7e-07 | 4.71e-07 | 1.49e-08 | 5.15e-05 | 6.04e-10 | 2.97e-07 | 2.93e-07 | 1.09e-10 | 0.00023 | 4.76e-05 |
| mpa0 oxide mixed 2 | 2.03e-07 | 3.48e-06 | 3.54e-06 | 1.27e-08 | 0.00115 | 1.2e-09 | 3.36e-07 | 1.09e-06 | 4.68e-10 | 0.000546 | 0.00117 |
| mpa0 contact mixed 2 | 1.9e-06 | 4.76e-06 | 2.3e-05 | 1.41e-06 | 0.00446 | 5.27e-09 | 1.21e-06 | 5.12e-06 | 9.26e-09 | 0.00263 | 0.00436 |
| mpa0 cutoff mixed 2 | 3.65e-13 | 3.65e-13 | 7.1e-10 | 7.3e-13 | 6.92e-10 | 0 | 0 | 0 | 0 | 0 | 1.49e-08 |
| omat alloy mixed 2 | 4.24e-07 | 1.29e-06 | 4.41e-07 | 2.36e-08 | 0.00031 | 7.26e-09 | 6.08e-07 | 2.35e-07 | 4.78e-10 | 0.000606 | 0.00031 |
| omat contact mixed 2 | 1.29e-06 | 3.11e-06 | 4.58e-06 | 6.5e-07 | 0.00193 | 6.88e-09 | 1.41e-06 | 3.12e-06 | 3.92e-09 | 0.00313 | 0.00177 |
| omat cutoff mixed 2 | 4.33e-12 | 4.33e-12 | 1.38e-08 | 1.42e-11 | 1.35e-08 | 0 | 0 | 0 | 0 | 0 | 2.64e-08 |
| mpa0 si4 fp32 1 | 1.31e-07 | 9.66e-07 | 1.08e-06 | 4.55e-09 | 0.00176 | 2.16e-09 | 7.38e-07 | 9.57e-07 | 1.33e-09 | 0.000553 | 0.00176 |
| mpa0 si8 fp32 1 | 8.99e-08 | 1.15e-06 | 1.18e-06 | 5.03e-09 | 0.000817 | 1.89e-09 | 7.38e-07 | 1.02e-06 | 9.18e-10 | 0.000553 | 0.000813 |
| mpa0 oxide fp32 1 | 2.51e-08 | 3.83e-06 | 5.05e-06 | 8.14e-09 | 0.000629 | 2.92e-09 | 1.48e-06 | 3.2e-06 | 1.1e-09 | 0.000369 | 0.000609 |
| mpa0 contact fp32 1 | 5.14e-08 | 5.63e-06 | 1.88e-05 | 1.14e-07 | 0.0171 | 5.4e-09 | 1.75e-06 | 1e-05 | 1.23e-08 | 0.00364 | 0.017 |
| mpa0 cutoff fp32 1 | 3.65e-13 | 3.65e-13 | 7.1e-10 | 7.3e-13 | 6.92e-10 | 0 | 0 | 0 | 0 | 0 | 1.49e-08 |
| omat alloy fp32 1 | 1.43e-07 | 1.49e-06 | 1.52e-06 | 1.23e-08 | 0.00119 | 1.71e-09 | 7.38e-07 | 1.6e-06 | 1.9e-09 | 0 | 0.00119 |
| omat contact fp32 1 | 2.6e-08 | 5.02e-06 | 1.51e-05 | 4.26e-08 | 0.0273 | 2.04e-08 | 1.66e-06 | 1.36e-05 | 2.79e-08 | 0.00101 | 0.0274 |
| omat cutoff fp32 1 | 4.33e-12 | 4.33e-12 | 1.38e-08 | 1.42e-11 | 1.35e-08 | 0 | 0 | 0 | 0 | 0 | 2.64e-08 |

## Mixed with forward packing against ordinary fp32

| Model, case, precision, mode | Energy | Site | Force | Stress | FD |
|---|---:|---:|---:|---:|---:|
| mpa0 si4 mixed 2 | 1.41e-07 | 9.73e-07 | 5.6e-07 | 1.15e-08 | 0.00178 |
| mpa0 si8 mixed 2 | 1.12e-07 | 1.25e-06 | 6.99e-07 | 1.09e-08 | 0.000212 |
| mpa0 oxide mixed 2 | 1.75e-07 | 2.78e-06 | 3.6e-06 | 1.96e-08 | 0.00214 |
| mpa0 contact mixed 2 | 1.86e-06 | 7.68e-06 | 1.68e-05 | 1.31e-06 | 0.0163 |
| mpa0 cutoff mixed 2 | 0 | 0 | 0 | 0 | 0 |
| omat alloy mixed 2 | 2.79e-07 | 1.72e-06 | 6.1e-07 | 3.51e-08 | 0.0015 |
| omat contact mixed 2 | 1.3e-06 | 5.73e-06 | 1.29e-05 | 5.88e-07 | 0.0302 |
| omat cutoff mixed 2 | 0 | 0 | 0 | 0 | 0 |

## Conserved energy per atom

| Model, case, precision, mode | Drift, exact → full → packed | Range, exact → full → packed |
|---|---:|---:|
| mpa0 si4 fp32 2 | 3.35e-06 → 3.3e-06 → 3.3e-06 | 6.02e-06 → 5.99e-06 → 5.98e-06 |
| mpa0 oxide fp32 2 | 2.03e-06 → 2.03e-06 → 2.03e-06 | 4.03e-06 → 4.02e-06 → 4.02e-06 |
| mpa0 contact fp32 2 | -1.16e-06 → -1.07e-06 → -1.04e-06 | 6.24e-06 → 6.2e-06 → 6.15e-06 |
| omat alloy fp32 2 | 5.75e-07 → 5.86e-07 → 5.79e-07 | 1.5e-06 → 1.55e-06 → 1.53e-06 |
| omat contact fp32 2 | -2.79e-06 → -2.77e-06 → -2.77e-06 | 6.93e-06 → 6.98e-06 → 6.96e-06 |
| mpa0 si4 mixed 2 | 3.35e-06 → 3.31e-06 → 3.32e-06 | 6.02e-06 → 5.99e-06 → 5.99e-06 |
| mpa0 oxide mixed 2 | 2.03e-06 → 2.04e-06 → 2.04e-06 | 4.03e-06 → 4.03e-06 → 4.03e-06 |
| mpa0 contact mixed 2 | -1.16e-06 → -9.5e-07 → -9.9e-07 | 6.24e-06 → 6.16e-06 → 6.13e-06 |
| omat alloy mixed 2 | 5.75e-07 → 5.89e-07 → 5.83e-07 | 1.5e-06 → 1.53e-06 → 1.52e-06 |
| omat contact mixed 2 | -2.79e-06 → -2.81e-06 → -2.81e-06 | 6.93e-06 → 6.94e-06 → 6.94e-06 |
| mpa0 si4 fp32 1 | 3.35e-06 → 3.3e-06 → 3.3e-06 | 6.02e-06 → 5.99e-06 → 5.99e-06 |
| mpa0 oxide fp32 1 | 2.03e-06 → 2.03e-06 → 2.03e-06 | 4.03e-06 → 4.02e-06 → 4.02e-06 |
| mpa0 contact fp32 1 | -1.16e-06 → -1.07e-06 → -1.06e-06 | 6.24e-06 → 6.18e-06 → 6.2e-06 |
| omat alloy fp32 1 | 5.75e-07 → 5.74e-07 → 6.06e-07 | 1.5e-06 → 1.54e-06 → 1.54e-06 |
| omat contact fp32 1 | -2.79e-06 → -2.74e-06 → -2.75e-06 | 6.93e-06 → 6.96e-06 → 6.93e-06 |
