# Full-ring force intervals at reduced bead counts

29 December 2026. CPU tests of a 0.5 fs inner step, BCOCB and a full
correction on every bead. The numerical reference for the oscillator is
exact. The liquid runs below test the workflow only.

## Finite-step error

A mass-weighted oscillator of frequency ω has potential and kinetic
energy ħω coth(ħω / 2kT) / 4 per coordinate. Write the physical stiffness
as a sum of fast and slow parts with fractions 1 − f and f. Each outer
half kick uses stiffness ω²(1 + (M − 1)f). The other half kicks use
ω²(1 − f). For each normal mode compose the linear maps and independent
noise covariances of all M steps. Solve the discrete Lyapunov equation
at the outer observations. Reject a period of spectral radius at least one.

The independent [mace-lean step probe](https://github.com/osoulas/mace-lean/blob/02d28d7/gpu/inference/ring_check.py)
measures the columns of the update directly by executing the PyTorch
integrator. The [full-refresh result](https://github.com/osoulas/mace-lean/blob/dbc2613/MaceLean/SplitSampling.lean)
also predicts the direction of the bias under complete momentum
refreshment with a positive delayed stiffness.

At 300 K and 3700 cm⁻¹, the following are signed errors in the
centroid-virial kinetic energy. The last three columns use M = 4.

| Ring and free step | M = 1 | f = 1% | f = 5% | f = 10% |
| --- | ---: | ---: | ---: | ---: |
| 6 PILE, exact | −43.892% | −43.736% | −43.114% | −42.342% |
| 32 PILE, Cayley | −3.636% | −3.419% | −2.553% | −1.471% |
| 16 Eco, Cayley | −3.321% | −3.060% | −2.015% | −0.709% |
| 6 PIGLET, exact | +0.343% | +0.704% | +2.156% | +3.991% |
| 6 PIGLET, Cayley | +0.026% | +0.385% | +1.826% | +3.646% |

The force interval can partly cancel the bead-count error at a particular
frequency. Check a range. With 6 PIGLET beads and exact rotations the
largest absolute kinetic error over the nine frequencies below was
0.379% at M = 1, 0.824% at M = 4 and f = 1%, and 4.909% at M = 4 and
f = 10%. A force RMSE on liquid snapshots cannot supply f.

```bash
python -m bench.pimd_gle_harmonic water-6.xml --temperature 300 \
    --timestep 0.5 --splitting bcocb --interval 4 --correction 0.1 \
    --frequencies 100 500 1000 1600 2000 3000 3500 3700 4000
```

The cross-check used these nine frequencies in cm⁻¹ and both exact and
Cayley steps for eight settings. They were ordinary PILE with 6, 16, 32
and 64 beads, Eco with 16 beads and a 4000 cm⁻¹ cutoff, and PIGLET with
6, 8 and 12 beads. Use the GLE4MD `pigle-P_20_8_t` files and `kh_8-4`
centroid up to 4000 cm⁻¹, with the conversion in `bench.piglet_xml`.
At M = 1 use f = 0. At M = 2, 4 and 8 use f in
{−0.1, −0.05, −0.01, 0, 0.01, 0.025, 0.05, 0.1, 0.2}.

Both calculations rejected the same 30 of 4032 settings, all with M = 8.
The largest relative difference in the two energy ratios among the
4002 stable cases was 3.51 × 10⁻⁷ or less with the respective projects'
physical constants. Using the same kB and ħ reduced this to 4.93 × 10⁻¹¹
or less. The XML hashes are SHA-256 over the actual input bytes.

| P | SHA-256 |
| ---: | --- |
| 6 | `a7655d879ebfbbb3ed6717217ad77667a9fee2937137e935d297e45621238555` |
| 8 | `98008b839405c85dde17b58c4f864e9826ddd9cef47460789d4041a174e2cc01` |
| 12 | `27ab20db0a75ef383502f98785c9b989d73476266231ab5352e77e22ab7938fd` |

## The all-bead map

When the correction acts on all P beads, both models use the same positions.
The full model supplies the per-bead energies, forces and strain derivatives
directly. Only the integrator needs the scaled difference. The table gives
median microseconds over 151 paired repetitions on one CPU thread after
ten warm-up calls. Alternate the order of the two adapters. The reference
is `56e6069b`. The two force levels here are inexpensive isotropic
`HarmonicTrap` models with stiffnesses 0.5 and 0.7 eV/Å², M = 4.
Use isolated hydrogen atoms with Cartesian positions drawn from a normal
distribution of standard deviation 0.1 Å and bead noise of 0.01 Å, NumPy
seed 413. These timings isolate the adapter costs.

| Beads × atoms × walkers | Skin check before / after | Inner call before / after | Correction call before / after |
| --- | ---: | ---: | ---: |
| 6 × 24 × 1 | 49.65 / 38.13 | 41.88 / 42.11 | 143.35 / 116.60 |
| 32 × 96 × 4 | 336.59 / 195.30 | 581.94 / 577.30 | 1405.62 / 1003.32 |
| 64 × 192 × 4 | 1457.84 / 767.10 | 2149.27 / 2171.75 | 6389.95 / 4439.70 |

## Water smoke test

MACE-OFF23 small, fp64, eight waters at 300 K. I used the last frame of the
seed 1043 box from the [water split test](water-split-2026-12-29.md) and a
one-layer proxy from [distil.py](https://github.com/osoulas/mace-lean/blob/02d28d7/gpu/inference/distil.py).
The proxy used the seed 1021 and 1032 training boxes, every fourth frame of
the last 512, and a second copy with independent Cartesian noise of width
0.065 Å on H and 0.023 Å on O, NumPy seed 413. Recompute the energies and
forces with OFF23 small, subtracting isolated-atom energies from the energy
labels. Set 24 channels, 3.25 Å cutoff, angular degree 2, radial width 24,
700 training steps, batch size 4 and the other defaults. The ten percent
random split gave 5.48% relative force RMS error. This small proxy has
not been validated for long trajectories.

```bash
python -m bench.pimd water --model OFF23-small.tmace --inner-model small.tmace \
    --structure box.traj --beads 32 --intervals 1 4 --eco-beads 16 --omega-max 4000 \
    --walkers 2 --seed 388 --duration-fs 24 --discard-fs 6 --sample-fs 2 \
    --device cpu --precision fp64 --piglet-xml water-6.xml --output intervals.json
```

For each of two walkers on the same initial box the observations were at
6, 8, …, 24 fs. The table gives M = 4 minus M = 1, averaged over the two
walkers. ΔU is in meV per molecule. ΔK is in meV per atom of the named
species. The timings are for 24 fs with the two walkers, excluding the
separate warm-up. Other tests shared the CPU.

| Ring | ΔU | ΔK(H) | ΔK(O) | Wall seconds, M = 1 / 4 |
| --- | ---: | ---: | ---: | ---: |
| 32 PILE | +0.8215 | +0.1981 | +0.0055 | 15.86 / 5.86 |
| 6 PILE | +0.4084 | +0.1369 | +0.0118 | 3.33 / 1.19 |
| 16 Eco | +1.0504 | +0.1682 | +0.0302 | 9.35 / 3.03 |
| 6 PIGLET | +0.4477 | +0.1133 | −0.0545 | 3.70 / 1.40 |

Across all eight cases, removing the identity transforms left all OO, OH
and HH histogram bins unchanged and changed the reported per-walker
energy means by less than 10⁻⁹ meV per molecule or atom. The liquid pilot
is too short to establish equilibrium bias or speed at equal accuracy.
