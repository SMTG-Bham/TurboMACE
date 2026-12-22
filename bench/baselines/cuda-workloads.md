# CUDA inference across three GPUs

19 December 2026 · TurboMACE `c21894d149a4b3d1f2d40c1cde3a5c1dabc5797c`.
Single-GPU, existing exports, no change to the engine. Each GPU has 344 main measurements,
including 68 interleaved comparisons with Symmetrix 0.3.1, plus 18 element-history
measurements. The [main CSV](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-workloads.csv), [run manifest](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-workloads-runs.csv),
[history CSV](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-workloads-history.csv) and [profiles](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-workloads-profiles.csv)
contain the full results. Download the [offline explorer](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-workloads.html)
for interactive scaling curves and a filterable table. See the [reproduction commands](../README.md#cuda-workload-matrix).

## Where TurboMACE gains and loses time

At 4,096 atoms, MPA-0 native throughput relative to the public evaluator
was 1.27×, 1.54× and 1.77× on silicon, compared with 1.12×, 1.09× and 1.27×
on MgO in RTX 3060, A100 and B200 order. At 17,576 MgO atoms it was
1.11×, 1.11× and 1.28×. One atom above the reuse limit, it fell to
0.84×, 0.93× and 0.88×. The 8-atom case was below 0.41× on all three.
These figures are specific to smooth motion and the native call pair.

- For slowly moving structures use the normal one-item interface. At 1,000 MgO
  atoms its automatic list reuse beat rebuilding on every frame across all three GPUs.
  The strongest case for a prepared device graph is a small system whose topology is already known.
- Batch independent small structures. At 16 × 64 MgO atoms the measured advantage over
  serial calls was 2.53×, 6.34× and 6.53× respectively. The batch-size curve is uneven.
- The largest portable opportunities are the upper reuse boundary, fresh neighbour
  construction on discontinuous inputs and spline storage as a model sees more species.
  Test a displacement- and memory-bounded extension before raising a threshold.
  Preserve full spline fitting and validation.
- An unusually large ratio on a changing cell says little about fixed-cell work.
  Independent displacements at 1,000 atoms favour Symmetrix on all three GPUs.

## Size and throughput

Each cell is **ms per step / atom-steps per second**. MPA-0 medium, fp32,
spline requested, MgO, native `compute([atoms])`, energy, forces and stress.
The 24-size sweep includes a vacancy immediately below several thresholds.
The 13,825 and 17,577 cases add one oxygen interstitial at fixed volume. They
test control flow and cost, without asserting thermodynamic stability.

| Atoms | RTX 3060 | A100 | B200 |
|---|---:|---:|---:|
| 8 | 0.781 / 10,246 | 0.743 / 10,762 | 0.430 / 18,595 |
| 32 | 0.957 / 33,435 | 0.954 / 33,543 | 0.560 / 57,179 |
| 63 | 1.338 / 47,097 | 1.303 / 48,359 | 0.796 / 79,156 |
| 64 | 0.700 / 91,429 | 0.327 / 195,942 | 0.161 / 396,779 |
| 127 | 1.202 / 105,676 | 0.444 / 285,933 | 0.205 / 620,968 |
| 128 | 1.224 / 104,560 | 0.446 / 286,930 | 0.201 / 635,903 |
| 215 | 1.417 / 151,678 | 0.539 / 398,607 | 0.253 / 849,275 |
| 216 | 1.450 / 148,975 | 0.533 / 405,093 | 0.256 / 843,563 |
| 255 | 1.660 / 153,598 | 0.594 / 429,187 | 0.275 / 926,276 |
| 256 | 1.664 / 153,866 | 0.583 / 438,859 | 0.272 / 940,865 |
| 512 | 3.182 / 160,924 | 0.923 / 554,963 | 0.386 / 1,326,429 |
| 1,000 | 5.798 / 172,461 | 1.580 / 632,735 | 0.638 / 1,566,363 |
| 1,728 | 9.936 / 173,905 | 2.372 / 728,401 | 0.929 / 1,860,310 |
| 4,096 | 22.734 / 180,171 | 5.226 / 783,759 | 1.829 / 2,239,382 |
| 8,000 | 43.939 / 182,072 | 9.834 / 813,532 | 3.393 / 2,357,591 |
| 13,824 | 75.429 / 183,271 | 16.699 / 827,849 | 5.634 / 2,453,469 |
| 13,825 | 76.080 / 181,716 | 16.785 / 823,640 | 5.677 / 2,435,317 |
| 14,976 | 83.090 / 180,238 | 18.105 / 827,170 | 6.103 / 2,453,719 |
| 17,576 | 98.507 / 178,423 | 21.222 / 828,195 | 7.127 / 2,466,230 |
| 17,577 | 131.348 / 133,821 | 25.244 / 696,278 | 10.378 / 1,693,638 |
| 32,768 | 242.029 / 135,389 | 44.387 / 738,226 | 16.987 / 1,929,061 |

At 63 and 17,577 atoms there were zero retained automatic lists in 32 probe calls,
versus 32 at 64 and 17,576. The upper transition cost 33%, 19% and 46% more
wall time respectively. The added site changes geometry too. The paired controls
below separate reuse from a fresh search at fixed size.

## Material and geometry

MPA-0 native list wall time in ms. These come from **one process per GPU** in
the displayed system order, including the intervening sizes in the CSV.
A later system can inherit the cost of an earlier element set. Use the
history experiment below when interpreting density or species effects.

| System · atoms | RTX 3060 | A100 | B200 |
|---|---:|---:|---:|
| Diamond Si · 1,000 | 3.155 | 1.068 | 0.429 |
| Diamond Si · 32,768 | 121.679 | 28.161 | 11.394 |
| FCC Cu · 864 | 4.547 | 1.227 | 0.544 |
| Random Ni₃Al · 864 | 4.913 | 1.282 | 0.568 |
| SrTiO₃ · 1,080 | 13.569 | 1.530 | 0.656 |
| LiH · 1,000 | 14.999 | 1.588 | 0.671 |
| Graphene · 512 | 3.759 | 0.562 | 0.249 |
| Cu slab · 512 | 4.798 | 0.646 | 0.289 |
| Cu cluster · 256 | 2.246 | 0.415 | 0.212 |
| Sheared MgO · 1,000 | 19.737 | 1.674 | 0.703 |
| MgO vacancies · 960 | 13.875 | 1.508 | 0.634 |

The sheet and slab have two periodic axes. The cluster has none.
The Si and MgO 1,000-atom fixtures have about 46 and 92 directed edges per atom.
The graph edge count in the CSV is the physical cutoff on the first frame,
excluding skin and device padding.

## Public comparison

Values are **Symmetrix wall time divided by TurboMACE wall time**. Above one favours
TurboMACE. Comparisons are within a machine and allocation with matched inputs
and outputs. The native pair compares the one-item list API with the public raw
evaluator. The ASE pair directly calls both calculators. Both include coordinate
updates. The raw evaluator receives preselected atomic numbers and periodicity.
The ratio tables show **MPA-0 / OMAT-0**. Treat differences near parity cautiously.

| All 68 comparisons | RTX 3060 | A100 | B200 |
|---|---:|---:|---:|
| Above 1.03× / within 3% / below 0.97× | 52 / 0 / 16 | 44 / 12 / 12 | 52 / 8 / 8 |

Counts weight every sampled row equally. The matrix deliberately samples
boundary cases and includes both models. Its mix need not represent a production
workload. The 3% band here is descriptive, without a statistical significance test.

| MgO · smooth native | RTX 3060 | A100 | B200 |
|---|---:|---:|---:|
| 8 | 0.39× / 0.40× | 0.38× / 0.38× | 0.40× / 0.41× |
| 64 | 0.90× / 0.90× | 0.98× / 0.97× | 1.23× / 1.21× |
| 128 | 0.83× / 0.88× | 0.91× / 0.91× | 1.14× / 1.14× |
| 216 | 1.10× / 1.11× | 0.96× / 0.98× | 1.07× / 1.08× |
| 256 | 1.11× / 1.13× | 1.00× / 1.00× | 1.07× / 1.08× |
| 512 | 1.09× / 1.08× | 1.01× / 1.02× | 1.11× / 1.12× |
| 1,000 | 1.10× / 1.12× | 1.02× / 1.01× | 1.09× / 1.10× |
| 1,728 | 1.09× / 1.12× | 1.06× / 1.06× | 1.17× / 1.18× |
| 4,096 | 1.12× / 1.15× | 1.09× / 1.10× | 1.27× / 1.28× |
| 8,000 | 1.12× / 1.15× | 1.11× / 1.12× | 1.27× / 1.28× |
| 17,576 | 1.11× / 1.14× | 1.11× / 1.11× | 1.28× / 1.28× |
| 17,577 | 0.84× / 0.86× | 0.93× / 0.93× | 0.88× / 0.88× |
| 32,768 | 0.85× / 0.87× | 0.97× / 0.98× | 0.99× / 0.99× |

| MgO · ASE or changed motion | RTX 3060 | A100 | B200 |
|---|---:|---:|---:|
| ASE · 64 | 0.91× / 0.94× | 1.06× / 1.09× | 1.16× / 1.15× |
| ASE · 216 | 1.05× / 1.07× | 0.99× / 0.99× | 1.00× / 1.01× |
| ASE · 512 | 1.07× / 1.07× | 1.11× / 1.11× | 1.02× / 1.02× |
| ASE · 1,000 | 1.07× / 1.09× | 1.08× / 1.07× | 0.99× / 0.99× |
| ASE · 1,728 | 1.08× / 1.11× | 1.10× / 1.11× | 1.18× / 1.20× |
| ASE · 4,096 | 1.12× / 1.15× | 1.12× / 1.12× | 1.30× / 1.31× |
| strain · 1,000 | 2.11× / 2.22× | 7.15× / 7.14× | 12.38× / 12.56× |
| fast · 1,000 | 1.11× / 1.17× | 0.90× / 0.90× | 0.89× / 0.90× |
| jump · 1,000 | 0.93× / 0.90× | 0.64× / 0.65× | 0.53× / 0.54× |

| Other native inputs | RTX 3060 | A100 | B200 |
|---|---:|---:|---:|
| Diamond Si · 64 | 0.95× / 0.95× | 1.31× / 1.31× | 1.50× / 1.50× |
| Diamond Si · 1,000 | 1.30× / 1.28× | 1.36× / 1.36× | 1.50× / 1.51× |
| Diamond Si · 4,096 | 1.27× / 1.28× | 1.54× / 1.53× | 1.77× / 1.78× |
| FCC Cu · 864 | 1.14× / 1.14× | 1.26× / 1.27× | 1.28× / 1.28× |
| Random Ni₃Al · 864 | 1.06× / 1.10× | 1.23× / 1.24× | 1.24× / 1.24× |
| SrTiO₃ · 1,080 | 1.27× / 1.30× | 1.24× / 1.24× | 1.28× / 1.28× |
| LiH · 1,000 | 1.11× / 1.11× | 1.25× / 1.25× | 1.30× / 1.30× |
| Graphene · 512 | 1.07× / 1.08× | 1.35× / 1.36× | 1.55× / 1.55× |
| Cu slab · 512 | 1.07× / 1.11× | 1.35× / 1.35× | 1.51× / 1.52× |
| Cu cluster · 256 | 1.08× / 1.10× | 1.32× / 1.33× | 1.40× / 1.40× |
| Sheared MgO · 1,000 | 1.16× / 1.28× | 1.21× / 1.21× | 1.27× / 1.27× |
| MgO vacancies · 960 | 1.08× / 1.11× | 1.23× / 1.23× | 1.29× / 1.29× |

The smooth, fast, strain and jump cases are synthetic 32-frame cycles.
The first two use sinusoidal displacements with component scales 0.005 and
0.09 Å. Strain adds a changing shear and cell length. Jump adds independent
uniform offsets up to 0.12 Å to every Cartesian coordinate of the same starting
structure. It probes loss of reuse without changing composition.
The high strain ratios reflect the end-to-end behaviour of the two interfaces.
The benchmark does not isolate private implementation details of the comparator.

## Front ends, outputs and motion

Wall time in ms for 1,000 MgO atoms with MPA-0. `host_graph` and `device_graph`
reuse a prepared topology padded by 0.04 Å, with host coordinate assignment.
The list, bare and ASE rows include their normal neighbour management.

| Call | RTX 3060 | A100 | B200 |
|---|---:|---:|---:|
| list | 6.057 | 1.543 | 0.638 |
| bare | 6.067 | 1.540 | 0.637 |
| ase | 6.510 | 1.538 | 0.752 |
| host_graph | 6.716 | 2.159 | 1.129 |
| device_graph | 6.146 | 1.520 | 0.612 |
| e | 4.537 | 1.445 | 0.808 |
| ef | 6.036 | 1.520 | 0.619 |
| static | 6.039 | 1.543 | 0.622 |
| ideal | 4.691 | 1.501 | 0.601 |

Energy alone lost to energy plus forces on B200 in this 1,000-atom case.
The force-producing path is eligible for automatic reuse. Requested outputs can
change the execution path, so work does not scale in proportion to the number of
returned arrays. Static repeats the same rattled geometry and ideal repeats the
unperturbed crystal.

Here each cell gives **automatic / fresh search / 0.16 Å skin** in ms at
1,000 atoms. Native `compute([atoms])` with all three outputs.

| Motion | RTX 3060 | A100 | B200 |
|---|---:|---:|---:|
| smooth | 6.006 / 8.190 / 6.059 | 1.542 / 2.365 / 1.576 | 0.621 / 1.252 / 0.644 |
| strain | 6.305 / 8.328 / 6.129 | 1.762 / 2.549 / 1.617 | 0.752 / 1.435 / 0.661 |
| fast | 8.336 / 10.059 / 8.916 | 1.734 / 2.352 / 2.117 | 0.767 / 1.255 / 1.035 |
| jump | 11.032 / 10.857 / 11.254 | 2.379 / 2.357 / 2.787 | 1.281 / 1.263 / 1.576 |

Independent 64-atom MgO structures per call. Each value is the wall time
of serial calls divided by the batched time for the same inputs. Throughput
uses total atoms per step. All the systems in a batch have equal size here.

| Batch | RTX 3060 | A100 | B200 |
|---|---:|---:|---:|
| 2 | 1.06× | 1.76× | 1.48× |
| 4 | 1.66× | 3.08× | 2.66× |
| 8 | 1.05× | 1.27× | 1.13× |
| 16 | 2.53× | 6.34× | 6.53× |
| 32 | 1.31× | 2.21× | 2.40× |

## Model and precision

Smooth native MgO at 1,000 atoms in ms. The other-model sweep visits silicon
first. The precision sweep runs each configuration in a fresh process, also
starting with silicon. MPA-0, OMAT-0 and MP-0 predict different physical models.
Pick a model on its suitability for the science.

| Model and path | RTX 3060 | A100 | B200 |
|---|---:|---:|---:|
| MP-0 fp32 spline | 2.221 | 0.781 | 0.315 |
| OMAT-0 fp32 spline | 4.918 | 1.601 | 0.666 |
| MPA-0 fp32 spline | 4.907 | 1.600 | 0.671 |
| MPA-0 fp32 exact | 30.425 | 7.480 | 3.725 |
| MPA-0 fp64 spline | 83.306 | 3.320 | 1.756 |
| MPA-0 fp64 exact | 378.959 | 11.129 | 5.464 |

## Simulations

Each value is **ms per step**, including the cost of starting a new 32-step
run. Timings are medians of three independent restarts after one warm-up run.
The trajectory driver uses supplied seeded velocities with centre-of-mass momentum
removed, a nominal 300 K and 1 fs. LiH uses 900 K and 0.25 fs. ASE VelocityVerlet
starts from the same positions and velocities as native NVE. The 16-cell batch
uses native drivers only. FIRE uses fixed or exponential variable-cell filters
and a tight force criterion to exercise 32 updates. These timings do not test
long-term energy conservation, stability or time to convergence.

| System and driver | RTX 3060 | A100 | B200 |
|---|---:|---:|---:|
| MgO · 1,000 · nve | 7.708 | 1.942 | 0.868 |
| MgO · 1,000 · ase_nve | 7.820 | 2.009 | 0.895 |
| MgO · 1,000 · fire | 6.580 | 2.413 | 1.371 |
| MgO · 1,000 · cell_fire | 7.590 | 3.195 | 2.461 |
| MgO · 4,096 · nve | 30.772 | 5.632 | 2.060 |
| MgO · 4,096 · ase_nve | 31.219 | 5.895 | 2.234 |
| MgO · 4,096 · fire | 21.749 | 5.972 | 2.481 |
| MgO · 4,096 · cell_fire | 22.770 | 6.683 | 3.181 |
| LiH · 512 · nve | 5.382 | 1.284 | 0.614 |
| LiH · 512 · ase_nve | 5.409 | 1.283 | 0.635 |
| LiH · 512 · fire | 4.395 | 1.882 | 1.380 |
| LiH · 512 · cell_fire | 5.487 | 3.172 | 2.470 |
| 16 × 64 MgO · nve | 7.244 | 1.992 | 1.003 |
| 16 × 64 MgO · fire | 6.446 | 2.382 | 1.414 |
| 16 × 64 MgO · cell_fire | 7.257 | 3.062 | 2.414 |

## Element history and storage

Same 1,000-atom MgO probe, identical model per process, five blocks per
stage. A new process starts each budget. Between stages the driver evaluates
the first fixture of each material in the systems sweep. The final probe
follows the slab, cluster, shear and vacancy cases. Each cell shows **initial /
after SrTiO₃ / final** in ms.

| Spline budget | RTX 3060 | A100 | B200 |
|---|---:|---:|---:|
| default | 5.849 / 14.725 / 14.673 | 1.678 / 1.571 / 1.567 | 0.617 / 0.661 / 0.657 |
| 768 | 5.857 / 14.685 / 14.685 | 1.675 / 4.244 / 4.247 | 0.617 / 1.853 / 1.852 |
| 4096 | 5.820 / 5.893 / 5.910 | 1.540 / 1.572 / 1.572 | 0.618 / 0.660 / 0.659 |

The default is one sixteenth of device memory bounded to 512–4,096 MiB.
The history CSV gives the actual budget. The separate RTX debug
replay showed cubic tables through Ni–Al (758,102,512 coefficient bytes).
Adding SrTiO₃ triggered quintic storage (285,289,056 coefficient bytes) at
the default 767.97 MiB. The 1,000-atom MgO probe then took 14.725 ms,
compared with 5.893 ms at 4,096 MiB. The smaller table comes with
materialised per-edge weights, as described in
[`cuda_radial.cu`](../../cpp/src/cuda/cuda_radial.cu). The history CSV
records exact-MLP fallback notices separately. Quintic interpolation still
uses a spline and produces no such notice. The 768 MiB controls on the
clusters reproduced the slowdown. Only the RTX replay used `TM_DEBUG=1`.
In separate RTX replays of the original element orders, the systems sweep
first selected quintic at SrTiO₃. OMAT-0 switched at Cu in the other-model
sweep. MP-0 and the fp32 MPA-0 precision sweep stayed cubic. A spline label
in the main CSV describes the request and allows either interpolation order.

Larger budgets trade table storage against the memory used to materialise
edge weights. Always check total memory and accuracy on the target workload.
These data do not establish a safe global override.

## Numerical checks

Absolute maxima over measured cases. Columns give **energy per atom in eV /
force component in eV/Å / stress component in eV/Å³**. Comparisons against
fresh calls use `skin=0` at the same precision and radial setting on replay
frames 0, 15 and 31. For Symmetrix the reference is the same fresh TurboMACE
call. The public virial uses a minus sign and a different component order
from ASE stress. Non-periodic stresses use the assigned box volume and serve
only as arithmetic checks. The precision section also checks frame zero on
a CPU in fp64 with exact radial evaluation. The history probe uses the
initial rattled MgO geometry for its CPU check.

| Check | RTX 3060 | A100 | B200 |
|---|---:|---:|---:|
| Main vs fresh | 3.29e-07 / 2.25e-06 / 4.68e-08 | 3.37e-07 / 2.12e-06 / 3.22e-08 | 3.37e-07 / 2.01e-06 / 2.91e-08 |
| Symmetrix vs fresh | 3.18e-07 / 8.65e-06 / 5.42e-08 | 3.40e-07 / 8.41e-06 / 6.43e-08 | 3.28e-07 / 8.73e-06 / 6.57e-08 |
| fp32 spline vs CPU | 1.85e-07 / 3.59e-06 / 2.55e-08 | 1.71e-07 / 3.63e-06 / 1.03e-08 | 1.71e-07 / 3.85e-06 / 1.17e-08 |
| fp32 exact vs CPU | 1.99e-07 / 1.14e-05 / 7.68e-08 | 2.15e-07 / 1.14e-05 / 7.54e-08 | 2.16e-07 / 1.17e-05 / 8.13e-08 |
| fp64 spline vs CPU | 1.08e-09 / 6.61e-07 / 4.93e-09 | 2.43e-10 / 3.51e-07 / 1.87e-09 | 2.43e-10 / 3.51e-07 / 1.87e-09 |
| fp64 exact vs CPU | 7.11e-15 / 2.02e-14 / 1.73e-16 | 7.11e-15 / 2.69e-14 / 3.05e-16 | 8.88e-15 / 1.93e-14 / 1.25e-16 |
| History vs CPU | 6.80e-08 / 2.20e-06 / 1.19e-08 | 6.80e-08 / 2.27e-06 / 1.10e-08 | 7.04e-08 / 2.03e-06 / 1.10e-08 |

Small differences from operation ordering, fp32 storage and spline
approximation are expected. The engine recorded sampled stored-table errors
above the requested 1e-7 tolerance on some fp32 preparations. See the
notice strings in the history data. No fitting or tolerance setting was
relaxed. These sampled checks are distinct from the full qualification suite.
Simulation runs check finite energies, positions and completed steps only.

## Time and memory accounting

Each inference case starts with one measured first call and 32 warm-up calls.
Wall times are medians of five blocks of 32 calls, three blocks at 8,000 total
atoms and above, six alternating blocks for public comparisons. The timer
includes frame assignment, the call and final GPU synchronisation. Model
load, fixture generation, graph counting and parity checks are outside the
steady-state timer. The first call can benefit from earlier cases and cached
kernels. The main CSV includes all block means, median absolute deviation
as a percentage of the median, and retained automatic list counts on an
untimed 32-frame probe. The probe checks object identity, not an engine counter.

Maximum MiB across the main rows. RSS is cumulative host process high water
at the end of timing. The PyTorch peak resets per case and excludes native
CUDA allocations. The last line is the largest device-wide sample after warm-up
or a timing block. It includes other allocations and both engines on paired runs.
An isolated peak of native GPU allocations was unavailable.

| Memory metric | RTX 3060 | A100 | B200 |
|---|---:|---:|---:|
| Host RSS peak | 2,083.5 | 13,478.9 | 13,662.4 |
| PyTorch peak | 81.0 | 77.8 | 80.9 |
| Device sample | 9,542.0 | 7,482.1 | 7,721.7 |

For the MgO size sweep in isolation the corresponding high-water values were
smaller. Loading and hashing the large public exports affects the process-wide
RSS above. In particular it cannot be attributed to TurboMACE alone.

| Scale only | RTX 3060 | A100 | B200 |
|---|---:|---:|---:|
| Host RSS peak | 1,444.4 | 1,560.6 | 1,347.6 |
| PyTorch peak | 62.5 | 62.5 | 62.7 |
| Device sample | 4,010.5 | 3,468.1 | 3,647.7 |

## Device profiles

Mean of the last 30 CUDA event profiles per case with `TM_PROFILE=1` in
a separate process. Percentage of the reported device sum spent in forward
and backward convolutions. The receiver pass is already included in backward.
Profiling disables graph replay, so these fractions cannot predict an
end-to-end gain directly.

| Convolution share | RTX 3060 | A100 | B200 |
|---|---:|---:|---:|
| MgO · 64 | 44.74% | 34.82% | 30.4% |
| MgO · 1,000 | 53.1% | 46.85% | 42.3% |
| MgO · 4,096 | 55.13% | 51.29% | 48.41% |
| Si · 1,000 | 45.35% | 39.88% | 35.11% |
| sheet · 512 | 41.95% | 36.18% | 31.3% |

| Timing variability | RTX 3060 | A100 | B200 |
|---|---:|---:|---:|
| Main rows with MAD above 3% | 13 | 1 | 2 |
| Largest main MAD | 9.54% | 3.94% | 3.32% |

## Provenance and limits

The [run manifest](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-workloads-runs.csv) gives the engine revision,
loaded extension and Python hashes, input model SHA-256, executable harness
hash, device, driver, package versions and model load time. Join on GPU, job
and run. The executable scripts were staged at the measured revision.
The repository command line incorporates the extra case lists, shared model
loader and filters after collection. Each run used a private package copy
with the final `model.py` docstring restored and its hash verified.
The CUDA sources match the earlier build at `1c68ae5e`. No engine code
changed in this campaign.

- RTX 3060 runs in the main CSV are rtx-matrix, rtx-extended, rtx-packs.
- A100 runs in the main CSV are 65138067, 65138269, 65138302, 65138978.
- B200 runs in the main CSV are 1023857, 1023859, 1023860.
- History jobs in the same order are rtx-history / 65138563 / 1023871.
- A100 job 65138302 timed out after its MPA-0 timings. Job 65138978
  used the completed OMAT-0 export. A loader import error in B200 job
  1023862 produced no history rows. The corrected job 1023871 supplied all 18.

The full TurboMACE exports differ by site. MP-0 was byte-identical.
For MPA-0 the program and layout matched but the A100 payload differed.
For OMAT-0 the RTX and A100 files matched each other, while the B200
file had a different operation and layout hash. The public comparison used
the local checkpoint for the same model with 1,024 spline points. The RTX
MPA-0 chemistry export used checkpoint SHA-256 starting with `78d33ba7`,
while both clusters used `75428afe`. OMAT-0 used `d4b14be9` at all three sites.
The manifest identifies the resulting public files with full hashes. Mg/O-only
public exports rejected other species on the clusters. All such attempts
were excluded and the chemistry section rerun with 11 elements. The RTX
chemistry comparisons used smaller groups because of host memory limits.
The composition of each public export is therefore another variable across
sites. Individual speed ratios compare within a site.

333 of 344 workload keys had identical input hashes on all three GPUs.
All differences involved graphene. The corresponding directed edge counts matched.
Use the per-row hashes to identify the affected inputs.

Devices, drivers, software and host CPUs differ. The RTX is a Windows display
GPU accessed from WSL. No dedicated, clock-locked hardware was assumed.
These are workload observations under single-job conditions on each GPU.
They cannot establish a matched-build 3% regression gate. Any future
engine change needs a new baseline and candidate on the same hardware with
`python -m bench.suite compare` and separate profiling.
The study covers single-GPU CUDA inference and short simulations on three
medium models. CPU throughput, HIP, Metal, multi-GPU, domain decomposition,
LAMMPS and long-time physical behaviour are outside its scope.
