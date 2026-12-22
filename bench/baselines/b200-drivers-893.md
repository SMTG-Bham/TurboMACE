# Complete NVE drivers on Baskerville B200

The same ASE VelocityVerlet driver was faster with TurboMACE in all
36 warm comparisons. Median speedup over the Symmetrix ASE calculator
was **1.616×**. Running TurboMACE's own MD driver gave **1.866×** against
the same ASE + Symmetrix baseline. A short first integration often
favoured Symmetrix. Of the 36 first integrations, TurboMACE won seven
under ASE and six using its own driver. A separate 5,000-step test on
512-atom Si won all six model and precision pairs under both drivers,
even on the first integration.

## What ran

On 15 December 2026, we ran the CUDA code at `80653e6a` on shared B200
nodes with ASE 3.30.0, PyTorch 2.15.0+cu132 and Symmetrix 0.3.1.
Each case used a single periodic fixed cell, one GPU and one system.
We paired MP-0 medium and MPA-0, each in fp32, mixed and fp64. The public
Symmetrix precision settings were float32, float32-mixed and float64.
We used each calculator's default neighbour settings and provided no
external graphs or symmetry hints. No approximations to the MD force
were used.

* **ASE + TM** ran `ase.md.verlet.VelocityVerlet` with
  `turbomace.ase.TurboMACECalculator`.
* **ASE + Sym** ran the same integrator with the Symmetrix
  `experimental.MACEFoundation` calculator.
* **Native TM** ran `turbomace.md.MD` with `NVE()`, `fix_com=False`,
  automatic skin and a log interval equal to the total step count.
  The ASE arms had no periodic logging. No arm wrote a trajectory.

The installed Symmetrix distribution advertised only two command-line
entry points, both model extractors. The public Python interfaces checked
here exposed calculators and no corresponding MD driver. The native TM
column therefore changes both the integrator implementation and force
driver. Only the two ASE columns use the identical integration code.

Every run reset the initial positions, cell, species and momenta. The
small systems used the last saved coordinates of the CrMnFeCoNi alloy,
liquid aluminium, melt-quenched Si and crystalline Si trajectories.
We generated the 4,096- and 32,768-atom Si inputs from cubic diamond
Si at 5.43 Å, after 500 steps of MPA-0 fp64 Langevin dynamics at 300 K
with 2 fs steps and friction 0.02/fs. For every size, we drew identical
Maxwell–Boltzmann velocities for the three arms with seed 893 + atom
count and removed centre-of-mass momentum before starting NVE. The
listed temperatures are initial targets. Production steps were **1 fs**
and each driver evolved its own coordinates. These are independent
integrations. The separate 2 fs trajectory replay experiment feeds
prescribed positions to each calculator and times different operations.

## Wall time per step

Units are milliseconds. Each timed interval begins after model and
calculator construction with a separate model object per arm and a
CUDA synchronisation. It includes construction of a new driver, initial
force evaluation, all integration, force calls, neighbour maintenance,
retrieval of final coordinates, velocities, energy and forces, and a
final synchronisation. Model deserialisation, initial structure copying,
velocity draws, preparation of fixtures and independent accuracy checks
are outside the interval. Setup deferred until first use contributes
to the first integration.

Each cell is a median across the six paired model and precision choices.
Speedups use the median of the individual Symmetrix/TurboMACE ratios.
The final 5,000-step row is separate from the 36-pair matrix.

### Warm integrations

| System | Initial K | Steps | ASE + TM | ASE + Sym | Native TM | ASE speedup | Native speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Si 512 | 300 | 500 | 0.410 | 0.663 | 0.347 | 1.613× | 1.907× |
| Quenched Si 512 | 300 | 500 | 0.426 | 0.711 | 0.361 | 1.671× | 1.969× |
| Liquid Al 500 | 1,700 | 500 | 0.473 | 0.806 | 0.406 | 1.698× | 1.987× |
| Alloy 500 | 700 | 500 | 0.583 | 0.927 | 0.521 | 1.654× | 1.824× |
| Si 4,096 | 300 | 160 | 1.523 | 2.375 | 1.319 | 1.541× | 1.787× |
| Si 32,768 | 300 | 160 | 10.191 | 16.908 | 8.584 | 1.653× | 1.960× |
| **36-pair matrix** | | | **0.590** | **0.920** | **0.525** | **1.616×** | **1.866×** |
| Si 512 extended | 300 | 5,000 | 0.411 | 0.667 | 0.343 | 1.615× | 1.940× |

### First integration on each loaded model

| System | Steps | ASE + TM | ASE + Sym | Native TM | ASE speedup | Native speedup |
|---|---:|---:|---:|---:|---:|---:|
| Si 512 | 500 | 1.798 | 0.699 | 1.257 | 0.418× | 0.600× |
| Quenched Si 512 | 500 | 1.021 | 0.730 | 0.960 | 0.736× | 0.850× |
| Liquid Al 500 | 500 | 1.122 | 0.868 | 1.033 | 0.788× | 0.856× |
| Alloy 500 | 500 | 1.546 | 0.934 | 1.918 | 0.746× | 0.618× |
| Si 4,096 | 160 | 4.923 | 2.972 | 4.769 | 0.698× | 0.644× |
| Si 32,768 | 160 | 12.378 | 17.246 | 14.290 | 1.356× | 1.259× |
| **36-pair matrix** | | **1.710** | **0.926** | **1.515** | **0.732×** | **0.730×** |
| Si 512 extended | 5,000 | 0.493 | 0.669 | 0.499 | 1.384× | 1.396× |

Both ASE and native TurboMACE won six first integrations at Si 32,768.
The extra ASE win came from the alloy. The other five alloy pairs and
all smaller Si and liquid Al first integrations favoured Symmetrix.

## Timing controls and numerical checks

Jobs 1014643–1014654 and 1014683–1014694 used two processes with
different case and arm orders. The paired measurements themselves ran
on the same GPU within each process. For each case, each arm ran once
on a new model, then completed four additional full integrations using
the same loaded model. We report the average of the two first integrations
and the median of eight warm integrations. Jobs 1014708–1014713 used one
process per pair and four warm integrations for the 5,000-step runs.
First integrations have fewer observations and can share process or
on-disk caches. They include substantial variability on these shared
nodes (`controlled=false`). The per-run data retains timing outliers.
Whole integrations include every step and rebuild even when a run is slow.

For each process we validated the last warm integration from each arm.
We evaluated each final geometry separately with a fresh neighbour list
and fp64 TurboMACE. We also checked the initial and final kinetic plus
potential energy using that same reference. The maximum absolute final
force component differences across all checks were 1.29e-6 eV/Å for ASE
+ TM, 1.19e-6 eV/Å for native TM and 4.20e-6 eV/Å for ASE + Sym. The
largest potential energy difference per atom was 2.14e-7 eV. The largest
endpoint total energy change was 0.0128 meV/atom in the matrix and
0.0030 meV/atom in the extended runs. Maximum absolute position differences
from ASE + TM were 7.55e-6 Å for native TM and 5.29e-5 Å for ASE + Sym.
These endpoint checks use the same force model and do not measure peak
energy fluctuations or establish long-time physical equivalence.

The native driver reported median rebuild counts per warm run of 6 for
Si 512, 11 for quenched Si, 27.5 for liquid Al, 12 for the alloy, 8 for
Si 4,096 and 9 for Si 32,768. The extended Si runs reported 59–60 rebuilds
and 14–24 speculative replays. These are TurboMACE MD counters. No
private Symmetrix instrumentation was used.

For MPA-0 fp64 Si 32,768 the warm wall times were 17.607 ms/step
for ASE + TM, 24.215 for ASE + Sym and 16.363 for native TM. The latter
gives 2.00 million atom-steps/s. Peak process RSS was 2.19 GB across the
shared process. PyTorch allocator peaks exclude native allocations.
The device-used column samples usage after validation.

The [per-case data](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-drivers-893.csv) includes timing ranges, maximum
absolute errors and memory in bytes. The [per-run data](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-drivers-893-runs.csv)
includes wall times in ms, final temperatures, energies and native counters.
Run zero is first use. Each process has four warm runs numbered 1 to 4.
