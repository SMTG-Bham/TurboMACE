# CUDA feasibility experiments E23–E29

These are independent research probes for issue #520. They require the MP-0
medium and MPA-0 medium exports with the original ten second-layer paths.
No experiment changes inference defaults. Run from the repository root with
a built TurboMACE extension, PyTorch, NumPy, ASE and SymPy.

```sh
p=scripts/experiments/edge_aligned_520
python "$p/run.py" mp0_medium.tmace mpa0.tmace > edges.jsonl
python "$p/rank.py" mp0_medium.tmace mpa0.tmace
python "$p/checks.py" mp0_medium.tmace mpa0.tmace
python "$p/workloads.py" mp0_medium.tmace mpa0.tmace > workloads.jsonl
python "$p/summarize.py" < workloads.jsonl
```

The first command accepts `--cpu` for an untimed smoke test. The full
operator timings and workloads require CUDA. The CPU checks need about 11 GiB
for the unfolded two-hop graph. Run timings with profiling disabled.

## E23–E25. Angular contraction checks

**E23.** `run.py` rotates the edge direction to the local y axis. Only
the central harmonic survives. The longitudinal and two transverse
columns of the inverse rotation follow from the solid harmonic and its
directional derivatives. The input has degree at most one, so these are
all the columns needed. The ten learned weights remain independent,
including the density offset in MPA-0. Compare all outputs, feature
gradients, radial gradients and Cartesian derivatives with the Torch
executor, with and without a tangent-frame twist.

On a B200, Baskerville job 1010219 on revision 393c4c8a, the worst
relative L2 errors were 1.54e-14 in fp64 and 7.02e-6 in fp32. Torch
forward and reverse saved 34–39% at Si512 and cost about 52% more at
Si64. A separate native ablation retained the original backward and
reused two pairs of forward coupling paths. Complete-call time changes
ranged from −0.52% to +0.54%. That specialization was discarded.

**E24.** `checks.py` independently contracts both coupling trees of
three degree-one inputs to degree one. The Wigner 6j change of basis
reproduces all 27 input combinations within 1.12e-16. All nine entries
of the recoupling matrix are nonzero. Neither export has a direct
connection between the tested contraction operators. Doubling actual
symmetric contraction inputs gave deviations from linearity of 0.88 to
2.77 times the original norm. This rules out simply moving those learned
maps through the nonlinear contraction. Other factorizations can still
be explored inside individual operators.

**E25.** On each export, a 4 × 7 Gauss–Legendre and azimuthal grid
recovered all 14 paths in both convolutions within 1.36e-15 of their
largest coefficients, after fitting one normalization per path. The
3 × 5 grid lost a full coefficient. The larger grid requires 28 samples
per path before transforms, compared with 102 sparse coefficients
across all paths. `rank.py` sampled 256 Si–Si distances. All 128
channels of each second layer needed ten independent radial columns,
with minimum singular-value ratios of 9.75e-4 and 2.98e-4 respectively.
A static combination of fewer radial columns would lose information.
This test does not bound general tensor rank.

## E27. Periodic seeded reverse passes

For Si8 the reference explicitly unfolds two message-passing hops
into 495 distinct image rows and 5,382 directed edges. Retain energies
only on the original eight rows. One scalar seed and three detached
Cartesian seeds give the transfer term

```text
J_transfer = sum_ij (r_i - r_j) (dE_i / dr_j . v_j)
```

Here j ranges over image rows. Add convection using the exported
node-energy offsets and kinetic energy. The energy current is extensive,
in eV Å per ASE time unit. No volume normalization or enthalpy
subtraction is applied. Central directional differences separately
evaluate both terms in the sum. CPU job 1010432 on 788785c7 gave
maximum errors of 8.08e-7 in transfer and 2.46e-14 eV/Å in the folded
forces across both models. Explicit replication is a validation
reference for a future fused implementation.

## E26, E28 and E29. Timed workloads

Each test runs the arms in forward and reverse order with synchronized
wall times. Each arm warms up at least 32 individual calls or integration
steps. Single calls use 40 measurements. MD uses four measurements of
32 fs each after a full warm-up trajectory. The summary divides elapsed
time by the equivalent number of 0.5 fs steps for MD throughput, so all
arms cover the same physical interval. The memory columns distinguish
peak Torch allocation per arm, process lifetime high-water RSS and
device memory in use after the arm. Native allocations are outside the
Torch peak.

**E26.** Each arm starts with the same unversioned Si graph on the host
and moving coordinates. Arm 0 uploads it separately to MP-0 and MPA-0.
Arm 1 uploads once and shares the graph, after checking cutoff and
species mapping. Both compute energy, forces, strain derivatives,
component means, variances and force deviations. Host neighbour search
is excluded. The comparison isolates uploads. A long-lived graph or
the current public Committee interface has a different cost.

The calibration example uses 80 independent, identically distributed
rattled Al32 structures and ASE EMT synthetic force labels. EMT has no Si
parameters. Divide each structure's largest force error by its largest
predicted deviation. The 37th smallest of 40 calibration scores sets a
90% split-conformal upper bound on the structure maximum. Report coverage
on the remaining 40. This checks the protocol only. A physically useful
calibrator requires independent labels from the intended target
distribution and adequate test-set size.

**E28.** In a fixed Si512 crystal, freeze the reference nearest-neighbour
directions and use quadratic springs of stiffness 9 eV/Å² along each
bond. Check their force against the directional derivative of spring
energy. The outer force is the full MPA-0 result minus this cheap force,
so their sum is exact at every outer evaluation. Symmetric half-kicks of
the residual surround the faster inner velocity-Verlet steps. The split
is algebraically exact. Integrating with multiple time steps introduces
different trajectory errors.

Arm 0 is velocity Verlet at 0.5 fs. Arms 1 and 3 use 0.5 fs inner steps
with outer steps of 1 and 2 fs. Arms 2 and 4 are ordinary Verlet controls
at 1 and 2 fs. All start from the same positions, velocities and
precomputed first force. The graph has 0.8 Å of skin, with a checked
displacement limit of 0.39 Å. The 128 fs validation interval measures
maximum absolute departure from the initial total energy per atom,
final Cartesian component RMSE and final kinetic temperature. This is
a single fixed-topology trajectory. Test longer runs, multiple seeds,
near resonances, phase changes and alternative materials before
considering a driver change.

**E29.** Exercise the existing explicit fixed-charge CUDA interface on
periodic NaCl64 with charges ±1. Arm 0 uses direct reciprocal Ewald
through index 7. Arm 1 uses a 128³ mesh. Both use a 13 Å real-space
cutoff and 0.5 Å⁻¹ splitting parameter. Check ideal Madelung energy,
forces and stress before comparing total and node energies, forces and
stress on 40 moving frames. Use a 3e-5 absolute screen in each output's
native units. A 64³ mesh missed this screen. The workload includes
host neighbour search, reciprocal evaluation and transfer of all outputs.
This tests explicit point charges. Trained latent charges and polarization
need separate checkpoints and oracle comparisons.

## B200 measurements

Baskerville job 1010437 used revision 788785c7, PyTorch 2.15.0+cu132 and
one B200 on a shared node. The GPU reported zero utilization and memory
usage at launch. These fp64 measurements are exploratory. They cover the
specified workloads and do not estimate general inference speedups.

| Test | Atoms | Arm | Wall µs, runs 1 / 2 | Time saved | Atom-steps/s | Torch peak MiB | RSS MiB | GPU used MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E26 | 64 | 0 | 1160.46 / 1161.21 | +0.00% | 55,133 | 0.3 | 1272 | 1591.7 |
| E26 | 64 | 1 | 1008.36 / 1009.29 | +13.09% | 63,440 | 0.2 | 1272 | 1591.7 |
| E26 | 512 | 0 | 2111.24 / 2113.80 | +0.00% | 242,364 | 2.1 | 1272 | 1713.7 |
| E26 | 512 | 1 | 1922.36 / 1909.47 | +9.31% | 267,235 | 1.3 | 1272 | 1713.7 |
| E26 | 4096 | 0 | 7166.04 / 7166.66 | +0.00% | 571,560 | 16.5 | 1272 | 2655.7 |
| E26 | 4096 | 1 | 6598.80 / 6599.94 | +7.91% | 620,665 | 10.7 | 1272 | 2655.7 |
| E28 | 512 | 0 | 34752.90 / 34751.73 | +0.00% | 942,901 | 1.6 | 1272 | 2627.7 |
| E28 | 512 | 1 | 22796.47 / 22768.07 | +34.44% | 1,438,312 | 1.6 | 1272 | 2627.7 |
| E28 | 512 | 2 | 17398.81 / 17422.53 | +49.90% | 1,882,064 | 1.6 | 1272 | 2627.7 |
| E28 | 512 | 3 | 14005.72 / 13975.23 | +59.74% | 2,342,165 | 1.6 | 1272 | 2627.7 |
| E28 | 512 | 4 | 8713.95 / 8715.97 | +74.92% | 3,759,971 | 1.6 | 1272 | 2627.7 |
| E29 | 64 | 0 | 10929.12 / 10908.37 | +0.00% | 5,861 | 45.6 | 2073 | 3411.7 |
| E29 | 64 | 1 | 11858.78 / 11854.83 | -8.59% | 5,398 | 298.8 | 2073 | 3411.7 |

The shared upload saved 7.91–13.09% with maximum absolute changes of
2.19e-11 or less across the reported means, variances and deviations in
native units. The Al32 synthetic calibration multiplier was 1.8001 and
all 40 held-out examples fell under the predicted bound. No change to
production uncertainty reporting follows from this small example.

| Integrator | Outer fs | Max energy departure μeV/atom | Final position RMSE Å | Final K |
|---|---:|---:|---:|---:|
| Verlet | 0.5 | 7.61 | 0 | 181.80 |
| Split | 1 | 3.57 | 9.40e-6 | 181.79 |
| Verlet | 1 | 30.49 | 5.17e-5 | 181.59 |
| Split | 2 | 19.12 | 4.70e-5 | 181.74 |
| Verlet | 2 | 122.57 | 2.59e-4 | 180.76 |

The 1 fs split is the best candidate for longer validation. It cut wall
time by 34.44% while keeping the peak energy departure below that of the
0.5 fs reference. At 2 fs the split cut 59.74% but exceeded that error.
The two coarse Verlet runs also exceeded it.

The fine mesh was 8.59% slower than direct reciprocal summation at NaCl64.
Maximum differences across moving frames were 9.34e-6 eV in total energy,
3.83e-7 eV in node energy, 3.93e-6 eV/Å in forces and 1.42e-8 eV/Å³ in
stress. This case gives no reason to switch long-range defaults.
