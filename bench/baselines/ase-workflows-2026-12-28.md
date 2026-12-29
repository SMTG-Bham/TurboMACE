# ASE workflows on a four-thread CPU allocation

Measured on 28 December 2026 on an AMD EPYC 9V74, Linux x86-64,
Python 3.12.14, NumPy 2.3.5, SciPy 1.18.1 and ASE 3.30.0. These
measurements cover the CPU path only. Each ratio divides the median
reference wall time by the median candidate time for the same task.
Choose the comparison appropriate to the workload. Changing a search
algorithm can change the path, even when the final force checks agree.

## Protocol

Use a release build with OpenMP, OpenBLAS and native instructions.
Pin to CPUs 0–3 with `num_threads=4`, or CPU 0 with `num_threads=1`
for one-thread rows. Keep OpenBLAS and MKL at one thread. Model load,
endpoint preparation and validation are outside the timed intervals.
Exclude one warm-up per variant. Alternate paired variants or rotate
the first variant between rounds. Use the same loaded model in each
process. The CPU extension was built at `ae2b91c9`. The changes between
that build and these measurements were outside the native CPU sources.
The Python drivers were timed in stages on top of `f2aeacbd`.

Use MACE-MP-0b2 small, fp64, default spline radial evaluation. The
exported `.tmace` SHA-256 was
`923523bc977d6c7f9912ebcc9003cf653f3ad0db15ea6f4f08539a95c3c892c2`.
Restrict to Al and Cu for mixed studies or the single relevant element
for the Al-only and Cu-only studies. The molecular check uses MACE-OFF23
small with exact radial evaluation, export
`4324e5ee1631e99d58033e92e2fe34493f50d5198d8d415ba647c6cd11ebe820`.

## Independent scans

Use `ase.build.bulk("Cu", "fcc", a=3.62, cubic=True)` and its repeats.
The reference uses ordinary ASE with `TurboMACECalculator`, including
`ase.eos.calculate_eos` or `ase.stress.get_elasticity_tensor` where
applicable. Time generation of the samples and the final reduction too.
This first sweep keeps the whole cell in both arms, with
`reduce_repeats=False` and no symmetry reduction. Twelve pairs per row.

| Workload | ASE, 4 threads (ms) | Native, 4 threads (ms) | Ratio | 1-thread ratio |
| --- | ---: | ---: | ---: | ---: |
| 11 volumes, Cu 4 | 8.04 | 2.99 | 2.69× | 2.63× |
| 11 volumes, Cu 32 | 36.11 | 13.06 | 2.77× | 2.71× |
| 11 volumes, Cu 108 | 132.31 | 44.45 | 2.98× | 2.92× |
| 25 adsorption sites, Al(100) | 67.59 | 21.76 | 3.11× | 3.07× |
| 18 signed strains, Cu 4 | 13.01 | 8.77 | 1.48× | 1.15× |
| 18 signed strains, Cu 32 | 66.97 | 59.71 | 1.12× | 0.92× |
| 24 forces and energies, Cu vacancy 31 | 86.45 | 75.95 | 1.14× | 0.98× |
| Seven slabs and bulk, Al(100) | 16.80 | 5.08 | 3.31× | 2.80× |
| 16 fault shifts, Al(100) | 28.61 | 8.06 | 3.55× | 3.08× |

The volumes span ±4% and use the stabilised jellium fit. Use strain
amplitude 0.001 on a distorted cell with a 0.009 Å random displacement
(seed 42). For the trajectory, delete the first atom from a 2 × 2 × 2
repeat and displace each frame independently with a normal distribution
of width 0.035 Å (seed 431). These are synthetic frames. Use Al at
4.05 Å, one Al atom 2 Å above a hollow of a 3 × 3 × 3 slab, and a
5 × 5 grid within one surface period. The slab series spans two through
eight layers on a 2 × 2 base. Translate the upper half of a 2 × 2 × 4
slab over one surface period for the fault scan.

Maximum absolute differences in that sweep were below 6 × 10⁻¹⁴ eV for
volume energies and 10⁻¹³ eV/Å³ for elastic constants. The trajectory
forces agreed exactly. On a single thread the larger strain and trajectory
examples lost time. Check the batch size and neighbour-list reuse on
the intended structures. For long trajectories the streaming interface
can matter more. With a stand-in returning forces for 4,096 frames of 512
atoms, `tracemalloc` recorded 51.4 MB with `evaluate_frames` and 0.47 MB
when consuming `iter_frame_batches` one batch at a time.

To isolate skipped derivatives, keep the ASE driver and switch only
`energy_only=True`. Over 16 alternating pairs on four threads,
the 4-, 32- and 108-atom volume scans sped up 1.73×, 2.44× and 2.89×.
The adsorption scan sped up 2.29×. All requested energies agreed exactly.
Asking for forces afterwards requires another evaluation.

### Verified repeats and symmetry

Use a separate 12-round comparison for exactly repeated systems. Distort
and rattle the four-atom basis **before** repeating it for the strain
test. The larger cell then has identical environments by construction.
All timings here include the driver checking the repeat.

| Cu 108, four threads | ASE (ms) | Full cell (ms) | Verified basis (ms) | ASE / basis |
| --- | ---: | ---: | ---: | ---: |
| 11 volumes | 106.59 | 38.74 | 3.42 | 31.2× |
| 18 signed strains | 182.97 | 188.76 | 8.77 | 20.9× |

Across 32, 108 and 256 atoms the largest cell energy difference was
6.4 × 10⁻¹² eV. The largest elastic difference was below
1.6 × 10⁻¹³ eV/Å³. The full strain batch on 108 atoms was slower
than ASE. A single changed site can invalidate the faster basis path.

On *undistorted* cubic Cu with four atoms, `symmetry=True` reduced
18 ordered stress probes to three and took 2.54 ms instead of 7.72 ms.
On two-atom hcp Al at a = 2.83 Å and c = 4.6 Å the change was smaller,
from 4.56 to 3.80 ms. Both times include symmetry discovery.

On an Al(100) slab with 2 × 2 × 3 sites and a single Al guest, an 8 × 8
grid covering the whole surface cell needed six representative evaluations.
Median time fell from 40.21 to 5.45 ms. Across 30 additional grids on
square and triangular slabs, including disordered cases, the candidate
used 256 of 624 points with differences below 3 × 10⁻¹⁴ eV.

For a repeated overlayer, add Al 1.95 Å above a hollow on a 1 × 1 × 4
slab, then repeat it 3 × 3. Move **all** copies over a 6 × 6 grid within
one primitive period. For the fault case, omit the guest and shift the
upper two layers. Fix the bottom layer in both cases. Twelve rounds
per case on four threads gave these medians.

| Rigid shift | Full (ms) | Basis (ms) | Site symmetry (ms) | Both (ms) |
| --- | ---: | ---: | ---: | ---: |
| Adsorption | 57.65 | 15.81 | 17.30 | 6.39 |
| Stacking fault | 46.80 | 14.49 | 14.09 | 5.87 |

The combined path evaluated ten sites with five or four atoms each.
Selecting a single guest on this repeated overlayer requires the full
cell. Reducing the cell would also move its copies.

### Relaxed-ion observables

Hold each cell or in-plane displacement fixed and use the same L-BFGS
quench for both arms (`fmax=2.e-5` eV/Å, 240 steps). Time the full
calculation including constraints and final reductions. Compare
`batch_size=1` with the ordinary batch policy. Use ten alternating pairs
on four threads and eight on one thread.

| Relaxed scan | Serial, 4 threads (ms) | Batched, 4 threads (ms) | Ratio | 1-thread ratio |
| --- | ---: | ---: | ---: | ---: |
| Cu vacancy, 7 volumes | 201.50 | 115.79 | 1.74× | 1.13× |
| Cu vacancy, 12 symmetric strains | 553.83 | 314.43 | 1.76× | 1.23× |
| Al bulk and 3 slabs | 112.15 | 66.51 | 1.69× | 1.32× |
| Al adsorption, 16 sites | 525.58 | 149.60 | 3.51× | 1.94× |
| Al stacking fault, 16 shifts | 755.37 | 193.32 | 3.91× | 1.98× |

Start from the relaxed 31-atom Cu vacancy, use ±6% in volume and
strain amplitude 0.001. Use 2 × 2 Al(100) slabs with three, four and
five layers, 8 Å of vacuum and a fixed bottom layer. Use the three-layer
cell for both displacement grids with one primitive surface period per
axis. Relax the top two layers along the normal after shifting the top
layer in the fault calculation. For adsorption fix the slab and optimise
only the height of one guest starting 2.05 Å above the hollow. All
samples converged. The energy arrays, fitted volume and bulk modulus,
elastic tensors and slab excesses matched exactly between serial and
batched runs. Neither arm used symmetry to skip a relaxation.

## Saddle searches

Prepare relaxed endpoints (`fmax=0.0002` eV/Å) with ASE BFGS. In the
31-atom Cu vacancy cell, take the first remaining atom into the vacancy.
In a 2 × 2 × 3 Al(100) slab, fix the bottom two layers, add an Al atom
1.94 Å above a hollow and move it half a supercell vector to the
neighbouring hollow. Use 6 Å of vacuum.

### Adaptive bands

Grow to nine images with three moving images per insertion window,
linear interpolation, improved tangents, final spring stiffness
0.1 eV/Å² and a climbing image. Allow 250 steps and target
0.005 eV/Å in each solve. Compare four end-to-end schedules over
eight timed rounds on four threads.

| Path | ASE AutoNEB + FIRE (s) | ASE AutoNEB + linked Anderson (s) | Native AutoNEB (s) | Native + stage trajectories (s) |
| --- | ---: | ---: | ---: | ---: |
| Cu vacancy | 3.0232 | 0.7515 | 0.3605 | 0.3574 |
| Al surface | 2.2093 | 0.4316 | 0.1495 | 0.1775 |

The in-memory run was 8.39× and 14.77× faster than the FIRE workflow,
or 2.08× and 2.89× faster than the linked Anderson workflow. The latter
uses `attach_calculators` in ASE AutoNEB. These comparisons include the
effects of different insertion and relaxation schedules, optimiser and
file I/O. The last column writes independent ASE trajectories after each
native stage. The two Cu native medians are close enough that the ordering
can change with run noise.

Rebuild the entire climbing band independently after every run. All
internal force maxima were below 0.005 eV/Å, the peak was the central
image and the projection onto the overall hop increased at every step.
The native barriers were 0.657760 eV and 0.514874 eV. The largest
difference from ASE was below 0.002 meV. In a separate fresh-process
test, resuming from the saved six-image window reproduced the final
positions and energies exactly. Direct checkpoint reuse cut the
remaining evaluations from 70 to 64 for Cu and 74 to 68 for Al.

### Dimer and minimum-mode following

Launch three searches on each system at 25%, 33% and 40% of the
unrelaxed hop vector from the relaxed minimum. The opposite endpoint
is used for validation. Require negative curvature and the same force
target as above, with a limit of 130 iterations. The native runs also
check the two-sided orientation residual. Times cover all six searches
on four threads, ten rounds.

| Driver | Structures | Calls | Seconds | ASE / driver |
| --- | ---: | ---: | ---: | ---: |
| ASE MinModeTranslate, central forces | 298 | 298 | 0.709 | 1.00× |
| Dimer, refresh at every step | 267 | 40 | 0.454 | 1.56× |
| Dimer, interval 3, one probe per call | 225 | 225 | 0.488 | 1.45× |
| Dimer, interval 3, automatic grouping | 225 | 38 | 0.430 | 1.65× |
| MinimumModeFollowing, interval 3 | 357 | 40 | 0.655 | 1.08× |

On four threads grouping saved about 12% of the time in the interval-three
dimer comparison. The Krylov method beat ASE in six rounds out of ten.
On one thread the automatic policy used one probe per call because
the batch included a 31-atom cell. Both the automatic and explicit
single-probe runs made 225 calls. Their eight-round medians (1.060 and
1.029 s) measure timing variation at the same effective batch size.
The interval is an opt-in trade-off. Recheck mode
rotation for a new reaction. Barrier differences from ASE were below
0.023 meV. In separate checks, displacing each result by ±0.15 Å
along its final mode and relaxing with FIRE recovered both expected
minima. Always verify the Hessian index independently when assigning
a saddle.

For a restart check, run the six searches with a rotation interval of
three, one CPU thread and a batch limit of 24. Interrupt after the first
seven iterations and reopen the file in a new process. All six searches
were still active in each solver. Dimer reused the progress of 105
evaluations and needed 120 more. Minimum-mode following reused 220
and needed 137 more. Both files took less than 50 kB. Saving every three
iterations on restart gave exactly the uninterrupted positions, forces,
energies, modes, curvatures and step counts. Reading either completed
batch took zero evaluations. The timing table excludes checkpoint I/O.

#### Explicit batch limits and directional products

Repeat the same six starts at rotation interval three. Set dimer
`batch_size` explicitly to 1 or 18. For minimum-mode following retain
the automatic batch policy and vary `two_sided`. Run ten timed rounds
in each of two fresh processes per thread count. The table gives the
ratio of median times for the named alternatives.

| Comparison | 1 thread | 1 thread repeat | 4 threads | 4 threads repeat |
| --- | ---: | ---: | ---: | ---: |
| Dimer, limit 1 / limit 18 | 0.90× | 0.98× | 1.05× | 1.11× |
| Minimum-mode following, centred / one-sided | 1.54× | 1.55× | 1.61× | 1.61× |
| ASE MinModeTranslate / one-sided minimum-mode following | 1.45× | 1.38× | 1.58× | 1.54× |

The explicit dimer limits changed the model call count from 225 to
38 at both thread counts. All six step counts were unchanged and the
barriers agreed within 10⁻¹⁰ eV. Grouping helped on four threads.
On one thread keep the automatic limit for this workload.

One-sided intermediate products reduced the number of evaluated
structures from 357 to 223. The four-thread solver used 40 model calls
in either case. It retained a centred final test at the accepted mode.
The maximum independently evaluated force in the one-sided runs was
0.004965 eV/Å or less, just under the target. Barrier differences from
ASE were below 0.015 meV. Check sensitivity to the separation and the
orientation tolerance on a new system before choosing this option.

## Global optimisation

Use eight walkers with stable identifiers 0 through 7. Start Al₆ near
an octahedron of radius 1.92 Å with a 0.2 Å normal perturbation or
one guest near a hollow on fixed Al(100) (2 × 2 × 2, a = 4.04 Å,
height 1.68 Å, perturbation 0.12 Å). Use NumPy generator seed 321 to
generate starts, seed 17 for the searches and local fixed-cell L-BFGS
quenches with a 0.012 eV/Å tolerance and 180-step cap. Time the initial
quenches, proposals, escape dynamics where applicable and final results.
The reference runs the **same native search** serially, one walker at a
time.

| Case on four threads | Serial (s) | Batched (s) | Ratio |
| --- | ---: | ---: | ---: |
| Basin hopping, cluster | 1.601 | 0.561 | 2.85× |
| Basin hopping, surface | 0.979 | 0.363 | 2.69× |
| Minima hopping, cluster | 1.214 | 0.487 | 2.49× |
| Minima hopping, surface | 1.147 | 0.708 | 1.62× |

Basin hopping used three proposals per walker, 640 K and a 0.63 Å
displacement over eight rounds. Minima hopping used two proposals per
walker, 1250 K initially, 2 fs steps and the first strict potential
energy minimum within 128 steps over nine rounds. Acceptance decisions
agreed in every case. For minima hopping the selected turns agreed too.

With 32-step MD blocks the batched minima searches took 0.640 s and
1.075 s. Streaming stopped at the confirmation step, reducing escape
steps from 960 to 612 on the cluster and 1,184 to 916 on the slab.
The largest difference in best or current energies was below
6 × 10⁻¹⁵ eV. Resuming both search types in a new process after two
steps reproduced all four proposals' outcomes and final positions in a
separate six-walker test.

### Cost of recognising the same minimum

This separate one-thread measurement isolates the sorted pair distances
used for close-energy candidates. Use equal numbers of Al and Cu, random
Gaussian coordinates of width 10 Å and a 38 × 44 × 19 Å box, fully open,
open along z, periodic or skewed. Compare a single array of all pair
displacements and ASE minimum images with distances sorted in place by
species pair and periodic displacements in tiles. Nine timed pairs.
Track allocations with `tracemalloc` in an untimed pass.

| Structure | All pairs at once (ms) | New path (ms) | Peak allocations, before / after (MB) |
| --- | ---: | ---: | ---: |
| Cluster, 1,536 atoms | 406.8 | 80.9 | 103.8 / 9.5 |
| Slab, 512 atoms | 113.3 | 11.3 | 92.1 / 3.7 |
| Orthorhombic, 512 atoms | 272.8 | 12.4 | 247.0 / 3.7 |
| Skew periodic cell, 512 atoms | 219.7 | 184.3 | 247.0 / 8.8 |

The distance lists differed by less than 1.5 × 10⁻¹⁴ Å. The final
list itself still grows quadratically. Most same-basin returns need only
a displacement bound and never enter this calculation.

## Vibrations, phonons and thermochemistry

The following one-thread times cover **analysis of existing modes or
force constants**. They exclude the initial force calculations. Compare
scalar calls to the public ASE thermochemistry classes with native
arrays of 201 temperatures from 50 to 1,000 K. Use 48 modes spaced
from 0.003 to 0.32 eV, a methane geometry with nine test modes and six
pressures from 100 to 10⁷ Pa, or 1,201 evenly spaced samples of a
squared-sine DOS from 0.0001 to 0.2 eV. The examples check the numerical
formulas against ASE, without making an experimental prediction.

| Quantity | ASE (ms) | Native (ms) | Ratio | Rounds |
| --- | ---: | ---: | ---: | ---: |
| Harmonic Helmholtz energy | 71.02 | 0.36 | 197× | 12 |
| Methane ideal-gas Gibbs energy | 84.80 | 0.71 | 120× | 8 |
| Crystal Helmholtz energy from a DOS | 10.53 | 5.98 | 1.76× | 12 |
| Primitive Cu, 9³ supercell, 24³ mesh | 1,040.82 | 8.34 | 125× | 8 |
| Cubic Cu, 5³ supercell, 12³ mesh | 454.36 | 13.65 | 33.3× | 8 |
| Four projections together, 12³ mesh | 448.56 | 24.53 | 18.3× | 10 |

For the meshes use Cu at a = 3.63 Å and finite displacements of 0.005 Å.
Compare `mesh_energies(method="ase")` with automatic selection. The
largest absolute difference in signed energies was below 2 × 10⁻¹⁵ eV.
For projections compare the two methods with all four atom groups in
one call. Four separate calls took 1,786 ms through ASE or 97 ms through
the native code. Combine weights within each degenerate space before
comparing, since the vectors themselves can rotate.

With the trained molecular model, Gibbs energies for H₂O, CH₄ and NH₃
agreed with ASE within 10⁻¹² eV. For the Cu and Al hops, compare the
free-energy barrier against independent harmonic sums for minimum and
saddle at 100, 300, 600 and 900 K. Removing the unstable direction at
the saddle gave agreement within 4 × 10⁻¹⁴ eV. Doubling the four-point
displacement from 0.002 to 0.004 Å changed the rates by less than
0.03% on these examples. Neither convergence check tests the accuracy
of the potential itself.

### Reducing temporary allocations in thermal sums

The thermal timings above preceded a further change to the oscillator
sums. The final version evaluates one of two stable logarithms per
mode, reuses the temporary arrays for internal energy and heat capacity,
and gathers identical temperatures on large grids.

Compare the two native summation routines on one thread over 16
alternating pairs after warm-up. Use 201 temperatures from 50 to 1,000 K,
evenly spaced energies from 0.0001 to 0.2 eV and squared-sine weights
normalised to sum to one. Measure peak allocations separately with
`tracemalloc`. Each timing covers the thermal sums for the whole grid.

| Oscillators | Original (ms) | Final (ms) | Original / final | Peak allocations, before / after (MB) |
| --- | ---: | ---: | ---: | ---: |
| 48 modes | 0.131 | 0.113 | 1.16× | 0.48 / 0.34 |
| 1,201 modes | 5.445 | 2.476 | 2.20× | 8.57 / 1.67 |
| 24,000 modes | 69.89 | 48.53 | 1.44× | 8.77 / 1.65 |
| 1,201 modes, each temperature repeated six times | 24.53 | 2.65 | 9.26× | 9.60 / 1.67 |

These examples gave identical sums. A separate check of 100 random
spectra including very soft and frozen modes gave a largest absolute
difference of 7.5 × 10⁻¹⁴ in the dimensionless sums. For the complete
1,201-point crystal DOS example, repeating the original ASE comparison
gave 11.49 ms for ASE and 3.49 ms for the final driver, a 3.30× ratio.
The largest Helmholtz energy difference was below 5 × 10⁻¹⁶ eV.

## Repeatability and numerical checks

Repeat the sweep on the same allocation, in fresh processes with the
same input generation, thread counts and stopping rules. The first
pass measured the drivers in stages. The second used the completed
drivers. For thermochemistry compare the final API measurements in
both passes. The ratios below use the median of each arm in each pass.

| Workload | Threads | Reference | First | Repeat |
| --- | ---: | --- | ---: | ---: |
| Cu 108 volumes, verified basis | 4 | ASE | 31.21× | 35.03× |
| Cu 108 strains, verified basis | 4 | ASE | 20.88× | 20.51× |
| Cu 32 strains, distorted full cell | 1 | ASE | 0.92× | 1.00× |
| Cu vacancy trajectory | 1 | ASE | 0.98× | 0.99× |
| Al adsorption, relaxed heights | 4 | Serial quench | 3.51× | 3.85× |
| Al fault, relaxed heights | 4 | Serial quench | 3.91× | 3.70× |
| Adaptive Cu band | 4 | ASE linked Anderson | 2.08× | 2.14× |
| Adaptive Al band | 4 | ASE linked Anderson | 2.89× | 2.81× |
| Dimer at interval three | 4 | ASE MinModeTranslate | 1.65× | 1.47× |
| Centred minimum-mode following | 4 | ASE MinModeTranslate | 1.08× | 0.94× |
| Basin hopping, cluster | 4 | Serial walkers | 2.85× | 3.62× |
| Minima hopping, surface | 4 | Serial walkers | 1.62× | 1.54× |
| Primitive Cu, 24³ mesh | 1 | ASE analysis | 124.84× | 121.23× |
| Four projected densities, 12³ mesh | 1 | ASE grouped | 18.29× | 17.17× |
| Crystal DOS, final thermal driver | 1 | ASE | 3.30× | 3.41× |

The nine four-thread full-cell scan ratios stayed above one. The two
one-thread full-cell rows above gave no consistent improvement. The
centred minimum-mode comparison changed order. Both passes used the
same host and inputs. Within each pass the two single-ended saddle
comparisons share one set of ASE timings.

The two passes reproduced the recorded relaxed-ion arrays, band
barriers and force maxima, saddle barriers and walker decisions. For the
vacancy and surface hops, all three displacement settings gave
zero unstable modes at both minima and one at the saddle. On Cu,
exclude the three translations below 0.0001 eV. The fixed layers on
the Al slab remove these translations.

### Choosing a batch size for full-cell scans

Retest the 32-atom strain and 31-atom vacancy trajectory against ASE
using the automatic limits, groups of four and 16, and single-frame
calls with skins of 0.1 or 0.5 Å. Rotate the order across 12 rounds,
then repeat for 24 rounds in a fresh process. On one thread the
automatic policy evaluated one frame at a time. Forcing groups of 16
was slower in all four median comparisons against that policy.
With a 0.5 Å skin the vacancy trajectory beat ASE in 8 of 12 and 13 of
24 rounds. On four threads the automatic trajectory evaluation beat
ASE in 10 of 12 and 23 of 24 rounds. Its median ratios were 1.06× and
1.07×. The forces matched exactly in every setting.

### Sensitivity to the phonon supercell and mesh

Check the volume dependence separately on primitive Cu and Al. Fit nine
volumes from 95% to 110% of the static equilibrium value. Use third-order
Birch–Murnaghan fits, 0.005 Å displacements and temperatures of 100, 300,
500 and 700 K. On a 24³ mesh, changing the supercell from 11³ to 13³
changed the equilibrium volume by at most 0.000102 Å³ per atom for Cu
and 0.000000057 Å³ for Al. At a 13³ supercell, changing the mesh from
16³ to 24³ changed the volume by less than 0.000019 Å³ for either metal.
These are sensitivities to two numerical settings on these cells.

## Scope

Test the actual chemical system before choosing a shortcut. Repeated
cells, symmetry, cheap eigenproblems and short searches are favourable
cases. A full-socket or accelerator run needs new measurements, including
host work, transfers, memory, convergence and final physical checks.
For those allocations see the [NEB CPU scaling](https://github.com/SMTG-Bham/TurboMACE/issues/1260)
and [CUDA and HIP](https://github.com/SMTG-Bham/TurboMACE/issues/1257)
follow-ups.
