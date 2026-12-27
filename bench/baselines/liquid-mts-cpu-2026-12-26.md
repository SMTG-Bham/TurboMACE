# Conservative inner forces for liquid time stepping

The #1021 CPU screen found a useful range of outer steps for a fitted
pair model. The upfront cost exceeded every saving on these short runs.
The results are a reason to test longer trajectories, with no change
to the production MD or crystal drivers.

## Saved data

I used MACE-MP-0b2 small in fp64 on one Linux CPU thread. Each system
had two training trajectories and two held out. Every trajectory
started from a fresh configuration and used its own seed for both
geometry and GJF noise. The temperatures are thermostat targets.

| System | Atoms | Training K | Held-out K | Sample period | Cutoff |
| --- | ---: | ---: | ---: | ---: | ---: |
| Water | 24 | 320, 400 | 280, 365 | 0.5 fs | 3 Å |
| Aluminium | 32 | 1800, 2200 | 1600, 2000 | 2 fs | 4 Å |

Use seeds 1021, 1032, 1043, 1054 in column order. Water used
`bench.pimd.water_box(8, seed)`. Aluminium used a 2 × 2 × 2 repeat
of a conventional 4.22 Å fcc cell with ASE `rattle(0.11, seed=seed)`.
Every run used periodic fixed cells, `NVT(GJF(0.025))`, `noise="hash"`
and the sample period as timestep. Discard 800 steps and save the next
512 positions and the final velocities. Re-evaluate each frame for
force labels using `compute(atoms, forces=True, stress=False)`.
The cells, runs and temperature samples are small. In particular the
short hot aluminium trajectories cannot establish equilibrium melting
or the long-time diffusion coefficient.

## Held-out forces and cost

The inner model used 32 cubic force spline intervals per element pair.
The loss assigned weight 1 to Cartesian forces and 4 to consecutive
changes, never differencing across a trajectory boundary. For water run

```sh
turbomace bench liquid-mts --train water-1021.npz water-1032.npz \
  --test water-1043.npz water-1054.npz --cutoff 3 --model mp0b2-small.tmace \
  --output bench/results/water --ratios 2 3 4 5 6 8 \
  --nve-fs 480 --inner-fs 0.5 --full-ratios 1 2 3
```

Repeat with `--hydrogen-mass 4.032 --inner-fs 1 --ratios 2 3 4 5 6`
and a separate output directory. For Al use the corresponding files,
`--cutoff 4 --nve-fs 960 --inner-fs 2 --full-ratios 1 2 3 4
--ratios 2 3 4 6 8 10`. The [benchmark guide](../README.md#screen-a-liquid-force-split)
describes the NPZ format.

| Held out | Full / residual RMS | Residual 99.9% / max | Change RMS ratio | Lag-one correlation | Power ratio at m = 4 | Full / inner ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Water 280 K | 0.690 / 0.208 | 0.787 / 0.996 | 0.128 | 0.987 | 0.0276 | 14.97 / 0.127 |
| Water 365 K | 0.790 / 0.234 | 0.974 / 1.379 | 0.129 | 0.985 | 0.0255 | 15.17 / 0.134 |
| Al 1600 K | 0.753 / 0.068 | 0.243 / 0.324 | 0.074 | 0.991 | 0.0112 | 11.78 / 0.156 |
| Al 2000 K | 0.958 / 0.084 | 0.306 / 0.416 | 0.065 | 0.991 | 0.0107 | 12.21 / 0.180 |

Forces are Cartesian components in eV/Å, tails are absolute values.
Both ratios compare residual to full force, with power summed above
the outer Nyquist frequency. When the change weight was zero the power
ratios rose to 0.0328, 0.0297, 0.0160 and 0.0149 respectively. Times
are medians over 64 calls including energy. At m = 4 the model-call
bound was 3.78–3.87 times the throughput at the inner step. The energy
drift results below limit which steps are useful.

## NVE rejection checks

Each arm started at the final held-out state with translation removed.
Repartitioning preserved total mass and kinetic energy. All comparisons
use the same masses as their reference. For m = 1, positions after the
first 12 steps agreed with native Verlet within 9 × 10⁻¹⁶ Å.

Before the sweep I set these rejection thresholds for either trajectory.

- Maximum energy excursion 2 meV/atom for water or 5 for Al, with
  an early abort at 20. Absolute linear drift 0.5 meV/atom/ps.
- Relative mean temperature change 5%. Total variation 0.15 between
  normalised, Hann-windowed velocity spectra, with frequency bins
  of 0.025 fs⁻¹ for water and 0.01 fs⁻¹ for Al. Compare the reference
  sampled at the same endpoints, and check inner position increments
  as well for split runs.
- Maximum difference of 0.05 in the empirical distribution functions
  of minimum-image pair distances. Mean squared displacement of O or Al
  over the final quarter within 50% or 0.2 Å², whichever is larger.
  This is a short-time displacement check.

| System | Reference step | Direct steps tested | Split outer steps tested | Largest passing direct / split step | Max absolute split drift there |
| --- | ---: | --- | --- | ---: | ---: |
| Water | 0.5 fs | 0.5, 1, 1.5 | 1, 1.5, 2, 2.5, 3, 4 | 0.5 / 1 fs | 0.353 |
| Water, H at 4.032 u | 1 fs | 1, 2, 3 | 2, 3, 4, 5, 6 | 1 / 2 fs | 0.284 |
| Aluminium | 2 fs | 2, 4, 6, 8 | 4, 6, 8, 12, 16, 20 | 6 / 8 fs | 0.150 |

All times in the sweep are in fs. Water crossed the abort threshold
at 3 and 4 fs on both starts. With repartitioning the 3 fs split
missed the drift test on one start. On Al both 12 fs split runs
missed the drift test. The short trajectories make slope estimates
noisy, particularly near a threshold.

## Wall time at the passing steps

For each valid pair above I repeated the two runs in both orders on
each initial state. Times are the mean of the four runs, each covering
0.48 ps for water or 0.96 ps for Al. The direct control uses native
`MD`. Both include setup, all force calls and trajectory collection in
memory. The fit and label costs below are charged to the split alone.

| System | Native / split seconds | Native / split ps per wall s | Split with setup, ps per wall s | Projected break-even | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Water | 16.14 / 7.99 | 0.0297 / 0.0601 | 0.00573 | 4.5 ps | 583 MiB |
| Water, H at 4.032 u | 7.12 / 3.70 | 0.0674 / 0.1296 | 0.00604 | 10.6 ps | 584 MiB |
| Aluminium | 2.28 / 1.66 | 0.421 / 0.578 | 0.0141 | 103 ps | 522 MiB |

Generating both training trajectories and recomputing their labels took
74.89 s for water and 65.36 s for Al. Fitting took 0.88 and 0.85 s.
Break-even divides that combined cost by wall time saved per simulated
ps. It assumes constant throughput and reuse of the same fit.
Process RSS includes both methods. Model loading, disk I/O, offline
analysis and validation sweeps are outside the production comparison.
The timing runs reproduced the original energy traces within
1.2 × 10⁻¹³ eV. None reached the projected break-even length.


## Recheck the saved trials

The `--assess` command applies the thresholds above to each start and
keeps a ratio only if every start passes. It uses the same endpoint times
for temperature, velocity spectra, pair distances and mean squared
displacement. For the split method, the spectrum of successive position
increments also tests oscillations between the outer samples.

```bash
turbomace bench liquid-mts --assess bench/results/water --starts 2 --duration-fs 480 --output water.json
```

On 27 December I checked the 54 saved direct and split trials, using
the original arrays in the current NPZ field layout. These earlier runs
have no embedded study hash. The largest passing steps were unchanged.
The values below are maxima over the two starts for each largest passing
split. Spectrum columns give total variation. The last column compares
minimum-image pair-distance distributions.

| System | Outer step (fs) | Absolute drift (meV/atom/ps) | Relative temperature error | Endpoint spectrum | Inner spectrum | Distance CDF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Water | 1 | 0.353 | 0.00301 | 0.00439 | 0.00510 | 0.00127 |
| Water, H at 4.032 u | 2 | 0.284 | 0.00206 | 0.00178 | 0.00214 | 0.00102 |
| Aluminium | 8 | 0.150 | 0.01751 | 0.00182 | 0.00167 | 0.00347 |

On water, 1.5 fs with ordinary masses and 3 fs with repartitioning
passed the first start and missed the drift limit on the second.
On aluminium the 12 fs split missed drift on both. In a separate 60 fs
water check with the same training files and starts, even the 1 fs
split failed the slope test on both starts. The slope depends on the
observation window. Keep the declared duration fixed when comparing
methods and validate long runs independently.
