# Quartic NVE validation on B200

The public `QuarticNVE` integrator passed all six predeclared checks on
8 of 8 trajectories lasting 48 ps. Each used a periodic, unstrained
4,096-atom diamond crystal, one MPA-0 model on CUDA in fp64, and eight
1 fs inner steps per 8 fs full-model interval. Model loading and the
common equilibration were excluded. Each timed quartic run includes
constructing the driver, fitting, CUDA capture, checking each full
interval, the observation callback and returning final outputs.

## Accuracy and time to simulate 48 ps

Excursion is peak absolute total-energy change in meV/atom. Drift is
the absolute fitted slope in meV/atom/ps. TV is the total variation
distance of normalised velocity power spectra. Native times are for
ordinary NVE at the indicated step. Each row used the same GPU for
all its arms. Nodes were shared. The table retains all results,
including three slower runs on ncr-gpu09. Compare paired times within
a job.

| Element | K | Seed | Excursion | Drift | TV | Quartic (s) | Native step (fs) | Native (s) | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Si | 300 | 3011 | 0.01883 | 0.00003 | 0.00754 | 25.02 | 1 | 106.33 | 4.25× |
| Si | 450 | 3012 | 0.02388 | 0.00056 | 0.02797 | 25.05 | 2 | 56.09 | 2.24× |
| Si | 600 | 3013 | 0.04639 | 0.00037 | 0.04329 | 24.85 | 2 | 54.66 | 2.20× |
| Ge | 600 | 3014 | 0.00896 | 0.00001 | 0.00173 | 23.14 | 2 | 47.57 | 2.06× |
| Ge | 600 | 3015 | 0.00617 | 0.00000 | 0.00189 | 23.07 | 2 | 47.65 | 2.07× |
| Si | 300 | 3016 | 0.01666 | 0.00000 | 0.00998 | 38.54 | 2 | 67.21 | 1.74× |
| Si | 450 | 3017 | 0.02099 | 0.00019 | 0.02767 | 33.27 | 2 | 69.92 | 2.10× |
| Si | 600 | 3018 | 0.04067 | 0.00024 | 0.03932 | 41.19 | 2 | 70.91 | 1.72× |

[Raw results including both full-force controls](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-quartic-nve-780.csv).

The median paired speedup was 2.08× against the native
driver at the fastest passing full-force step among 1 and 2 fs.
Considering only the 7 runs with passing 2 fs controls,
the median was 2.07×.
This compares simulated time per wall second. The potential still
requires a full evaluation at every outer endpoint. The trajectories
differ and these results do not measure single-call inference.

The matched controls ran velocity Verlet at 1 and 2 fs with a fixed
2 Å skin, checking the displacement bound before every evaluation.
Using the same 1 fs reference for all checks, 7/8 of the 2 fs
controls passed. To time the standard driver we chose 2 fs when
the 2 fs control passed and 1 fs otherwise. The native driver used
its own neighbour policy, zero initial COM velocity, no COM
projection, a log every ten steps and no trajectory callback.
The native time is a throughput comparison only. Its own sampled
energy excursion appears in the CSV. Its velocity spectrum was
not measured separately.

Median throughput was 7,853,983 atom-fs/s
for quartic integration and 3,215,019
for native. Counting one step per full-model interval gives
981,748 atom-steps/s
for quartic and 1,775,429
for native. Each quartic interval advances 8 fs.
Peak process RSS over all arms was
2,185,703,424 bytes. Peak PyTorch allocation
was 124,076,544 bytes in the quartic arm
and 25,010,176 in native. This counter
excludes native CUDA allocations.

## Checks and limits

Each run began after 512 full 1 fs steps, starting from the ideal
lattice with independent seeded Gaussian velocities rescaled to twice
the nominal kinetic energy and zero mean. The trajectory seeds were
independent of fitting. The initial schedule screen reused some of
these seeds, so this matrix includes repeat measurements of the
selected schedule. The longer trials use new seeds.

We compared total energy at every endpoint of each method and
other observables every 8 fs including both endpoints. The same
128 atoms drawn without replacement with NumPy seed 71 supplied
every spectrum. We subtracted mean velocity, applied a Hann window,
computed real FFT power, averaged over sampled components and
normalised the total to one.

| Observable | Strict bound | Maximum across quartic runs |
|---|---:|---:|
| Excursion (meV/atom) | 0.1 | 0.046393 |
| Absolute drift (meV/atom/ps) | 0.01 | 0.000564 |
| Velocity spectrum TV | 0.05 | 0.043291 |
| Relative mean temperature change | 2% | 0.0663% |
| Relative RMS displacement change | 5% | 0.6305% |
| Peak endpoint displacement (Å) | 1 | 0.827814 |

At the final quartic geometry, a separate `model.compute(atoms, skin=0)`
check found maximum absolute differences of
8.88e-16 eV/atom in energy,
1.11e-15 eV/Å in forces and
3.47e-18 eV/Å³ in stress.
These measure the final full calculation only. Splitting the integration
can change the sampled dynamics even if endpoint forces agree.

## Longer trajectories

These additional 96 ps runs use the same protocol, thresholds and
time steps with new seeds. They are excluded from the 48 ps aggregates.

| Element | K | Seed | Excursion | Absolute drift | TV | Quartic (s) | Native step (fs) | Native (s) | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Si | 450 | 13107 | 0.022172 | 0.000059 | 0.048921 | 48.23 | 1 | 208.54 | pass |
| Ge | 600 | 13108 | 0.010915 | 0.000002 | 0.032342 | 44.93 | 2 | 95.17 | pass |

The 96 ps trials used seeds outside the schedule screen.

Jobs 1015859 and 1015860 used `--ps 96` on separate B200 nodes.

## Schedule selection

An earlier [screen of alternative schedules](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-quartic-nve-780-screen.csv)
on the same model used [`bench/quartic_mts.py`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/quartic_mts.py)
at e93e3ea8, with the 050d4551 runtime and identical thresholds. In the 48 ps
Si 300 K trajectory with seed 3011 the 8/2 fs split failed the
spectral test at TV 0.05349. The 8/1 fs split gave 0.00754 in
24.25 seconds. A 4/1 fs split reached 0.00206 in 40.60 seconds.
The screen also includes an 8/1 fs harmonic split. Five of six
4,096-atom silicon controls failed an energy or spectrum check.
The harmonic split was faster on the passing silicon seed 3016.
The 4,096-atom Ge harmonic control passed. The CSV also includes
alternative schedules for which reference data came from another
job. Use those comparisons for accuracy. Timings between those
jobs are indicative.

The 512-atom controls explain the narrow qualification. At 600 K
the 8/2 fs Si and Ge trajectories failed the spectral criterion
over 60 ps. In carbon, the 4/0.25 fs schedule at 600 K failed
both energy and spectrum over 48 ps. Shortening the interval to
2 fs reduced excursion from 0.11629 to 0.01148 meV/atom and spectral
TV from 0.06081 to 0.03351 on the same seed. The qualification
excludes these smaller systems, other models,
strained crystals, liquids, higher temperatures, transport
properties and arbitrary run lengths.

## Diamond carbon follow-up

We tested four new seeds at 512 atoms with MPA-0 in CUDA fp64 on
Baskerville B200. All three methods used a 0.25 fs step for their
inner or full reference integration. Each trajectory lasted 48 ps.
The harmonic and quartic splits received full-force corrections at
the same outer interval. We used the six limits above unchanged.
TV is the velocity spectrum distance to full 0.25 fs Verlet.

| K | Seed | Outer (fs) | Quartic excursion (meV/atom) | Quartic TV | Harmonic TV | Quartic (s) | Full (s) | Quartic result |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 300 | 15931 | 4 | 0.021194 | 0.003744 | 0.237244 | 39.95 | 224.43 | pass |
| 300 | 15932 | 2 | 0.007598 | 0.000627 | 0.061833 | 57.15 | 224.39 | pass |
| 600 | 15933 | 2 | 0.019583 | 0.033272 | 0.116040 | 57.12 | 224.42 | pass |
| 600 | 15934 | 2 | 0.016275 | 0.027216 | 0.112355 | 57.29 | 225.03 | pass |

All four quartic trajectories passed. The harmonic splits ran faster
but all four missed the 0.05 spectrum bound. Three also exceeded the
energy excursion bound. At 600 K, both new seeds passed with a 2 fs
outer interval, consistent with the earlier 2 fs result on seed 3002.
The earlier 4 fs failure at that temperature still rules out using
the longer interval unconditionally. The 300 K trials have different
seeds, so their difference cannot be attributed solely to the interval.

[Full carbon measurements](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-carbon-780.csv) include fitting,
integration and list setup costs, process peak RSS and peak PyTorch
allocation across arms. The timers exclude the common initial
equilibration and model loading. Each row compares three arms on the
same GPU. The full reference ran through the benchmark's Python
Verlet loop. These timings do not establish a speedup over native MD.

To reproduce the three relevant arms of jobs 1016027, 1016029,
1016030 and 1016031, check out b884fcb5, which still has this driver,
and run `python -m bench.quartic_mts --experimental
--model mpa0.tmace --element C --repeat 4 --fine --controls
--inner-fs 0.25 --sample-fs 8 --ps 48` with `--temperature`, `--seed`
and `--outer-fs` from the table. The jobs ran only the reference,
quartic and matched harmonic arms from the shared routine, in that
order on odd seeds and reversed on even seeds. The CSV labels the
matched harmonic arm `harmonic`. Carbon remains outside the public
driver.

## Reproduction

Use Baskerville B200, CUDA 13.3, fp64 and the MPA-0 export with SHA-256
`786188bd874031ee8b2ac45c24af2403a2c1cc11db116940eb0ba34f61696c7f`.
Run one command per table row with the corresponding element,
temperature and seed. The control order reverses on alternate seeds.
The native driver always runs last.

```bash
python -m bench.quartic_validation --model mpa0.tmace \
    --element Si --temperature 300 --seed 3011 --ps 48
```

For the schedule screen, check out b884fcb5 and use
`python -m bench.quartic_mts --experimental` with the same model, element,
temperature, seed and duration. Specify `--sample-fs 8`, `--repeat 4` or
`--repeat 8` and the CSV's quartic `step` and `inner_fs` as `--outer-fs`
and `--inner-fs`.
Use `--fine` for carbon and `--controls` to include the matched
harmonic split. The screen used the same routines separately to
reuse full-force references for alternative schedules.

The diagnostics tests in `tests/bench/test_quartic_validation.py`
passed in job 1015866. Jobs 1015840–1015847 used one GPU each. The CUDA extension SHA-256 was
`db635abde16935cda8ce59cb2367bfe38d69cb800232b94a420be1fc012f600a`.
