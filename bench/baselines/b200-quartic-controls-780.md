# Quartic NVE controls on germanium and carbon

Baskerville, 16 December 2026. These measurements concern an opt-in
integrator for periodic diamond crystals. They do not change production
MD or inference. The [earlier screen](b200-quartic-transfer-780.md)
used Ge up to 600 K for 48 ps. It rejected carbon at 300 K even with a
0.5 fs inner step. This follow-up extends Ge to 96 ps and 900 K in
separate tests, halves the carbon inner step again and compares against
harmonic splits with equally infrequent full corrections.

## Which cases benefit?

- **Carbon, 512 atoms at 300 K.** With MPA-0 and 4 fs full corrections,
  reducing the inner step from 0.5 to 0.25 fs took the spectral distance
  from 0.1231 to 0.0021 on seed 2506. Seed 2906 confirmed the result
  at 0.0022. On both seeds the 4/0.25 fs trial passed, including the
  0.1 meV/atom energy criterion. It ran 5.34–5.55× faster than full
  0.25 fs Python Verlet including fitting. The faster 0.5 fs full
  controls failed the spectral check. Even the matched 4/0.25 fs
  harmonic approximation failed both energy and spectral checks on
  seed 2906. The 2/0.25 fs quartic run reduced the excursion further
  at a cost of 12.6 additional seconds per 36 ps on seed 2506.
- **Carbon, 512 atoms at 600 K.** MPA-0 with 4/0.25 fs passed the
  36 ps check in 31.09 seconds, compared with 168.51 for full
  0.25 fs Verlet. Across the three passing MPA-0 4/0.25 fs cases at
  300 K and 600 K the speedup was 2.49–2.59× against the native
  0.5 fs driver. Using MP-0 medium at 600 K, even 2/0.25 fs failed
  both energy (0.1871 meV/atom) and TV (0.0911). Its earlier 4/0.5 fs
  run on the same seed had an excursion of 37.18 meV/atom.
  The runs differ in both intervals and cannot isolate their effects.
- **Germanium, 4,096 atoms.** The 8/2 fs quartic trials at 600 K
  for 96 ps and 750 K for 72 ps ran 2.75× and 2.61× faster than
  standard 2 fs MD. Both passed. A comparison only with a harmonic
  4/1 fs split overstates the advantage of a quartic fit. On a third
  trajectory at 600 K, the harmonic method also passed with 8 fs
  full corrections and saved 15.5% over the quartic time.
- **Germanium, 512 atoms.** At 750 K, changing 8/2 to 8/1 fs reduced
  the spectral discrepancy from 0.0731 to 0.0528, still above 0.05.
  The 4/1 fs quartic trial passed. It took 20.42 seconds against
  34.67 for the passing full 1 fs reference. The faster 2 fs full
  comparison failed the spectrum check. The perturbation of the full
  reference at 750 K yielded TV 1.11e-7 on this seed. At 900 K none
  of the three quartic intervals passed all checks. The Ge cells of
  different sizes have different seeds, so these data cannot isolate
  a size effect.

## Direct comparison at the same 8 fs correction interval

We repeated both long Ge cases on 4,096 atoms with one GPU per case
and the same seeds as the main table. The wall time includes setup.
These [paired repeats](b200-quartic-controls-780-matched.csv)
use the benchmark's full 1 fs reference, quartic 8/2, harmonic 8/2 and
harmonic 8/1. The smaller set of arms allows a direct comparison on the
same GPU. Reproduce the four arms with `--mode compare --controls`,
using seeds 2512 and 2901 respectively. Energy and TV have the same
meaning as below.

| Job | K | ps | Method (fs) | Seconds | Energy | TV | Checks |
|---|---:|---:|---|---:|---:|---:|---|
| 1015694 | 600 | 96 | Harmonic 8/1 | 32.76 | 0.0273 | 0.0463 | pass |
| 1015694 | 600 | 96 | Harmonic 8/2 | 32.76 | 0.0399 | 0.0505 | tv |
| 1015694 | 600 | 96 | Quartic 8/2 | 37.59 | 0.0382 | 0.0401 | pass |
| 1015694 | 600 | 96 | Full 1 | 212.49 | 0.0098 | 0.0000 | pass |
| 1015693 | 750 | 72 | Harmonic 8/1 | 24.50 | 0.0365 | 0.0385 | pass |
| 1015693 | 750 | 72 | Harmonic 8/2 | 24.50 | 0.0549 | 0.0390 | pass |
| 1015693 | 750 | 72 | Quartic 8/2 | 28.41 | 0.0372 | 0.0416 | pass |
| 1015693 | 750 | 72 | Full 1 | 159.82 | 0.0105 | 0.0000 | pass |

For these long Ge inputs, choose harmonic 8/1 fs first when screening
more seeds. It passed both checks, saving 12.8% and 13.8% over quartic
8/2 fs at 600 and 750 K respectively. The 96 ps harmonic 8/2 run missed
the spectral limit (0.050515). The finer harmonic inner step costs
almost nothing extra because the composed map runs once per correction.
This conclusion does not extend to the carbon runs.

## Trajectory results

Each row gives a single setup and seed. Repeated seeds at the same
temperature and size are paired comparisons. K denotes the target, not
the measured time average. The split is the full correction interval
followed by the inner step in fs. Energy is the largest excursion from
initial total energy per atom, in meV. TV is the total variation distance
between the trial and full-reference velocity spectra. An em dash
indicates that the trajectory cannot support a speed claim.

| Job | Crystal | K | ps | Seed | Split | Energy | TV | Checks | vs driver | vs fastest passing comparison |
|---|---|---:|---:|---:|---|---:|---:|---|---:|---:|
| 1015542 | Ge 4096 | 600 | 96 | 2512 | 8/2 | 0.0382 | 0.0401 | pass | 2.75× | 1.72× |
| 1015563 | Ge 4096 | 600 | 48 | 2904 | 8/2 | 0.0321 | 0.0238 | pass | 2.52× | 0.85× |
| 1015543 | Ge 4096 | 750 | 72 | 2901 | 8/2 | 0.0372 | 0.0416 | pass | 2.61× | 1.70× |
| 1015544 | Ge 512 | 750 | 72 | 2902 | 8/2 | 0.0358 | 0.0731 | fail | — | — |
| 1015564 | Ge 512 | 750 | 72 | 2902 | 8/2 | 0.0358 | 0.0731 | fail | — | — |
| 1015625 | Ge 512 | 750 | 72 | 2902 | 8/1 | 0.0192 | 0.0528 | fail | — | — |
| 1015672 | Ge 512 | 750 | 72 | 2902 | 4/1 | 0.0094 | 0.0449 | pass | 0.82× | 1.70× |
| 1015545 | Ge 512 | 900 | 72 | 2903 | 8/2 | 0.1478 | 0.0669 | fail | — | — |
| 1015626 | Ge 512 | 900 | 72 | 2903 | 8/1 | 0.0489 | 0.0620 | fail | — | — |
| 1015673 | Ge 512 | 900 | 72 | 2903 | 4/1 | 0.0818 | 0.0685 | fail | — | — |
| 1015552 | C 512 | 300 | 36 | 2506 | 4/0.25 | 0.0268 | 0.0021 | pass | 2.59× | 5.55× |
| 1015553 | C 512 | 300 | 36 | 2506 | 2/0.25 | 0.0076 | 0.0005 | pass | 1.84× | 3.95× |
| 1015565 | C 512 | 300 | 36 | 2906 | 4/0.25 | 0.0203 | 0.0022 | pass | 2.49× | 5.34× |
| 1015645 | C 512 MP-0 | 600 | 36 | 2507 | 2/0.25 | 0.1871 | 0.0911 | fail | — | — |
| 1015644 | C 512 | 600 | 36 | 2910 | 4/0.25 | 0.0496 | 0.0348 | pass | 2.54× | 5.42× |

The [trajectory CSV](b200-quartic-controls-780.csv) gives all arms,
including raw wall times, atom-fs per wall second, peak memory, fit time,
the residual force screen and full precision diagnostics. Each Slurm
allocation used one B200 on a shared node, with all comparisons for
that row on the same GPU. Even and odd seeds reverse the arm order.
The comparison times include graph setup, fit, capture and propagation.
All arms use the same input velocities and 512-step 1 fs full-model
equilibration. Common equilibration, model load, the 1,024 fs held-out
residual screen and offline processing are outside propagation timings.

The driver ratio uses the standard TurboMACE NVE run with its own
neighbour policy and sampled energy logging. It measures throughput.
The matched Python comparison selects the fastest arm passing every
check from full Verlet, its fine reference and the available harmonic
splits. It excludes the deliberately perturbed reference. This set of
controls differs across rows. Only rows marked `controls=True`
include harmonic updates matched to the quartic correction interval.
Ratios divide each control's wall time by the quartic wall time.
A ratio below one favours the control.
The separate long Ge repeats above add matched harmonic controls
that were absent from the first and third rows of this table.

## Checks

All models used fp64 and a 6 Å cutoff. Runs used MPA-0 except for
the MP-0 medium carbon check (1015645). Ge and C use conventional
cell lengths 5.658 and 3.567 Å respectively. Each trajectory keeps
the positions within 1 Å of the original lattice at every full-model
endpoint, required for the fixed list with 2 Å skin. The directional
derivative check requires an error below 1e-6. A fit uses the original
512-atom protocol, independent of the test seed. Ge uses a 1 fs reference
and 2 fs full controls. C uses a 0.25 fs reference and 0.5 fs full
controls. The usual harmonic split is 4/1 fs. The additional harmonic
arms fold multiple inner updates into one Fourier-space map, with the
same outer and inner intervals as the quartic trial and a second version
at the reference inner interval when different.

We retained the pre-existing acceptance criteria. Both reference and
quartic must stay below 0.1 meV/atom excursion and 0.01 meV/atom/ps
absolute fitted drift. Temperature and RMS displacement must agree
with the reference within 2% and 5%. The spectrum uses the same 128
sampled atoms at 8 fs spacing and a Hann window. TV must be below 0.05.
The extra full reference displaces two atoms by opposite 1e-10 Å
increments after equilibration to check sensitivity to initial conditions.
This control cannot change the pass threshold. These are limited NVE
diagnostics. No claim is made for diffusion, transport or liquids.

## Force and interval costs

Job 1015599 used eight warm calls and six blocks of 64 operations per
measurement, alternating measurement order. These medians use the same
equilibrated state for each call. The inner force uses CUDA event timing
for one captured GPU evaluation. The outer call uses wall time to return
full energy and forces to the host. The interval includes transfers and
the complete propagation between full kicks, excluding the outer call.
The setup costs are included in the trajectory results above.
[Per-block measurements](b200-quartic-controls-780-cost.csv).

| Crystal | K | Split (fs) | Inner force (µs) | Outer call (µs) | Interval (µs) |
|---|---:|---|---:|---:|---:|
| Ge 4096 | 600 | 8/2 | 116.8 | 2115.8 | 695.9 |
| Ge 512 | 750 | 8/2 | 92.3 | 462.0 | 545.1 |
| C 512 | 300 | 4/0.25 | 106.5 | 1148.1 | 1923.4 |
| C 512 | 300 | 2/0.25 | 106.6 | 1147.7 | 1049.7 |

## Reproduce

Use the model hash in the CSV and the benchmark on the research branch.
Run the modes separately on the same GPU. An unsuccessful comparison
writes its diagnostics before returning a nonzero status.

```bash
for mode in screen driver compare cost
do
    python -m bench.quartic_mts --experimental --model mpa0.tmace \
        --element Ge --repeat 8 --temperature 600 --seed 2904 \
        --outer-fs 8 --inner-fs 2 --ps 48 --sample-fs 8 \
        --controls --mode "$mode"
done
```

Use `--repeat 4` for 512 atoms. For the finer carbon runs use
`--fine --element C` with the listed timestep settings. Omit
`--controls` on rows without the additional controls.

The dedicated CUDA benchmark and CLI suite passed 52 tests in job
1015599. The checks include exact harmonic composition at multiple
strides, CUDA graph reversal for 1 to 32 steps and the opt-in
argument guards. The CUDA extension came from the prior transfer study
with SHA-256 `fae686133736d7320c22523ba5a875e0042cfc00ce196c2422f59cbdeb71808b`.
