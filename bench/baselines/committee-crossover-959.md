# Trained committee crossover

Use the compiled mean only when a mean suffices. Per-member values,
variance and force-deviation stopping require the committee. With a stop
limit, both committee modes deliberately evaluate every member.

## Reproduction

Run from the repository root with a trusted six-head MACE-MH-1 checkpoint
and the single-head OMAT-0 medium export. The preparation step reads the
checkpoint with PyTorch pickle loading enabled. Use a fresh output directory.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m bench.committee_trained_mean macemh1model --mode prepare --cache data --omat omat.tmace
for device in cpu cuda; do
  for width in 0 1 2 3 4; do
    set -- --device "$device" --width "$width" --cache data --omat omat.tmace
    TM_DETERMINISTIC=1 python -m bench.committee_trained_mean "$@" --mode validate --steps 8
    other=affine
    if [ "$width" = 0 ]; then other=mean; fi
    for mode in direct "$other"; do
      python -m bench.committee_trained_mean "$@" --mode "$mode" --steps 32 --calls 30 --repeats 3
    done
  done
done
```

Width zero uses all six trained MH-1 heads. The other widths count
independent scalar coefficients fitted to the first OMAT energy readout.
Five bootstrap fits use the same atom resamples at each width. The labels
come from the MH-1 OMAT-PBE task on eight pairs of randomly perturbed Si and
Cu unit cells. Fits use exact radial functions, a ridge penalty of 1e-4 and
a held-out evaluation batch. This isolates the cost of changing affine
dimension with the same trunk. The training targets are model predictions.
The [earlier study](committee-affine-2026-12-16.md) used DFT phonon forces.

Each timing process starts with programs in host memory. Setup includes
loading the engines and any compilation of the mean or certification of
the basis. The first call includes lazy preparation. For a warm call, the
batch contains eight Si atoms and four Cu atoms in separate periodic cells.
Screening uses eight different pairs. Both request energy, forces, stress
and site energies. Report the median of three batches of 30 calls and
the spread of those three means. Each NVE sample starts a new 32-step
trajectory with both structures, timestep 0.25 fs, initial temperature
150 K, logging and recording coordinates every step. The first trajectory
includes MD initialisation. Timings use synchronised wall time. RSS is the
Linux process high-water mark, including the input programs.

Validation uses the same mixed batch in fp64, both head orders for the
compiled mean, and fourth-order finite differences in one coordinate and
one normal strain. For each fit, record the certified basis and intercept
actual member calls outside the timer to identify dynamic fallback.
At limits one floating-point step below, equal to and above the direct
trajectory's peak force deviation, compare failure flags, step counts and
final positions. Enable deterministic CUDA for these adjacent limits.
Independent runs on the default CUDA path can differ by several last
digits of force deviation, even with a full-rank direct committee.

## Timing results

Tested the study at `09e3844670513b3a2fadfa88a15c466df208c7c2` with engine
sources at `b6dea54937a6a149bf0487e06f95fd1d1d5ca34e`. Time values run
from direct to compiled mean (MH-1) or direct to affine (fitted widths 1–4).
Screens/s counts structures. Sampled GPU peak comes from polling the running
process with `nvidia-smi` at 50 ms intervals. Brief peaks may be missed.
The [samples](committee-crossover-959.csv) include every timing block.
GPU tests used shared nodes. First-call times include lazy initialisation
and depend on cache state, which was allowed to persist between runs.

| Device | Case | Setup (ms) | First (ms) | Warm (ms) | Warm speedup | Screens/s | NVE (ms) | Peak RSS (MiB) | Sampled GPU peak (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | MH-1 | 234 → 258 | 24139 → 4052 | 255.324 → 40.308 | 6.33× | 9.6 → 59.2 | 8144.9 → 1328.7 | 2795 → 1307 | — |
| CPU | 1 | 1378 → 1435 | 9270 → 3714 | 65.308 → 26.351 | 2.48× | 31.6 → 79.8 | 2194.5 → 880.3 | 2217 → 1539 | — |
| CPU | 2 | 1403 → 1447 | 9314 → 5539 | 65.867 → 39.313 | 1.68× | 31.5 → 52.9 | 2217.4 → 1310.8 | 2218 → 1761 | — |
| CPU | 3 | 1407 → 1459 | 9228 → 7450 | 65.387 → 52.146 | 1.25× | 31.6 → 39.6 | 2197.5 → 1731.4 | 2218 → 1990 | — |
| CPU | 4 | 1419 → 1419 | 9267 → 9248 | 65.338 → 65.130 | direct | 31.5 → 31.7 | 2208.3 → 2144.3 | 2217 → 2219 | — |
| A100 | MH-1 | 712 → 515 | 9135 → 796 | 8.914 → 1.822 | 4.89× | 1150.4 → 4635.7 | 203.6 → 42.2 | 1746 → 1438 | 3292 → 1054 |
| A100 | 1 | 317 → 316 | 3100 → 1249 | 4.478 → 2.340 | 1.91× | 2443.6 → 4158.6 | 69.3 → 46.6 | 1492 → 1499 | 3006 → 2834 |
| A100 | 2 | 282 → 306 | 3013 → 1847 | 4.371 → 3.203 | 1.36× | 2449.4 → 3114.6 | 69.4 → 54.5 | 1496 → 1498 | 2744 → 2708 |
| A100 | 3 | 318 → 341 | 3748 → 2665 | 4.464 → 4.018 | 1.11× | 2398.0 → 2610.1 | 70.1 → 61.8 | 1488 → 1496 | 2744 → 2868 |
| A100 | 4 | 283 → 340 | 3016 → 3082 | 4.477 → 4.409 | direct | 2431.4 → 2423.4 | 69.7 → 70.0 | 1493 → 1494 | 2744 → 2744 |
| B200 | MH-1 | 473 → 288 | 5321 → 420 | 6.767 → 1.306 | 5.18× | 1704.1 → 7376.9 | 163.5 → 32.4 | 2298 → 1923 | 3946 → 1308 |
| B200 | 1 | 269 → 277 | 233 → 109 | 3.150 → 1.624 | 1.94× | 3403.9 → 6262.1 | 51.2 → 37.5 | 2031 → 1932 | 3326 → 3268 |
| B200 | 2 | 255 → 268 | 229 → 150 | 3.179 → 2.187 | 1.45× | 3391.5 → 4746.3 | 50.9 → 43.6 | 2032 → 1930 | 3326 → 3288 |
| B200 | 3 | 261 → 268 | 232 → 189 | 3.143 → 2.768 | 1.14× | 3414.1 → 3858.6 | 50.6 → 47.6 | 2033 → 1932 | 3326 → 3306 |
| B200 | 4 | 261 → 272 | 231 → 230 | 3.176 → 3.137 | direct | 3413.6 → 3430.4 | 50.9 → 50.5 | 2032 → 2032 | 3326 → 3326 |
| B200 reversed | MH-1 | 350 → 292 | 4407 → 454 | 6.796 → 1.312 | 5.18× | 1706.7 → 7380.3 | 160.3 → 31.7 | 2298 → 1921 | 3946 → 1308 |
| B200 reversed | 1 | 257 → 283 | 235 → 162 | 3.188 → 1.648 | 1.94× | 3402.9 → 6198.1 | 52.1 → 38.4 | 2035 → 1929 | 3446 → 3268 |
| B200 reversed | 2 | 258 → 272 | 232 → 155 | 3.141 → 2.213 | 1.42× | 3421.0 → 4736.0 | 51.9 → 44.0 | 2031 → 1929 | 3446 → 3288 |
| B200 reversed | 3 | 257 → 277 | 234 → 193 | 3.176 → 2.784 | 1.14× | 3409.0 → 3877.8 | 52.1 → 47.3 | 2032 → 1931 | 3446 → 3306 |
| B200 reversed | 4 | 255 → 270 | 234 → 236 | 3.184 → 3.187 | direct | 3407.2 → 3421.9 | 52.2 → 52.1 | 2034 → 2032 | 3326 → 3326 |

## Choosing a path

For a mean alone, compiling the six trained heads saved time from the
first computation including setup on every tested device. The A100 warm
calls ranged from 8.902–8.929 ms directly and 1.820–1.832 ms compiled.
Screening improved from 1,150 to 4,636 structures/s. Median NVE throughput
rose from 1,886 to 9,093 atom-steps/s (384 atom-steps per trajectory).
No member or variance request was sent through the compiled mean.

For member outputs, the fitted two-, three- and four-member bases all
beat five direct evaluations on warm calls. At four members the two
B200 timing orders saved 11.9% and 12.3%. At five, certification already
chose direct evaluation. There is no consistent loss from using a
certified four-member basis here that would justify excluding it.

Including lazy preparation, the first call already recovered the setup
cost for widths one through three. When comparing only the engine setup
difference against the median warm saving, the break-even counts are
2, 2 and 4 calls on CPU, 0, 21 and 53 on A100 and 5–17, 13–15 and 20–51
on B200. These estimates round up and use zero when setup itself was
cheaper. The initialisation costs are particularly noisy. The B200 ranges
show the two run orders. Do not assume the same crossover on another
checkpoint or batch size.

For a **single short trajectory**, check first-run MD time separately.
For the first A100 NVE trajectory after the inference benchmarks, width
one took 226 ms directly and 2,004 ms with affine reconstruction. Widths
two and three took 329 → 1,385 ms and 215 → 785 ms. Subsequent trajectories
were faster with reconstruction in all three cases. The excess first-run
cost would take roughly 79, 71 and 69 further trajectories to recover at
the observed median saving. On B200 the first two widths recovered that
cost in four to five further trajectories. With just one A100 job, these
observations support reporting the startup penalty separately and keeping
the direct default. The experiment does not identify its cause.

## Accuracy

Both orders of the six trained heads agreed with the sequential mean
within 7.28e-12 eV for the energy, 1.82e-12 eV for site energies,
2.00e-15 eV/Å for forces and 9.37e-17 eV/Å³ for stress. Finite
differences differed by at most 2.42e-8 eV/Å in the force component and
1.91e-8 eV in the strain derivative. Across all five committees, the
largest position difference after eight integration steps was 1.74e-18 Å.

The table shows the maximum absolute errors over all fitted cases and
devices on the held-out batch. Energy is measured in eV, force in eV/Å
and stress in eV/Å³. Variances use the squared units.

| Output | Mean | Members | Variance |
| --- | ---: | ---: | ---: |
| Energy | 7.105e-15 | 7.105e-15 | 4.215e-16 |
| Site energies | 8.882e-16 | 1.776e-15 | 1.279e-17 |
| Forces | 4.441e-16 | 1.332e-15 | 1.874e-18 |
| Stress | 2.429e-17 | 4.510e-17 | 1.673e-20 |

The five-member fits selected zero-based indices [0, 4], [0, 1, 4] and
[0, 2, 4, 1] for widths one to three on every device. Spies recorded
only those evaluations. At width four all five members ran directly.
The maximum force-deviation difference was 2.125e-16 eV/Å. For all 12
adjacent-threshold checks on each device, both modes stopped Si only
below the peak. Cu always finished. The direct and affine stop checks
used identical final positions under deterministic CUDA and on CPU.

An earlier B200 validation (1020396) with ordinary reductions failed
strict equality even for the full-rank direct case. At one floating-point
step from the threshold, a tiny change in summation order can change a
decision. Production users needing reproducible decisions at this scale
should use deterministic CUDA. No tolerance or runtime default changed.

## Provenance

The source checkpoints have SHA-256
`a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47`
(MH-1) and `3a099c99b58620e533abd237e7bac46faba9dcdc68103fde34478ea832582776`
(OMAT export). Baskerville job 1020313 prepared the inputs. Jobs
1020395 and 1020408 checked CPU and B200 outputs. The CPU timings came
from 1020418 (five array tasks, one thread per task) and the B200 timings
from 1020417 and 1020433. The latter ran the candidate first.
BlueBEAR jobs 64982249 and 64982320 checked and timed the same programs
on an A100-SXM4-80GB. The CPU and B200 validation jobs ran the same
validation functions before the timing CLI was appended.
The regression run 1020438 passed all 15 benchmark and committee tests.
