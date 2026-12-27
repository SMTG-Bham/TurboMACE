# PLUMED on the CPU, 26 December 2026

These are short qualification runs on a shared Linux VM reporting an AMD EPYC
9V74. Each process used one pinned core, one engine thread, one PyTorch thread
and one PLUMED thread. Python 3.12.14, PyTorch 2.8.0+cpu, PLUMED 2.10.2
with OPES and MPI, binding 2.10.0, and TurboMACE's optional C++ context.
Processes shared the host. The timings are too noisy to rank small differences
or evaluate a 3% performance gate. No GPU results are inferred here.

## Per-step cost of the bias

One isolated water per independent walker. Median µs per batch step for
eight beads across three repetitions of 160 steps after 20 warm-up steps.
Setup, model calls and the step-zero check are excluded.

| Walkers | Device distance | Python | C++ | Python with PRINT every step |
|---:|---:|---:|---:|---:|
| 1 | 100.4 | 60.1 | 41.3 | 70.7 |
| 8 | 59.2 | 228.3 | 151.3 | 284.6 |
| 32 | 66.0 | 900.4 | 643.2 | 928.6 |
| 64 | 68.2 | 2760.8 | 1126.5 | 3742.0 |

Across 84 cases including one and 32 beads, the maximum absolute errors
against the device reference before the first deposit were 4.94e-18 eV,
1.77e-15 eV/Å and 1.34e-15 eV for energy, force and strain derivative.
`tests/bench/test_plumed.py` also moves three walkers along different paths
to detect a swapped result.

## Complete runs

MACE-MP-0b2 small, fp32, periodic water at 300 K. Times in seconds are
median wall times of the long runs, including setup. Each case has a
discarded warm-up and a separate diagnostics pass. MD uses Langevin at
0.5 fs, PIMD uses PILE at 0.25 fs. The native CV and the PLUMED inputs
restrain the same O–H distance. The last column starts from 10,000 hills.

| Driver | Water molecules per walker | Walkers | Steps | None | Native CV | Python | C++ | ENERGY | History |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MD NVT | 4 | 1 | 60 | 0.497 | 0.428 | 0.716 | 0.759 | 0.647 | 0.904 |
| MD NPT | 32 | 1 | 32 | 2.121 | 2.340 | 2.290 | 2.320 | 2.348 | 2.616 |
| PIMD NVT, 1 bead | 1 | 2 | 24 | 0.248 | 0.191 | 0.529 | 0.224 | — | — |
| PIMD NVT, 8 beads | 1 | 2 | 24 | 0.628 | 0.578 | 0.602 | 0.964 | — | — |
| PIMD NVT, 32 beads | 1 | 2 | 24 | 2.113 | 1.906 | 2.251 | 2.464 | — | — |
| PIMD NPT, 8 beads | 32 | 1 | 12 | 6.322 | 7.334 | 5.963 | 5.950 | — | — |

The 32-water Python runs delivered 1,342 atom-steps/s in MD and 1,546
bead-atom-steps/s in PIMD. Peak process RSS was 582 and 584 MiB respectively,
including earlier cases. No force or memory retries were recorded. All runs
used three repeats except the eight-bead NPT comparison, which used two.
In a separate 15-step, one-water, one-bead test with the Python restraint,
writing checkpoints every five steps changed the wall median from 0.539
to 0.655 s. The profiled pass spent 0.188 s on I/O with checkpoints.
These runs test the protocols. Longer runs are needed to compare throughput.

## Fixed histories

Timing pairs give Python / C++. Evaluation and late deposition are medians
in µs, with late deposition measured over the final tenth of the growth run.
Restart is in ms, including the first evaluation. The errors compare a
grid and direct sum loaded from the same direct HILLS at 2,000 fixed
probe distances. All 18 histories grown by each backend matched byte for
byte across backends. All gridded cases raised at 3.6 Å, beyond the 3.5 Å
upper limit. Plan the grid for the entire range the run can visit.

| Hills | Bins | Evaluate | Late deposit | Restart | Max energy error (eV) | Max force error (eV/Å) |
|---:|---|---:|---:|---:|---:|---:|
| 100 | direct | 22.9 / 8.4 | 34.9 / 18.8 | 113 / 119 | 0 | 0 |
| 100 | 120 | 19.4 / 12.8 | 37.7 / 17.9 | 119 / 127 | 3.42e-5 | 0.00414 |
| 1,000 | direct | 31.4 / 24.2 | 62.3 / 37.9 | 138 / 174 | 0 | 0 |
| 1,000 | 120 | 22.6 / 12.1 | 30.5 / 16.1 | 153 / 159 | 5.72e-5 | 0.0091 |
| 10,000 | direct | 141.9 / 125.9 | 295.7 / 280.4 | 226 / 238 | 0 | 0 |
| 10,000 | 120 | 11.7 / 11.2 | 36.6 / 17.3 | 217 / 248 | 1.16e-4 | 0.0141 |
| 10,000 | 300 | 24.4 / 11.3 | 16.3 / 21.1 | 242 / 263 | 5.40e-6 | 0.00209 |
| 10,000 | 1,000 | 16.8 / 13.3 | 26.3 / 24.4 | 288 / 353 | 8.39e-7 | 0.00145 |
| 10,000 | 3,000 | 21.2 / 13.2 | 43.8 / 34.6 | 444 / 373 | 2.09e-7 | 0.000886 |
| 10,000 | 300, no spline | 24.1 / 6.8 | 34.7 / 16.5 | 282 / 250 | 0.0605 | 1.13 |

## Independent walker paths

With PLUMED 2.10.2 and the 2.10.0 binding, all 84 CPU cases in the
following sweep passed. This part checks correctness only.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m bench.plumed_walkers \
    --walkers 1 8 32 64 --beads 1 8 32 --device cpu --check-only \
    --variants device managed plumed-cpp passthrough print sparse metad \
    --output independent-paths.json
```

Each walker has a different distance offset. The beads have different
displacements with a prescribed mean when the bead count exceeds one.
The maximum absolute errors against the analytic bias were 3.20e-16 eV
for energy, 4.56e-15 eV/Å for force and 3.00e-15 eV for the strain
derivative (rounded up). PRINT uses six decimal places. Its values are
checked to 5.01e-7 and the output times must match exactly.

There were 630 hills across the METAD cases, one at step 10 and one
at step 20 per walker. The first hill has zero support at the second
centre, so both have the initial height. Evaluation precedes deposition.
The paths check the stretched Gaussian force after each deposit. The
long-history comparisons above cover overlapping hills separately.
The output checks also distinguish the two sparse PRINT records at
steps 0 and 100 from the every-step history.

## Reproduction

Set `PLUMED_KERNEL` and build the optional C++ context. Use an exported
MACE-MP-0b2 small model. Pin each command to one CPU and supply a unique
`--output` path to keep timings and machine metadata.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
model=/path/to/mp0b2-small.tmace
python -m bench.plumed_walkers --steps 160 --warmup 20 --repeats 3 \
    --variants device managed plumed-cpp print sparse metad passthrough
for backend in python native
do
    python -m bench.plumed_metad_grid --backend "$backend" --workdir "grid-$backend"
done
python -m bench.plumed_md --model "$model" --molecules 4 --structures 1 --steps 60 --short 10 \
    --variants none native plumed plumed-cpp energy history --profile
python -m bench.plumed_md --model "$model" --molecules 32 --structures 1 --steps 32 --short 6 \
    --variants none native plumed plumed-cpp energy history --ensemble npt --profile
python -m bench.plumed_md --model "$model" --molecules 1 --structures 2 --steps 24 --short 4 \
    --beads 1 8 32 --variants none native plumed plumed-cpp device --profile
python -m bench.plumed_md --model "$model" --molecules 32 --structures 1 --steps 12 --short 3 --repeats 2 \
    --beads 8 --variants none native plumed plumed-cpp --ensemble npt --profile
for interval in 0 5
do
    python -m bench.plumed_md --model "$model" --molecules 1 --structures 1 --steps 15 --short 4 \
        --beads 1 --checkpoint-interval "$interval" --variants none plumed sparse print energy history --profile
done
```
