# Shared OPES histories on one CPU host

Two and four MPI ranks reproduced the uninterrupted water trajectories
exactly across timing pairs. After restoring a checkpoint, the largest
difference in a final bead coordinate was 2.0e-14 Å across the three
experiments. This is a restart and measurement control for [#1026](https://github.com/SMTG-Bham/TurboMACE/issues/1026).
It leaves GPU and network scaling open.

## Setup

At `e7961053` on 27 December 2026, each rank integrated an isolated water
molecule with eight beads at 300 K for 1,000 steps of 0.25 fs. The starting
angles ranged from 100 to 110 degrees and rank distinguished the random
streams for seed 23. The walkers shared one PLUMED OPES history for the
centroid angle, with a deposition every five steps per rank. Both arms
wrote the OPES state at the stated interval. The second arm also saved
a separate TurboMACE checkpoint per rank and checked the shared files.
All runs retained the cross-rank model and input check.

- MP-0b2 small, fp64, spline, exported file SHA-256
  `923523bc977d6c7f9912ebcc9003cf653f3ad0db15ea6f4f08539a95c3c892c2`
- Linux, AMD EPYC 9V74, four virtual CPUs available, one CPU and one
  engine thread per rank, base CPU module, Torch 2.8.0+cpu
- Open MPI 5.0.7, mpi4py 4.1.2, PLUMED 2.10.2 with Python binding 2.10.0,
  local shared working directory

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PLUMED_NUM_THREADS=1
for ranks in 2 4
do
    mpiexec -n "$ranks" python -m mpi4py -m bench.shared_opes --model "$MODEL" \
        --run-dir "water-$ranks" --steps 1000 --beads 8 --checkpoint-interval 100 --repeats 4
done
mpiexec -n 2 python -m mpi4py -m bench.shared_opes --model "$MODEL" \
    --run-dir water-2-long --steps 1000 --beads 8 --checkpoint-interval 500 --repeats 2
```

Use a fresh working directory with `MODEL` set to the trusted export and
`PLUMED_KERNEL` set to the MPI-enabled kernel. See the
[runner instructions](../README.md#shared-opes-histories-on-mpi-ranks).

## Uninterrupted pairs

After a ten-step warm-up, each timing covers one call to
`PlumedReplicas.run`, including PLUMED setup, collective checks and output.
It excludes loading the model, parsing result files and the separately
instrumented continuation. The arm order alternates. Each time is the
median of the slowest rank in each run. The rate is three atoms times
eight beads times 1,000 steps times the rank count divided by that time.
Peak RSS is the highest process high-water mark seen in the timing pairs.

| Ranks | Interval | Arm | Seconds | Bead atom-steps/s | Peak per rank, both arms (MiB) |
| ---: | ---: | --- | ---: | ---: | ---: |
| 2 | 100 | PLUMED state | 7.637 | 6,285 | 596.0 |
| 2 | 100 | With checkpoints | 8.743 | 5,490 | 596.0 |
| 4 | 100 | PLUMED state | 8.404 | 11,423 | 596.3 |
| 4 | 100 | With checkpoints | 11.690 | 8,212 | 596.3 |
| 2 | 500 | PLUMED state | 7.781 | 6,169 | 596.1 |
| 2 | 500 | With checkpoints | 8.376 | 5,731 | 596.1 |

Compute the percentage change **within each pair** before taking its
median. Four-rank timings were especially variable on this shared host.

| Ranks | Interval | Change in time with checkpoints (%) | Median (%) |
| ---: | ---: | --- | ---: |
| 2 | 100 | 16.91, 19.14, 14.62, 2.91 | 15.77 |
| 4 | 100 | 65.90, 23.95, 12.88, 15.72 | 19.83 |
| 2 | 500 | 9.74, 5.56 | 7.65 |

## Restart checks

A separate run stopped one interval early and continued to step 1,000.
The replay checked all 1,001 bias energies, potentials and angles per
walker, final bead positions and momenta, the numeric OPES state and all
400 or 800 kernel rows. The kernel times and walker sequence matched
the angle records. Every field in every uninterrupted run matched the
first run exactly. Restart differences stayed below 1e-10 in each
quantity's own units after PLUMED read its text state.

| Ranks | Restart step | Max position (Å) | Max potential (eV) | Max bias (eV) | Max kernel entry | Max state entry |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 900 | 5.78e-15 | 8.88e-15 | 2.53e-15 | 3.17e-13 | 2.84e-13 |
| 4 | 900 | 8.88e-15 | 1.07e-14 | 3.58e-15 | 9.82e-13 | 1.59e-12 |
| 2 | 500 | 1.97e-14 | 1.78e-14 | 6.19e-15 | 7.74e-13 | 1.78e-12 |

For the 100-step interval, the following times sum each stage across
both segments of that separate run, then take the range across ranks.
The agreement intervals include waiting for peers. The read interval
covers the production history check between agreements, including
hashing the state and inspecting the kernel file size.

| Stage | Calls per rank | 2 ranks (ms) | 4 ranks (ms) |
| --- | ---: | ---: | ---: |
| Model and inputs | 2 | 0.24–26.23 | 0.21–2.66 |
| Evaluation agreement | 1,001 | 190–224 | 1,109–1,406 |
| Update agreement | 1,001 | 72.5–91.0 | 375–420 |
| Wait before reading | 10 | 0.45–10.78 | 1.68–9.21 |
| Read shared history | 10 | 0.93–1.38 | 0.72–2.40 |
| Agree on history | 10 | 0.24–0.66 | 1.76–3.46 |

The read itself took at most 2.41 ms in total on any rank in these two
runs. The paired timings also include checkpoint serialisation and
output. They cannot isolate the cost of an individual collective. Keep
the checks enabled and repeat on the target shared filesystem at fixed
rank count before comparing node placements.
