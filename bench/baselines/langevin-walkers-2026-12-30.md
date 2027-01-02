# Consecutive Langevin steps and independent walkers on CPU

For [#1279](https://github.com/SMTG-Bham/TurboMACE/issues/1279), independent
paths gave higher aggregate force throughput at every width of eight or
more, on every scored trajectory and with all three predictors. A window
of two consecutive steps on copper came close to breaking even. This
comparison leaves little room for an integrator to give a speedup here.
It does not settle whether a GPU can advance **one long path** faster.

## How much work survives?

Use the [full-force trajectory and conditional match probabilities](langevin-windows-2026-12-29.md).
A batch emits its matching prefix and the first corrected failure, or
the entire window if there is no earlier failure. At each check let p be
the conditional chance of a match. Let a and b be the expected numbers of
later calls after a match and a failure, and A and B the corresponding
variances. Mix these two branches from the end of the window back to its start.

```text
mean     = p a + (1 - p) b
variance = p A + (1 - p) B + p (1 - p) (a - b)²
```

Add one to the mean for the current batch. Its cost is certain, so the
variance stays the same. In the table, SD is the standard deviation of
the **number of calls**, conditional on one full path. It excludes
timing noise, variation between paths and sampling error.

For n scored steps and expected call count C, each batch at width W
advances n/C steps on average. It leaves W C − n slots unused over the
path. This includes padding in the last call. We charge every window
W fitted force evaluations and one batch of W full forces.

The walker control spends one full batch on W paths, each taking one step.
The paths start from the same configuration and velocities. Lane zero
is the scored path. All other lanes have their own noise streams from
the first warmup step. Reference forces are computed one path at a time
outside the timers. Every full batch, including warmup, has to agree
with the individual reference forces at absolute and relative tolerances
of 10⁻⁸. A walker rate counts physical time across all lanes. It does
not estimate statistically independent samples per second.

## Matched rates

Use linear extrapolation of the last two completed force errors. Each
rate in ps/s uses measured median force times and the same step size
within a row. The window rate is conditional on the path. The two
ratios divide it by the single-frame and aggregate walker rates.
Every column gives a median over six paths except the final column,
which spans the six ratios to walkers. A ratio of medians can differ
from a median ratio.

| System | Friction /ps | W | Steps per call | SD | Unused slots | Window ps/s | Walkers ps/s | vs single | vs walkers | Range vs walkers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cu | 1 | 2 | 1.98 | 0.83 | 3.1 | 0.426 | 0.438 | 0.972 | 1.002 | 0.923–1.029 |
| Cu | 1 | 8 | 5.89 | 2.32 | 115.0 | 0.288 | 0.408 | 0.650 | 0.699 | 0.636–0.748 |
| Cu | 10 | 2 | 1.99 | 0.61 | 1.3 | 0.438 | 0.436 | 1.003 | 1.017 | 0.978–1.030 |
| Cu | 10 | 4 | 3.91 | 0.88 | 7.5 | 0.409 | 0.422 | 0.933 | 0.939 | 0.835–1.003 |
| Cu | 10 | 8 | 7.12 | 1.41 | 39.5 | 0.361 | 0.406 | 0.806 | 0.888 | 0.861–0.895 |
| Cu | 10 | 16 | 9.94 | 2.17 | 195.3 | 0.249 | 0.411 | 0.559 | 0.611 | 0.598–0.658 |
| Cu | 10 | 64 | 10.21 | 2.40 | 1686.4 | 0.062 | 0.394 | 0.142 | 0.161 | 0.143–0.196 |
| Water | 1 | 2 | 1.62 | 3.46 | 75.5 | 0.159 | 0.208 | 0.792 | 0.786 | 0.521–1.393 |
| Water | 1 | 8 | 1.77 | 4.02 | 1123.6 | 0.039 | 0.181 | 0.190 | 0.215 | 0.186–0.262 |
| Water | 10 | 2 | 1.90 | 1.98 | 17.4 | 0.190 | 0.205 | 0.967 | 0.931 | 0.884–0.940 |
| Water | 10 | 4 | 2.92 | 3.16 | 118.8 | 0.147 | 0.209 | 0.737 | 0.697 | 0.680–0.719 |
| Water | 10 | 8 | 3.11 | 3.68 | 502.4 | 0.076 | 0.206 | 0.381 | 0.371 | 0.331–0.380 |
| Water | 10 | 16 | 3.11 | 3.69 | 1324.4 | 0.038 | 0.202 | 0.188 | 0.184 | 0.172–0.193 |
| Water | 10 | 64 | 3.11 | 3.69 | 6257.7 | 0.009 | 0.201 | 0.046 | 0.045 | 0.041–0.048 |

At 10/ps and width eight, copper needs about 45 batches for 320 steps.
Water needs about 103. The fitted force took 144 µs per step for copper
and 351 µs for water, against 9,315 and 4,995 µs for a single full call.
Full batches took 77.64 and 38.83 ms on consecutive coordinates and
78.75 and 38.80 ms on independent paths.

For width 16 at 10/ps, holding the last error gave 10.20 steps in copper
and 3.22 in water. These improve on linear extrapolation at that width
but still deliver only 63% and 19% of the respective walker rates. Across
the three predictors, including the fit without any correction, no median
at width four or above exceeded 94% of either reference. At width two
the largest median gain over walkers was 1.7% in copper. Only four of
six paths won. Timings on this shared host are too variable to rely on
such a small difference.

## Reproduce

One CPU thread on a shared AMD EPYC 9V74, pinned to logical CPU 4. Other
cores were in use. GCC 14.2 Release, native instructions, OpenBLAS, Python
3.12, ASE 3.30.0 and NumPy 2.3.5. Use fp64 with the default radial setting
and the exported MP-0b2 small (`923523bc977d`) and OFF23 small
(`4324e5ee1631`) checkpoints. These are SHA-256 prefixes.

Prepare the [31-atom Cu vacancy inputs](langevin-windows-2026-12-29.md#reproduce)
and the [24-atom water inputs](water-sites-2026-12-29.md#the-fitted-force).
Fit each model to seeds 1021 and 1032. Use the shifted sites selected on
other starts. As in that study, test water on 2060 and 2071. For each
pair of starts use path seeds 1279–1280, 1281–1282 and 1283–1284. The last
two pairs differ from the earlier study. Run from a checkout with the
input files in the working directory.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
for friction in 10 1
do
    sizes=(--widths 2 4 8 16 32 64 --calls 13)
    if [[ $friction == 1 ]]; then sizes=(--widths 2 4 8 16 --calls 9); fi
    for seed in 1279 1281 1283
    do
        options=(--seed "$seed" --friction "$friction" --steps 320 --warmup 64 --walkers)
        taskset -c 4 python -m bench.liquid_windows "${options[@]}" "${sizes[@]}" \
            --model mp0b2-small.tmace --cutoff 3.6 --temperature 700 --dt-fs 4 \
            --train cu1021.npz cu1032.npz --test cu1043.npz cu1054.npz --output "cu-$friction-$seed.json"
        taskset -c 4 python -m bench.liquid_windows "${options[@]}" "${sizes[@]}" \
            --model MACE-OFF23_small.tmace --cutoff 4 --all-images --water-sites .12 .15 \
            --temperature 300 --dt-fs 1 --train w1021.npz w1032.npz --test w2060.npz w2071.npz \
            --output "water-$friction-$seed.json"
    done
done
```

Every force group has a warmup call and one measured call at each
position in the rotation. The fitted force is timed separately. The
[raw reports, generators and offline checks](https://github.com/SMTG-Bham/TurboMACE-data-store/tree/b54623a696885a3b5f0057bfbae0727b1f732cbf/bench/baselines/langevin-walkers-2026-12-30) include all
predictors and timing samples. Regenerating the eight input files
reproduced every byte.

This is a cost screen. It excludes integration, fitting, match decisions
and corrections. The next comparison needs device timings including
transfers, replayed single steps, the longest validated step per system
and checks on drift and sampling error. Production dynamics are unchanged.
