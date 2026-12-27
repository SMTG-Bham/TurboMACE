# Fixed-site CuNi with independent starts (26 December 2026, #794)

One hundred and eight atoms, 50:50 CuNi on a 3 × 3 × 3 conventional fcc cell,
3.60 Å lattice constant and a fixed 0.02 Å rattle (seed 3). MACE-MP-0b2 small,
fp64 splines on a shared AMD EPYC 9V74 host, Linux, one pinned thread per run.
This is a small check of the measurement procedure. The [larger B200
experiment](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/surrogate-swap-2048-2026-12-19-b200.md)
used a different model.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for T in 300 1200
do
    python -m bench.surrogate_swap "$MODEL" --device cpu --temperature "$T" \
        --repeats 3 --chains 4 --batch-chains --k 4 16 --samples 48 \
        --equilibrate 320 --independent --burn .25 --attempts 1200 --blocks 800 \
        --timing 160 --cache 4096 --output "CuNi-$T.json"
    for i in 2 3
    do
        python -m bench.surrogate_swap "$MODEL" --device cpu --retime "CuNi-$T.json" \
            --timing 160 --output "CuNi-$T-$i.json"
    done
done
```

Four chains start from four independently shuffled occupations followed by
320 serial proposals each. All methods use those same starts. The early
serial proposals took 23.4 and 23.6 s in total at 300 and 1200 K. Each chain
kept its last 900 attempts or 600 corrected blocks. The timings replayed the
starts from these seeds separately, for 160 attempts or blocks per walker
after warm-up, three times. The two temperatures ran on separate cores.
Timing variation is substantial. Use the ranges when comparing controls.

## Throughput

Times are medians (range) per walker-block, dividing elapsed time by the
total number of blocks. Columns give effective samples per second ± propagated
autocorrelation error. The serial, automatic prefetch, local and cached
controls all share the serial transition kernel. Each corrected block
length has its own statistics. Both batch widths use the same statistics.
The fit break-even is the total time to catch up with one serial walker,
in energy, unlike count, wave order. A dash means no pilot or no gain.
These point estimates exclude the common initialisation and burn-in.

| K | Method | Walkers | ms/block | Energy | Unlike | Wave | Fit break-even (s) |
| --: | :-- | --: | --: | --: | --: | --: | --: |
| 300 | serial | 1 | 17.27 (16.0–19.5) | 0.67 ± 0.47 | 1.21 ± 0.63 | 1.13 ± 0.61 | – |
| 300 | prefetch auto | 1 | 17.83 (17.5–28.3) | 0.65 ± 0.45 | 1.17 ± 0.61 | 1.09 ± 0.59 | – |
| 300 | local | 1 | 18.16 (15.6–18.7) | 0.64 ± 0.44 | 1.15 ± 0.60 | 1.07 ± 0.58 | – |
| 300 | cached | 1 | 18.71 (17.9–21.2) | 0.62 ± 0.43 | 1.12 ± 0.58 | 1.04 ± 0.56 | – |
| 300 | k=4 | 1 | 16.58 (12.9–17.0) | 1.68 ± 0.93 | 1.34 ± 0.82 | 0.94 ± 0.69 | 5.8, 35.5, – |
| 300 | k=16 | 1 | 19.08 (18.2–20.3) | 0.71 ± 0.56 | 0.83 ± 0.60 | 1.65 ± 0.85 | 71.8, –, 10.9 |
| 300 | serial | 4 | 17.15 (17.0–19.3) | 0.68 ± 0.47 | 1.22 ± 0.63 | 1.14 ± 0.61 | – |
| 300 | prefetch auto | 4 | 20.34 (19.4–21.1) | 0.57 ± 0.40 | 1.03 ± 0.53 | 0.96 ± 0.52 | – |
| 300 | local | 4 | 20.13 (19.6–23.8) | 0.58 ± 0.40 | 1.04 ± 0.54 | 0.97 ± 0.52 | – |
| 300 | cached | 4 | 18.49 (15.0–18.7) | 0.63 ± 0.44 | 1.13 ± 0.58 | 1.05 ± 0.57 | – |
| 300 | k=4 | 4 | 15.61 (13.6–15.7) | 1.78 ± 0.98 | 1.42 ± 0.88 | 0.99 ± 0.73 | 5.6, 23.0, – |
| 300 | k=16 | 4 | 20.02 (17.2–23.2) | 0.68 ± 0.53 | 0.79 ± 0.57 | 1.57 ± 0.81 | 2633.9, –, 12.2 |
| 1200 | serial | 1 | 17.45 (16.8–19.9) | 1.85 ± 0.77 | 2.13 ± 0.83 | 2.40 ± 0.88 | – |
| 1200 | prefetch auto | 1 | 20.15 (18.1–23.7) | 1.61 ± 0.67 | 1.84 ± 0.72 | 2.07 ± 0.76 | – |
| 1200 | local | 1 | 17.84 (16.4–20.0) | 1.81 ± 0.75 | 2.08 ± 0.81 | 2.34 ± 0.86 | – |
| 1200 | cached | 1 | 16.67 (14.7–19.0) | 1.94 ± 0.81 | 2.22 ± 0.87 | 2.51 ± 0.92 | – |
| 1200 | k=4 | 1 | 24.59 (18.6–30.7) | 1.69 ± 0.76 | 2.50 ± 0.93 | 5.11 ± 1.33 | –, 24.4, 6.9 |
| 1200 | k=16 | 1 | 21.68 (17.4–23.6) | 2.90 ± 1.07 | 4.25 ± 1.29 | 3.22 ± 1.12 | 10.1, 7.3, 14.2 |
| 1200 | serial | 4 | 16.56 (15.9–18.8) | 1.95 ± 0.81 | 2.24 ± 0.87 | 2.52 ± 0.93 | – |
| 1200 | prefetch auto | 4 | 20.06 (18.8–22.8) | 1.61 ± 0.67 | 1.85 ± 0.72 | 2.08 ± 0.77 | – |
| 1200 | local | 4 | 20.07 (18.7–24.3) | 1.61 ± 0.67 | 1.85 ± 0.72 | 2.08 ± 0.77 | – |
| 1200 | cached | 4 | 16.79 (16.1–19.0) | 1.93 ± 0.80 | 2.21 ± 0.86 | 2.49 ± 0.92 | – |
| 1200 | k=4 | 4 | 17.82 (17.6–19.0) | 2.33 ± 1.05 | 3.45 ± 1.28 | 7.05 ± 1.83 | 17.8, 9.5, 5.5 |
| 1200 | k=16 | 4 | 20.32 (17.4–23.5) | 3.10 ± 1.14 | 4.53 ± 1.38 | 3.44 ± 1.20 | 9.1, 6.9, 12.0 |

The common frozen first- and second-shell fit used 48 energies. It took 3.46
and 3.65 s respectively, with 1.562 meV/atom pilot RMSE. At 300 K the four
and sixteen step blocks required 0.720 and 0.994 endpoint evaluations per
block, at 1200 K 0.998 and 1.000. The 4096-entry occupation cache saved
2 of 644 requests in the cold four-walker timing and none in the others.
At this cell size the CPU local selector kept the full evaluation. For the
stored sums themselves see the [size sweep](swap-sums-2026-12-24.md).

## Stationarity

Acceptance is conditional on evaluating a changed endpoint. The halves
are consecutive halves of the retained samples, averaged over starts.
The three split R-hat values are for energy, first-shell unlike count
and the longest concentration wave.

| K | Method | Accept | eV/atom | Unlike halves | Wave halves | Split R-hat |
| --: | :-- | --: | --: | --: | --: | --: |
| 300 | serial | 0.134 | -4.91581 | 325.3, 326.7 | 0.50, 0.39 | 1.187, 1.099, 1.217 |
| 300 | k=4 | 0.192 | -4.91607 | 329.5, 330.2 | 0.45, 0.44 | 1.243, 1.241, 1.710 |
| 300 | k=16 | 0.047 | -4.91607 | 329.6, 325.0 | 0.37, 0.29 | 1.506, 1.272, 1.189 |
| 1200 | serial | 0.653 | -4.89951 | 326.9, 324.2 | 0.92, 0.78 | 1.069, 1.055, 1.046 |
| 1200 | k=4 | 0.496 | -4.89911 | 322.4, 324.6 | 0.94, 0.92 | 1.016, 1.019, 1.021 |
| 1200 | k=16 | 0.289 | -4.89883 | 324.3, 321.6 | 0.90, 1.01 | 1.012, 1.016, 1.028 |

At 300 K, even the nearly identical wave halves with four cheap steps
hide large disagreement between starts (split R-hat 1.71). The short
within-chain correlation estimates overstate the evidence for efficiency.
At 1200 K, four walkers with sixteen cheap steps have higher point
estimates than the serial controls for all three observables, with broad
uncertainty and visible drift in the serial order statistics. No production
choice follows from either short run. The 2634 s nominal break-even in the
cold four-walker energy comparison illustrates the sensitivity to a near tie.

## Regional correction checks (27 December, #1099 and #1059)

On the same 108-site structure and model, a short test at 1200 K placed
only one sphere per local block. The single-pair and fitted controls agreed
between full model calls and stored sums on the numbers of proposals,
acceptances and changed sites at each radius. The two serial chains had
split R-hat 1.776 for energy, 1.783 for unlike bonds and 1.309 for the
longest concentration wave. Every row failed at least one diagnostic
and the screen withheld all rates. Timings on this shared host were
only a test of the reporting code.

```sh
turbomace bench surrogate-swap MODEL.tmace --device cpu --precision fp64 \
    --repeats 3 --temperature 1200 --k 4 --region-radii 3 4 --region-eval both \
    --global-interval 5 --samples 8 --chains 2 --batch-chains --attempts 32 \
    --blocks 40 --timing 10 --max-rhat 1.05 --output short.json
```

To exercise several separated spheres cheaply, repeat the conventional cell
1 × 1 × 36 instead, for a thin periodic column of 144 sites. As above,
assign half the sites to Ni by a NumPy permutation with seed 3 and rattle
with seed 3. Use two random starts (`[c, 99]`, zero-based chain index `c`),
seeds `1000 + c` for the trajectories and one shared frozen fit (eight pilot
energies, seed 0). Each radius and proposal type used 80 blocks across the
two starts, including 16 whole-cell blocks.

| Radius (Å) | Spheres per local block | Changed sites, one pair | Changed sites, four fitted steps |
| --: | --: | --: | --: |
| 3 | 319 / 64 | 214 | 380 |
| 4 | 269 / 64 | 188 | 358 |

Both evaluation paths produced the same occupations after **every one of
the 320 paired blocks** and the same acceptance counts. The largest
difference in total energies was 2.28 × 10⁻¹³ eV or less. The changed-site
columns sum accepted endpoints over all blocks. A site can contribute
more than once. The thin column tests simultaneous corrections. A large
three-dimensional alloy with independent starts is still needed to measure
decorrelation and effective samples per second.
