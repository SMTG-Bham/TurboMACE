# MH-1, OMOL-0 and OFF23 small: CPU speed (M1 Max, 29 November 2026, #486)

These are the CPU speed figures for the three checkpoints in `checkpoints-metal-2026-11-29`. That run's CPU columns were
measured at load average 80-100. These were measured with the machine as quiet as it could be made.

- **Hardware and software:** Apple M1 Max (10 CPU cores, 32 GB), macOS 27.2, PyTorch 2.14.1, mace-torch 0.3.16.
- **Code:** TurboMACE main `eece86f6`.
- **Checkpoints:** the same files and SHA-256 prefixes as in `checkpoints-metal-2026-11-29/README.md`.

## Conditions (`conditions.txt`)

- **Locks:** everything ran while holding the shared full-suite and GPU timing locks, so no test suite or GPU timing
  ran alongside.
- **Before each section:** the job waited until the 1- and 5-minute load averages were below 8 and no process other
  than a LAMMPS job was above 50% CPU.
- **Background:** one single-core LAMMPS job was running throughout; it could not be stopped. `conditions.txt` records
  the load and busy processes at the start and end of every section. The load averages there include this benchmark's
  own 10 threads.
- **Control:** the MP-0 medium benchmark of `m1max-2026-11-17` (`bench.compare_serial`, 20 steps, 10 threads) ran
  before and after the model runs, as a percentage of the 17 November figures:

| run | mace-torch fp64 (64 / 216 / 512) | TurboMACE fp64 | TurboMACE fp32 |
|---|---|---|---|
| before | 98 / 99 / 97 % | 104 / 100 / 98 % | 83 / 102 / 99 % |
| after | 102 / 100 / 99 % | 108 / 98 / 100 % | 69 / 98 / 99 % |

At 216 and 512 atoms, every engine is within 3% of the quiet baseline, and the two controls agree within 4%. The
64-atom TurboMACE fp32 point is the exception: 83% and 69%, and the controls disagree by 16%. At 8 ms per step it is
the most sensitive to the background job. `compare_serial` takes a single median there, with no alternated rounds.

A first attempt the same afternoon was discarded and is not archived. Three LAMMPS jobs were running, the load reached
67 during the last section, and the control was 11-34% below 17 November.

## Protocol (`speed-*.json`, `speed-*.log`)

The script is `bench/baselines/checkpoints-metal-2026-11-29/speed.py`, with `--rounds 4` and 10 threads:

- One structure per call: energy, forces and stress.
- A new 0.002 Å displacement every step, so the neighbour list is rebuilt on each call.
- Each figure is the median of 10 calls (mace-torch: 3) after 3 warm-up calls, taking the minimum over four alternated
  rounds.
- Rounds 1-3 agree within 9% in every cell, and within 5% outside OFF23 small's 4-10 ms calls. Round 0 of MH-1 at
  64 atoms was 11% (fp64) and 21% (fp32) slower than the rest; the minimum discards it. The per-round times are in
  the logs.
- Units are atom-steps/s. In brackets: the speed-up over mace-torch.

## MH-1, `omat_pbe` head, rattled Si diamond

| atoms | mace-torch CPU fp64 | TurboMACE CPU fp64 | TurboMACE CPU fp32 |
|---|---|---|---|
| 64 | 104 | 2,469 (24x) | 4,690 (45x) |
| 216 | 112 | 3,141 (28x) | 6,857 (61x) |
| 512 | 111 | 3,583 (32x) | 8,318 (75x) |

## OFF23 small, water box

| atoms | mace-torch CPU fp64 | TurboMACE CPU fp64 | TurboMACE CPU fp32 |
|---|---|---|---|
| 81 | 751 | 16,734 (22x) | 21,610 (29x) |
| 192 | 822 | 26,519 (32x) | 37,288 (45x) |
| 375 | 887 | 32,321 (36x) | 46,984 (53x) |

## OMOL-0 XL

| system | atoms | mace-torch CPU fp64 | TurboMACE CPU fp64 | TurboMACE CPU fp32 |
|---|---|---|---|---|
| Si diamond (splines) | 64 | 47 | 295 (6.3x) | 763 (16x) |
| Si diamond (splines) | 216 | - | 408 | 1,129 |
| water box (exact radial, default budget) | 81 | 29 | 276 (9.5x) | 699 (24x) |
| water box (exact radial, default budget) | 192 | - | 348 | 862 |

- **mace-torch at one size only:** it runs only the smallest size of each OMOL system, to keep the peak memory (11-12
  GB) away from the 32 GB limit with no swap.
- **Water uses the exact radial MLP:** the CPU spline tables for H/O would need more than the default 4 GiB budget
  (5.1 GB for H/C/O; see `checkpoints-metal-2026-11-29`). Si alone fits, so diamond uses splines.

## Against the loaded run of `checkpoints-metal-2026-11-29`

At load 80-100, TurboMACE CPU fp64 gave 383 / 947 / 1,461 atom-steps/s on MH-1, 6.4x / 3.3x / 2.5x below these
figures. On OMOL-0 it gave 137 / 223 (diamond) and 139 / 190 (water), 1.8-2.2x below. The Metal columns there were
measured with the GPU lock held, but their host side ran on the same loaded CPU.
