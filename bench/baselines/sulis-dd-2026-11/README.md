<!-- Copied from the run notes (build/sulis/dd/REPORT.md) when the set was archived, 20 Nov 2026, and again with the 12-30 GPU runs, 26 Nov 2026. The records are in records.jsonl; manifest.json lists the jobs and builds. Figure names refer to bench/domain/figs, drawn by plot_scale30.py, plot_nodes.py, plot_fixed_modes.py and plot_fixed.py. -->

# #120 domain-decomposition scaling on Sulis (A100-PCIe 40 GB, 3 per node, InfiniBand 100 Gb/s)

**Setup**
- Model and system: MACE-OMAT-0 medium fp32, SrTiO3, NVT Langevin, 2 fs, skin 0.5 Å.
- Rate: measured from step 10 to the last log, with rebuilds included.
- Runs: a first pass on 15–16 Nov 2026 (jobs 2285732–2285763, account su002-smtg, each case its own job, the engine
  choosing its own memory settings), follow-ups on 16–17 Nov (hang fix, NCCL transports, halo overlap, ghost rows,
  capacity), and on 18–19 Nov the scaling and capacity again in **fixed memory modes**, with host offload and the
  counts-only graph under a halo; the 6- and 9-GPU scaling points were rerun on 23 Nov (jobs 2295043/4). On 24–26 Nov
  the same series ran on 12 to 30 GPUs (4 to 10 nodes; jobs 2297407–13), the capacity search on 1 to 30 GPUs (jobs
  2297418–24) and an overlap test on one node (job 2297806). su002-smtg's SulisGPU hours ran out on 23 Nov, so those
  ran on the low-priority pool (account su002-gpulowpri, partition gpulowpri; same nodes, same priority tier, so the
  timings are comparable). The 18–26 Nov sections come first below; the first pass follows them.
- NCCL transport: `NET/IB` on mlx5_0, with GPU Direct RDMA disabled.

**Caveat: 40 GB GPUs over PCIe, no NVLink.** Compare these with #120's 40 GB rows, not its 80 GB 29k row:

| #120's 40 GB row | 1 GPU | 2 GPUs |
|---|---|---|
| 345k atoms | 700 ms/step | 369 ms/step |
| 2.0M atoms | 4,887 ms/step | 2,646 ms/step |

Our 1- and 2-GPU rates are 8–12% slower than those in absolute terms. The 1→2 ratios agree:

| Atoms | #120 1→2 efficiency | Here |
|---|---|---|
| 345k | 95% | 94% |
| 2.0M | 92% | 91% |

Each case of the first pass ran once; the 18–19 Nov runs repeat the 1–3 GPU cases three times, and the 23–26 Nov
runs every case on 6 to 30 GPUs three times.

## Status, 26 Nov

| | Result |
|---|---|
| Strong scaling, 6.66M atoms (tiled) | 99.7% at 3 GPUs, 97.5% at 9, 95.6% at 12, **98.7% at 30** (10 nodes, 222k atoms/GPU; 29.6× one GPU) |
| Strong scaling, 2.03M atoms (tiled) | 93.5% at 30 GPUs against 12 (no run below 12 GPUs) |
| Strong scaling, 345k atoms (untiled) | 94.9% at 3 GPUs, 76.9% at 9, 70.7% at 12, 52.2% at 24 (14.4k atoms/GPU), 45.9% at 30 (13.8×) |
| Weak scaling, 1M atoms/GPU (tiled-keep) | 93.4% at 3 GPUs, 91.6% at 9, 87.3–90.5% from 12 to 30 (87.3% at 30, 30.1M atoms) |
| Weak scaling, 1M atoms/GPU (tiled, recompute) | 91.2–95.0% from 12 to 30 GPUs (92.0% at 30) |
| Weak scaling, 170k atoms/GPU (untiled) | 94.5% at 3 GPUs, 87.9% at 9, 84.9–88.1% from 12 to 30 (85.9% at 30) |
| Against #120's targets | strong ≥90% at 170k atoms/GPU: met (6.66M at 222k/GPU, 98.7%); strong ≥70% at 15k/GPU: **not met** (345k at 14.4k/GPU, 52.2%); weak ≥95%: **not met** (85–92% from 12 GPUs) |
| Across nodes | the halo is hidden inside a node (under 0.4% of the step at 345k and 170k/GPU) but not over InfiniBand: at 345k about 15 ms per step stays exposed at every count from 6 to 30 GPUs, 10% of the step at 6 and 30% at 30; 6–9% at 170k/GPU, up to 7% for the tiled series |
| 2-GPU dip (170k weak, 345k strong) | explained: cutting each rank's rows into interior and boundary tiles costs 13.6 ms per step at 2 GPUs and nothing at 3, so the overlap gains nothing at 2 (job 2297806) |
| Bumps from 12 GPUs on | grids that cut an axis in 2 (12, 18, 24, 30 GPUs) run slower and expose more halo than 15, 21 and 27; grid-shape test 2307082 queued |
| Capacity per 40 GB A100 | 6.84M atoms tiled; 8.64M with host offload; **10.5M** with offload and the counts-only graph (1 GPU) |
| Capacity with more GPUs | **270M atoms on 30 GPUs** with offload and the counts-only graph (9.0M/GPU), 180M tiled (6.0M/GPU), 12.0M untiled; 82–88% of 30 × one GPU |
| Energies across GPU counts | the same structure on 1 to 30 GPUs agrees to 3e-9 eV/atom (345k and 2.03M, 1–30 GPUs; 6.66M, 6–30); every repeat bit-identical; `check_energies.py --require 1,3,...,30` passes |

Figures: `figs/scale30.png` (efficiency and exposed halo, strong and weak, 1–30 GPUs), `figs/speedup30.png` (the same
as speed-up on log-log axes), `figs/capacity30.png`, `figs/overlap_ab.png` (the one-node overlap test); for 1–9 GPUs
`figs/scaling_fixed.png`, `figs/nodes.png` (one node against two and three), `figs/capacity_fixed.png` and
`figs/gap.png` (where the gap to ideal goes at 3 GPUs). `plot_scale30.py` draws the 1–30 GPU figures from the logs. The code is on `sulis-dev` (pushed 18 Nov): halo overlap `f69c932`–`0fddb1c` (formerly one commit,
63998ed), host offload with a halo `e9779b7`–`3f2ad90`, counts-only graph for domains `d041a8d`–`b270bf9`.

## Fixed memory modes (18 Nov)

The first pass let the engine choose tiling, checkpointing and what to keep per run. Those choices changed with the
atoms per GPU, so points of one series ran different algorithms: the 1-GPU 1.0M and 2.0M baselines exceeded the
untiled limit and recomputed (2.71 µs per atom-step against 2.14–2.23 below it), which made strong scaling look
superlinear (2.0M at 3 GPUs 105%, at 9 GPUs 100%). From 18 Nov every series runs one fixed mode at every GPU count
(`dd.py --mode`, or `modes.json` for jobs queued before it existed); a size that does not fit fails instead of
switching.

| Mode | Settings | Used for |
|---|---|---|
| untiled | no tiles (with a halo: one tile of the owned rows), no checkpointing, everything kept | 345k strong, 170k weak |
| tiled | 32,768-row tiles, layer outputs recomputed per tile, edges and sender lists rebuilt per tile | 6.66M strong |
| tiled-keep | 32,768-row tiles, layer outputs kept, stored edges and lists | 1M weak (from 18 Nov 17:3x) |
| offload | tiled plus host offload of the conv inputs | offload runs |

**Why tiled-keep** (job 2293445, 975k atoms on 1 GPU, one setting at a time put back to the automatic choice):

| Run | ms/step |
|---|---|
| Automatic | 2,604 |
| tiled | 3,406 (+31%) |
| tiled, keep layer outputs (`keep_tiles`) | 2,740 |
| tiled, extra conv buffer (`conv_ghbuf`) | 3,014 |
| tiled, stored edges (`regen_edges`) | 3,292 |
| tiled, sender lists, geometry, tile size, host keep | 3,403–3,404 (no effect) |

Recomputing per tile is 83% of the 31%; rebuilding edges per tile 3–5%. tiled-keep fits up to 1.25M atoms on one
GPU (fails at 1.31M, job 2293544); the 9-GPU weak run, ~1.2M rows per GPU with ghosts, fitted.

## Scaling in fixed modes (jobs 2292630/1, 2292731/2, 2295043/4; 18–23 Nov)

Build `hx-site-w` (halo overlap), `TM_HALO_OVERLAP=1`, copy-engine P2P inside a node, 40 MD steps (30 timed). Every
point is the mean of 3 repeats: 1–3 GPUs from 2292630/1 and 2292731/2 (spread under 2%), 6 and 9 GPUs from 2295043/4
(23 Nov, spread under 0.6%). The single 9-GPU run of 18 Nov (2292633) agrees with the 9-GPU means within 0.3%.
Efficiency for weak scaling is per-GPU throughput against 1 GPU.

**Strong scaling**

| Atoms | Mode | 1 GPU | 2 GPUs | 3 GPUs | 6 GPUs (2 nodes) | 9 GPUs (3 nodes) |
|---|---|---|---|---|---|---|
| 344,605 | untiled | 753.4 ms | 409.8 ms (91.9%) | 264.6 ms (94.9%) | 149.5 ms (84.0%) | 108.9 ms (76.9%) |
| 6,655,000 | tiled | 23,958 ms | 12,040 ms (99.5%) | 8,006 ms (99.7%) | 4,063 ms (98.3%) | 2,730 ms (97.5%) |

**Weak scaling**

| Series | Mode | 1 GPU | 2 GPUs | 3 GPUs | 6 GPUs (2 nodes) | 9 GPUs (3 nodes) |
|---|---|---|---|---|---|---|
| 170k atoms/GPU | untiled | 355.6 ms | 409.3 ms (91.4%) | 397.6 ms (94.5%) | 413.5 ms (89.8%) | 412.5 ms (87.9%) |
| 1M atoms/GPU | tiled-keep | 2,661 ms | 2,929 ms (94.4%) | 2,884 ms (93.4%) | 2,942 ms (92.0%) | 2,932 ms (91.6%) |
| 1M atoms/GPU | tiled (job 2293307/2293317/8, one run each) | 3,434 ms | — | 3,532 ms (98.5%) | 3,653 ms (95.6%) | 3,616 ms (95.8%) |

At 9 GPUs: 3.17M atom-steps/s at 345k, 2.44M at 6.66M, 3.65M weak 170k, 3.02M weak 1M (tiled-keep). Peak memory of
rank 0 at 6/9 GPUs: 0.29/0.21 GiB (345k), 3.82/2.72 (6.66M), 0.73/0.72 (170k/GPU), 3.38/3.35 (1M/GPU).

- The fixed modes removed the superlinear points: strong scaling is now at or below ideal everywhere.
- The 6.66M strong series stays above 97% to 9 GPUs (98.3% at 6): the halo is a small part of its step.
- **345k on 6 and 9 GPUs (84%, 77%):** the step is 149.5 ms against an ideal 125.6 ms on 6 GPUs and 108.9 ms against
  83.7 ms on 9. Forward halo left exposed (`TM_HALO_TIME`, rank means; the backward return is fully hidden) is 15.2 ms
  of the 24.0 ms gap on 6 GPUs (every rank 13.8–15.9 ms) and 14.6 ms of the 25.2 ms gap on 9 (13.7–15.0 ms). On 9
  GPUs each rank holds 38k atoms in a 160 × 53 × 53 Å column (1x3x3) with a 6.5 Å halo on four sides, so ghosts are
  52% of its owned atoms; the transfer takes ~43 ms per step across InfiniBand (~4 GB/s both ways), more than the
  interior rows' forward work can cover. The other 9–11 ms are per-step costs that do not shrink with the domain (the
  integrator, all-reduces, rebuilds and ghost updates: ~6 ms in the first pass's split). On 3 GPUs (one node, 115k
  atoms per GPU, 23% ghosts) the exposed halo is 0.3–0.8 ms and the efficiency 94.9%. 38k atoms per GPU at 77% is
  above the target of 70% at 15k atoms per GPU.
- **The two weak 1M series** run the same system in two modes. tiled-keep is what the engine chooses by itself at
  this size (layer outputs kept for the backward pass); recompute is what the largest systems need (it fits ~6.8M
  atoms per GPU against ~1.25M). Recompute scales better (95.8% at 9 GPUs against 91.6%) only because its step is
  ~30% longer, so the same halo and per-step costs are a smaller share of it. tiled-keep is faster at every GPU
  count: 2,661 against 3,434 ms on 1 GPU, 2,932 against 3,616 ms on 9 (3.02M against 2.45M atom-steps/s). Efficiency
  alone rewards a slower baseline, so both are reported.
- **Weak 170k across nodes (89.8% at 6 GPUs, 87.9% at 9):** inside a node the halo is hidden (0.01 ms per step
  exposed at 2–3 GPUs); across nodes 23.9 ms (6 GPUs) and 30.7 ms (9) per step are exposed (rank means; slowest rank
  26.2 and 32.9 ms). Against the 1-GPU step scaled to each run's atoms per GPU (371.5 and 362.7 ms), the step is
  42.0 ms over on 6 GPUs and 49.8 ms on 9: the exposed halo plus 18–19 ms, close to the 22 ms excess at 3 GPUs on one
  node (397.6 against 375.6 ms; the overlap test below splits the one-node costs). Crossing nodes adds the exchange
  and nothing else measurable.
- **The tiled series across nodes** (6.66M strong, 1M weak) wait 2–5% of the step on the halo at 6 and 9 GPUs
  (`figs/nodes.png` (b); 6.66M: 81–168 ms per rank on 6 GPUs, 39–142 ms on 9), but the waits include time spent on
  slower neighbours: on 6 GPUs the 6.66M step is only 70 ms over ideal (4,063 against 3,993 ms) while its ranks wait
  108 ms on average, so their own work (3,955 ms) is 1% under ideal and the spread of waits between ranks is mostly
  imbalance, not exchange.
- **Weak 170k dips at 2 GPUs** (91.4%, against 94.5% at 3) in all three repeats (404–415 ms against 397–399 ms), and
  345k strong the same way (91.9% against 94.9%). The halo is fully hidden at both (0.01–0.04 ms per step exposed),
  yet the step is no shorter than with the overlap off. The overlap test below (job 2297806) explains it: cutting each
  rank's owned rows into an interior and a boundary tile, which the overlap needs, costs 13.6 ms per step at 2 GPUs and
  nothing at 3, so at 2 GPUs it uses up the 18 ms exchange it hides.

**Failures:** 2292632 (6 GPUs, 2 nodes): every case failed at start-up, torch.distributed's 10-minute rendezvous
timeout ("client socket has timed out ... trying to connect to (gpu008, 32635)"), until the 45-minute limit.
2292633 (9 GPUs): weak 170k failed the same way, the other cases ran. `slurm/scale.slurm` (19 Nov) warms every rank
up before the first case, keeps each case's full log and retries a failed case once. Its jobs 2295043/4 (23 Nov) had
no rendezvous timeouts (imports took 13 s on both 6-GPU nodes; 72, 42 and 2 s on the three 9-GPU nodes). One case
failed and passed on its retry: 6 GPUs, 6.66M, repeat 1, where an NCCL connection to a peer on rank 0's own node
(gpu014) was reset at the case's first all-reduce, 5 s in (cause not found). `slurm/scale.slurm` exits 0 whatever its
cases return, so the per-case `rc` lines in its log, not the job state, are the record.

**Energies across GPU counts.** `dd.py` records the potential energy at each log step; the noise is hashed from atom
ids, so the trajectories match up to rounding. Strong 345k, potential energy (eV):

| Step | 1 GPU | 2 GPUs | 3 GPUs | 6 GPUs | 9 GPUs | Largest difference |
|---|---|---|---|---|---|---|
| 10 | −2,744,914.962303 | .962247 | .962087 | .962053 | .961783 | 5.2e-4 (1.9e-10 relative) |
| 40 | −2,742,093.624318 | .624282 | .624236 | .624140 | .624328 | 1.9e-4 (6.9e-11 relative) |

The three repeats of every case are bit-identical, across jobs and nodes, and the 9-GPU reruns reproduce the energies
of the 18 Nov 9-GPU run (2292633) bit for bit (345k, 6.66M, 1M). The GPU counts differ by summation order only, with
no drift over 40 steps.

To 30 GPUs (2297407–13), the largest difference from the reference at any logged step (10, 20, 30, 40):

| Structure | GPU counts | Reference | Largest difference | Per atom | Relative |
|---|---|---|---|---|---|
| 345k atoms | 1–30 (12 counts) | 1 GPU | 1.05e-3 eV (18 GPUs; 2.1e-4 to 7.0e-4 at 12–30 otherwise) | 3.0e-9 eV | 3.8e-10 |
| 2.03M atoms | 1–30 (12 counts; tiled, offload and untiled runs of that supercell) | 1 GPU, tiled (2293307) | 1.42e-3 eV (24 GPUs) | 7.0e-10 eV | 8.8e-11 |
| 6.66M atoms | 6–30 | 6 GPUs | 2.85e-3 eV | 4.3e-10 eV | 5.4e-11 |

The differences do not grow with the GPU count, and all three repeats are bit-identical at every count in all six
series (strong and weak). The 6.66M reference is 6 GPUs because the 18 Nov 1–3 GPU runs did not record energies.
`bench/domain/check_energies.py` on the records with `--require 1,3,6,9,12,15,18,21,24,27,30` passes (345k and
2.03M cover every count).

## Scaling to 30 GPUs (jobs 2297407–13, 24–26 Nov)

`slurm/scale.slurm` as for 6 and 9 GPUs (build `hx-site-w`, overlap on, copy-engine P2P, 40 steps with 30 timed, 3
repeats interleaved), one job per GPU count on 4 to 10 nodes, low-priority pool. Two series are new: 2.03M strong
(tiled) and 1M/GPU weak in recompute (`tiled`) mode in the same build. Repeats agree within 2%, except 345k at 18
GPUs (69.2–72.5 ms, 4.7%) and 21 GPUs (58.3–60.2 ms, 3.4%). Grids are `choose_grid`'s (the most cube-like domains).

**Strong scaling** (ms per step, efficiency against 1 GPU; 2.03M against 12 GPUs)

| Atoms | 12 GPUs | 15 | 18 | 21 | 24 | 27 | 30 GPUs (10 nodes) |
|---|---|---|---|---|---|---|---|
| grid | 2x2x3 | 1x3x5 | 2x3x3 | 1x3x7 | 2x3x4 | 3x3x3 | 2x3x5 |
| 344,605 (untiled) | 88.8 (70.7%) | 71.4 (70.3%) | 70.8 (59.1%) | 59.1 (60.7%) | 60.1 (52.2%) | 54.8 (50.9%) | 54.7 (45.9%) |
| 2,026,120 (tiled) | 617.7 (100%) | 491.7 (100.5%) | 414.9 (99.2%) | 368.5 (95.8%) | 323.2 (95.6%) | 290.5 (94.5%) | 264.2 (93.5%) |
| 6,655,000 (tiled) | 2,088 (95.6%) | 1,608 (99.3%) | 1,349 (98.6%) | 1,159 (98.4%) | 1,008 (99.0%)¹ | 900.7 (98.5%) | 809.1 (98.7%) |

**Weak scaling** (per-GPU throughput against 1 GPU)

| Series | 12 GPUs | 15 | 18 | 21 | 24 | 27 | 30 GPUs |
|---|---|---|---|---|---|---|---|
| 170k atoms/GPU, untiled | 424.4 (86.4%) | 420.6 (88.1%) | 424.0 (87.3%) | 424.5 (85.8%) | 428.3 (84.9%) | 419.6 (87.4%) | 434.1 (85.9%) |
| 1M atoms/GPU, tiled-keep | 3,076 (88.9%) | 3,027 (89.7%) | 3,040 (89.3%) | 2,994 (90.5%) | 3,093 (88.7%) | 3,035 (89.2%) | 3,141 (87.3%) |
| 1M atoms/GPU, tiled² | 3,842 (91.9%) | 3,769 (93.0%) | 3,805 (92.0%) | 3,682 (95.0%) | 3,882 (91.2%) | 3,800 (91.9%) | 3,846 (92.0%) |

¹ Two runs: the third ran (rank 22 logged 1,007.1 ms) but rank 0's output was lost when the job ended (srun gave up
its output 60 s into the job's shutdown). ² Against the 1-GPU recompute run of the host-offload jobs (2293307,
`ho-site` build, one run); 12–30 GPUs are `hx-site-w`.

At 30 GPUs: 8.23M atom-steps/s at 6.66M, 7.67M at 2.03M, 6.30M at 345k, 11.87M weak 170k, 9.60M weak 1M (tiled-keep),
7.84M weak 1M (tiled). Peak memory of rank 0: 1.00, 0.36, 0.11, 0.76, 3.43 and 3.51 GiB.

- **6.66M scales to 98.7% on 30 GPUs** (29.6× one GPU, 809 ms per step against an ideal 799). It is better from 15
  GPUs on than at 12 (95.6%), where its exposed halo is 102 ms per step (4.9%) against 2–16 ms (0.2–1.2%) from 15 on.
- **2.03M** holds 99–100% of its 12-GPU rate to 18 GPUs and 93.5–95.8% from 21, as its exposed halo rises from under
  0.3% of the step (12–18 GPUs) to 3–5% (21–30; 67k atoms per GPU at 30).
- **345k stops scaling at about 25 GPUs.** 11–17 ms of halo per step stays exposed at every count from 6 to 30 GPUs
  (15.2 ms at 12, 16.5 ms at 30) while the ideal step falls to 25.1 ms at 30, so the halo is 30% of the 54.7 ms step
  at 30 and 27 and 30 GPUs run at the same speed. At 24 GPUs (14.4k atoms per GPU) the efficiency is 52.2%, against
  #120's target of 70% at 15k atoms per GPU.
- **Weak scaling levels off at 85–92%** from 12 to 30 GPUs (#120's target is 95%). The exposed halo is 6–9% of the
  step at 170k/GPU and 4–6% at 1M/GPU (tiled-keep). The weak systems are cubes of unit cells, so the atoms per GPU
  vary by up to ±4% (975k–1,013k for "1M"); the efficiency is per-GPU throughput, which corrects for most of it.
- **The bumps follow the grid.** The counts whose grid cuts an axis in 2 (12, 18, 24, 30) are slower than their
  neighbours (15, 21, 27): at 345k, 18 GPUs is barely faster than 15 (70.8 against 71.4 ms) and 24 is slower than 21
  (60.1 against 59.1 ms); at 1M/GPU, 21 GPUs (1x3x7) is the best point and 30 (2x3x5) the worst. Those grids expose
  more halo (345k: 15.2–17.4 ms per step, against 10.7–14.5 ms on the others) although their ranks hold fewer ghosts
  per owned atom (345k: 0.92 at 24 GPUs against 1.02 at 21). Possibly the same cause as the 2-GPU dip below: with 2
  domains along an axis, a rank's two faces on it border the same rank. Load imbalance adds to some points (slowest
  rank's own work up to 1.15× the mean, 170k/GPU at 24 GPUs, the lowest point of that series). Job 2307082
  (`slurm/grid_ab.slurm`, queued) runs 12 and 18 GPUs on 2x2x3 / 1x3x4 / 1x2x6 and 2x3x3 / 1x3x6 / 1x2x9 (`dd.py --grid`).
- Figures: `figs/scale30.png`, `figs/speedup30.png`.

**Failures:** none. All 126 cases returned 0 on the first try. The warm-up took up to 375 s to import from GPFS on a
fresh node (gpu001, 30 GPUs) without a rendezvous timeout.

## Overlap at 2 and 3 GPUs (job 2297806, one node, 24 Nov)

`slurm/overlap_ab.slurm`: gpu018 only, `hx-site-w`, 40 steps, 3 repeats interleaved, no `--prof`. `TM_HALO_OVERLAP` 1 (on), 0
(off: one tile of the owned rows) and 2 (interior and boundary tiles, no overlap: the cost of the cut alone). ms per
step, mean of 3 (range):

| | 170k/GPU, 2 GPUs | 170k/GPU, 3 GPUs | 345k, 2 GPUs | 345k, 3 GPUs |
|---|---|---|---|---|
| overlap off | 405.5 (404.4–406.2), 91.3% | 412.5 (412.4–412.7), 90.2% | 405.9 (405.6–406.3), 92.1% | 276.7 (276.5–277.0), 90.1% |
| tiles cut, no overlap | 419.1 (416.2–424.3) | 411.0 (410.9–411.2) | — | — |
| overlap on | 406.4 (405.8–407.6), 91.1% | 394.9 (394.4–395.3), 94.2% | 402.9 (402.6–403.4), 92.8% | 263.0 (262.8–263.3), 94.8% |
| halo exposed, overlap off / on | 18.4 / 0.01 ms | 25.2 / 0.01 ms | 18.2 / 0.01 ms | 19.0 / 0.4 ms |

- **With the overlap off, efficiency falls from 2 to 3 GPUs** as it should (91.3% to 90.2% at 170k/GPU): 3 GPUs
  exchange more per rank (25 against 18 ms per step).
- **The overlap gains nothing at 2 GPUs** (406.4 against 405.5 ms at 170k/GPU; 3.0 ms at 345k) **and 17.7 ms at 3**
  (13.7 ms at 345k), which turns the falling trend into the 2-GPU dip.
- **The cut is the cost.** Cutting the owned rows into interior and boundary tiles without overlapping costs 13.6 ms
  per step at 2 GPUs and nothing at 3 (−1.5 ms). At 2 GPUs that uses up most of the 18 ms exchange the overlap hides.
  Why the cut costs that much only at 2 GPUs (1x1x2: both faces border the same rank) is not known yet. Choosing the
  overlap per graph, or a cheaper cut, would recover it (#120).
- Figure: `figs/overlap_ab.png`.

## Where the remaining gap goes (job 2292645, 3 GPUs on one node)

| | 29k atoms | 345k atoms |
|---|---|---|
| 1 GPU | 63.9 ms | 747 ms |
| Engine per GPU, overlap off | 21.3 ms (ideal 21.3) | 242–251 ms (ideal 249) |
| Halo exchange, overlap off | 9.3 ms (23 MB/step at 2.7 GB/s) | 37–44 ms (110 MB/step at 3.0 GB/s) |
| Overlap + copy-engine P2P | 29.1 ms (73%) | 262.5 ms (95%) |

The engine splits perfectly; what is left is the halo: its exchange at 2.7–3 GB/s and the cost of running it beside
the compute. Memory at 5M atoms per GPU tiled: 34.3 GiB on 1 GPU, 35.3 GiB per GPU on 3 (373k ghost rows, 7%).
Figure: `figs/gap.png`.

## Host offload with a domain halo (`e9779b7`–`3f2ad90`; jobs 2293307, 2293317/8)

Host offload keeps tiled layers' conv inputs in pinned host memory for the backward pass. It was refused with a halo;
now a conv input that its layer's forward exchange completes is copied after that exchange, and the ranks on a node
each take at most their share of the host memory (`TM_HOST_RANKS`). The halo overlap stays off while offloading.
Tests: `test_cuda_halo_with_host_offload` (bit-identical to the halo run without offload), and on Sulis the energies
of tiled and offload runs with the overlap off are equal at every logged step on 1, 3, 6 and 9 GPUs.

**Speed, 1M atoms/GPU, 32,768-row tiles (recompute):**

| GPUs | tiled, overlap on | offload | tiled, overlap off | offload, overlap off |
|---|---|---|---|---|
| 1 | 3,434 ms | 3,478 ms (+1.3%) | — | — |
| 3 | 3,532 ms | 3,592 ms (+1.7%) | 3,557 ms | 3,580 ms (+0.7%) |
| 6 | 3,653 ms | 3,913 ms (+7.1%) | 3,807 ms | 3,887 ms (+2.1%) |
| 9 | 3,616 ms | 3,898 ms (+7.8%) | 3,773 ms | 3,868 ms (+2.5%) |

Strong 2.0M: offload +1.2% on 1 GPU, +8.9% on 6, +14.7% on 9. Across nodes most of the cost is the halo overlap that
offload turns off; the offload itself costs 2–2.5%. These are single runs in the `ho-site` build. The same cases on
12, 18, 24 and 30 GPUs, 2 repeats each, are queued (`slurm/offload_speed.slurm`, jobs 2307103–6).

## Counts-only graph for domains (`d041a8d`–`b270bf9`; jobs 2293464, 2293577, 2293596)

Each rank kept its neighbour list (about 29 bytes per edge in the search, ~100 edges per atom) and the engine's sorted
copy: over half of a GPU at the capacity limit. `TM_DD_COUNTS` (default whenever the engine rebuilds edges from the
cell list) keeps only each atom's degree and ghost-neighbour count; the engine sorts the atoms in the domain's order
and rebuilds every tile's edges from the cell list.

- Tests (A100 and L40): `test_counts_only_graph_matches_stored_edges`, 8 ranks on 2 GPUs: energy, forces, stress,
  edges per atom, overlapped exchanges and a 30-step MD trajectory bit-identical to stored edges in the same plan, and
  to 1e-11 against the default stored-edge plan; plus the existing counts-only, edge-rebuild and offload tests.
- Speed, 1M atoms/GPU, tiled: 3,417 → 3,427 ms on 1 GPU (+0.3%), 3,539 → 3,533 ms on 3 (−0.2%).
- Torch's peak memory at 1M atoms: 2.86 → 0.39 GiB on 1 GPU, 3.42 → 1.22 GiB on 3.

## Capacity in fixed modes (jobs 2293308, 2293317/8, 2293465, 2293597; 18–19 Nov)

Largest SrTiO3 system that runs domain-decomposed MD (set-up and 2 steps), 40 GB A100s, MACE-OMAT-0 medium fp32,
32,768-row tiles, host keep off. `cap_dd.py` doubles, then bisects to within 15% (untiled: 10%); the true limit lies
between the last size that fitted and the first that failed (in brackets). Every failure was a CUDA out-of-memory error.

| GPUs | tiled | offload | tiled, counts-only | offload, counts-only | untiled |
|---|---|---|---|---|---|
| 1 | 6.84M (7.60M) | 8.64M (9.53M) | 7.02M (8.01M) | **10.49M** (11.50M) | 519k (553k) |
| 3 | 20.1M = 6.70M/GPU | 25.0M = 8.33M/GPU | 20.9M = 6.96M/GPU | **28.7M = 9.56M/GPU** | 1.37M = 458k/GPU |
| 6 (2 nodes) | 40.6M = 6.77M/GPU | 50.4M = 8.40M/GPU | — | — | — |
| 9 (3 nodes) | 60.8M = 6.76M/GPU | 76.3M = 8.47M/GPU | — | — | — |
| per GPU vs 1 GPU | 98–99% | 96–98% | 99% | 91% | 88% |

- **Host offload adds 24–26%**, and with the counts-only graph **53%** over tiled on one GPU.
- **Capacity scales with GPUs:** per-GPU capacity stays within 1–4% of 1 GPU up to 9 GPUs, tiled and offloaded.
  The search's 15% steps make these approximate; the offload + counts-only 3-GPU bracket (9.56–10.4M per GPU)
  overlaps the 1-GPU one (10.5–11.5M) only barely.
- **Untiled stops at about half a million atoms per GPU** (88% of 1 GPU with 3; ghost rows are a larger share of
  small domains). Offload cannot help: the one-tile mode left no conv input to offload (no size above the untiled
  limit fitted).
- The counts-only graph matters most with offload: tiled alone gains 3% (the arena, not the list, limits it), with
  offload the list is the largest remaining use of memory.
- These replace the 17 Nov table below, which mixed the engine's automatic choices (1 GPU untiled checkpointed).

## Capacity to 30 GPUs (jobs 2297418–24, 23–26 Nov)

`slurm/capacity_multi.slurm`, the same search (set-up and 2 MD steps per probe, bracket within 15%) on every rank of a job,
build `cg-site`, where tiled modes use the counts-only graph by default (its 1- and 3-GPU results match the 19 Nov
counts-only rows); overlap and host keep off. Largest system that ran (first size that failed), million atoms:

| GPUs | untiled | tiled | tiled + offload | per GPU: untiled / tiled / offload |
|---|---|---|---|---|
| 1 | 0.49 (0.55) | 6.84 (7.60) | 10.24 (11.24) | 0.49 / 6.84 / 10.24 |
| 3 | 1.37 (1.50) | 20.10 (22.46) | 30.14 (32.70) | 0.46 / 6.70 / 10.05 |
| 6 (2 nodes) | 2.66 (2.96) | 40.60 (44.99) | 55.45 (60.84) | 0.44 / 6.77 / 9.24 |
| 9 (3 nodes) | 3.65 (4.15) | 60.84 (67.41) | 83.89 (90.96) | 0.41 / 6.76 / 9.32 |
| 12 (4 nodes) | 4.85 (5.46) | 71.74 (80.97) | 107.42 (116.97) | 0.40 / 5.98 / 8.95 |
| 18 (6 nodes) | 7.21 (8.22) | 120.69 (135.00) | 165.38 (181.32) | 0.40 / 6.70 / 9.19 |
| 24 (8 nodes) | 9.53 (10.73) | 144.67 (162.31) | 218.07 (235.23) | 0.40 / 6.03 / 9.09 |
| 30 (10 nodes) | 12.03 (13.43) | 179.69 (201.77) | **270.05** (292.06) | 0.40 / 5.99 / 9.00 |

- **270M atoms on 30 GPUs** with offload (88% of 30 × one GPU), 180M tiled (88%), 12.0M untiled (82%). One MD step
  at those sizes took 34.3 s, 22.9 s and 1.2 s.
- **Per GPU it stays roughly flat** from 6 GPUs on: untiled 0.40–0.44M, offload 9.0–9.3M (10.0–10.2M on one node).
- **The tiled dip to ~6.0M per GPU at 12, 24 and 30 GPUs is the search's step, not a limit:** at 12 GPUs it fitted
  5.98M and failed 6.75M per GPU and tried nothing between, while 18 GPUs fitted 6.70M. Likewise untiled on 1 GPU
  (487k here, 519k on 19 Nov: 47³ cells was not tried this time). `figs/capacity30.png` (b) draws each bracket.
- **auto** (the engine's own choices) never fitted more than offload.
- Every failure was CUDA out of memory: some ranks ran out, and `cap_dd.py` killed the others ("killed" in the
  probes).


## First pass (15–16 Nov, automatic modes): strong scaling (acceptance: ≥90% at 170k atoms/GPU, ≥70% at 15k/GPU)

| Atoms | GPUs | Nodes | Grid | Atoms/GPU | ms/step | Speed-up | Efficiency | Ghosts/owned | Edge imb. |
|---|---|---|---|---|---|---|---|---|---|
| 29,160 | 1 | 1 | 1x1x1 | 29,160 | 66.2 | 1.00x | 100% | 0% | 1.000 |
| 29,160 | 2 | 1 | 1x1x2 | 14,580 | 39.2 | 1.69x | 84% | 40% | 1.003 |
| 29,160 | 3 | 1 | 1x1x3 | 9,720 | 34.8 | 1.90x | 63% | 59% | 1.005 |
| 29,160 | 6 | 2 | 1x2x3 | 4,860 | 24.3 | 2.72x | 45% | 123% | 1.007 |
| 29,160 | 9 | 3 | 1x3x3 | 3,240 | 19.3 | 3.43x | 38% | 155% | 1.010 |
| 344,605 | 1 | 1 | 1x1x1 | 344,605 | 767.5 | 1.00x | 100% | 0% | 1.000 |
| 344,605 | 2 | 1 | 1x1x2 | 172,303 | 406.9 | 1.89x | **94%** | 17% | 1.000 |
| 344,605 | 3 | 1 | 1x1x3 | 114,868 | 298.2 | 2.57x | 86% | 23% | 1.010 |
| 344,605 | 6 | 2 | 1x2x3 | 57,434 | 162.6 | 4.72x | 79% | 44% | 1.012 |
| 344,605 | 9 | 3 | 1x3x3 | 38,289 | 112.7 | 6.81x | 76% | 52% | 1.022 |
| 2,026,120 | 1 | 1 | 1x1x1 | 2,026,120 | 5,403 | 1.00x | 100% | 0% | 1.000 |
| 2,026,120 | 2 | 1 | 1x1x2 | 1,013,060 | 2,969 | 1.82x | 91% | 10% | 1.000 |
| 2,026,120 | 3 | 1 | 1x1x3 | 675,373 | 1,712 | 3.16x | 105% | 13% | 1.005 |
| 2,026,120 | 6 | 2 | 1x2x3 | 337,687 | 1,100 | 4.91x | 82% | 24% | 1.006 |
| 2,026,120 | 9 | 3 | 1x3x3 | 225,124 | 602 | 8.97x | **100%** | 27% | 1.011 |

**Reading the strong-scaling table**
- The 2.0M 1- and 2-GPU runs took 40 steps (30 timed). The others took 60 (50 timed).
- The superlinear 3-GPU point and the 100% 9-GPU point of 2.0M came from the engine's automatic choices: the 1-GPU
  baseline recomputed (above the untiled limit) and the multi-GPU runs did not. The fixed-mode runs above replace
  these rows.

**Against the targets**
- **170k atoms/GPU:**
  - 94% at 2 GPUs (345k atoms) and 91% at 2 GPUs (2.0M) meet the target.
  - The 170k/GPU weak series below gives 84–86% from 3 to 9 GPUs, which does not.
- **15k atoms/GPU:** 84% at 2 GPUs (29k atoms) meets the target. At 3+ GPUs the 29k system has under 10k
  atoms per GPU, below the target's range.

## First pass: weak scaling (acceptance: ≥95% to 8 GPUs)

Efficiency is per-GPU throughput (atom-steps/s per GPU) relative to 1 GPU, because the atoms per GPU differ
by a few %.

| Series | GPUs | Nodes | Atoms | Atoms/GPU | ms/step | Atom-steps/s/GPU | Efficiency | Ghosts/owned |
|---|---|---|---|---|---|---|---|---|
| 170k | 1 | 1 | 163,840 | 163,840 | 364.2 | 4.50e5 | 100% | 0% |
| 170k | 2 | 1 | 344,605 | 172,303 | 407.6 | 4.23e5 | 94% | 17% |
| 170k | 3 | 1 | 519,115 | 173,038 | 446.7 | 3.87e5 | 86% | 20% |
| 170k | 6 | 2 | 1,026,895 | 171,149 | 452.9 | 3.78e5 | 84% | 30% |
| 170k | 9 | 3 | 1,503,815 | 167,091 | 437.0 | 3.82e5 | 85% | 35% |
| 1M | 1 | 1 | 975,560 | 975,560 | 2,721 | 3.58e5 | 100% | 0% |
| 1M | 2 | 1 | 2,026,120 | 1,013,060 | 2,972 | 3.41e5 | 95% | 10% |
| 1M | 3 | 1 | 2,963,520 | 987,840 | 3,083 | 3.20e5 | 89% | 13% |
| 1M | 6 | 2 | 5,955,080 | 992,513 | 2,968 | 3.34e5 | 93% | — |
| 1M | 9 | 3 | 8,857,805 | 984,201 | 2,986 | 3.30e5 | 92% | — |

The 6- and 9-GPU 1M rows first hung (see "Fixed: weak-1M hang" below). The numbers here are the rerun of 17 Nov
(jobs 2289701/2) with the fix, without the halo overlap. With the overlap and copy-engine P2P the same two cases run
at 2,656 and 2,677 ms/step (104% and 103%; "Halo overlap" below).

Without the overlap, weak scaling flattens at about 85% (170k/GPU) and 89–93% (1M/GPU) from 3 GPUs on. Going from
one node to three adds almost nothing at 170k/GPU (86% → 85%), so the loss is not inter-node.

## Network probe: 345k atoms on 2 GPUs

| Layout | ms/step |
|---|---|
| 2 GPUs in one node (PCIe) | 406.9 |
| 1 + 1 GPUs over two nodes (InfiniBand, no GPU Direct RDMA) | 451.3 (+11%) |

## Step-time split (synchronised timers, ms per step, slowest rank)

"Engine" is the TurboMACE call on the rank's own atoms plus ghosts. "Halo exchange" is the per-layer halo
exchange inside compute.

| Atoms | GPUs | Step | Engine | Halo exchange | Ghost updates | Rebuilds | Rest |
|---|---|---|---|---|---|---|---|
| 29,160 | 1 | 65.1 | 62.2 | 0.0 | 0.04 | 0.50 | 2.2 |
| 29,160 | 3 | 34.8 | 22.0 | 9.2 | 0.38 | 0.66 | 2.5 |
| 29,160 | 9 | 19.2 | 8.4 | 6.1 | 0.71 | 0.63 | 2.9 |
| 344,605 | 1 | 768.2 | 761.8 | 0.0 | 0.05 | 3.79 | 2.6 |
| 344,605 | 3 | 302.4 | 258.3 (min 247.0) | 37.1–46.0 | 0.52 | 3.13 | 2.4 |
| 344,605 | 9 | 113.2 | 79.3–85.5 | 20.2–23.2 | 0.80 | 1.80 | 3.2 |

**What the split shows: the halo exchange, not the engine, is what stops the scaling.**
- At 345k atoms on 3 GPUs, the engine takes 258 ms against an ideal 762/3 = 254 ms. So the 23% of
  ghost atoms cost only about 2%, because ghost rows are skipped after the first layer.
- The per-layer exchange then adds 37–46 ms (13–15% of the step), even inside one node.
- On 9 GPUs it is 20–23 ms of 113 ms (19%). At 29k atoms it is 6 ms of 19 ms (31%).

In these runs it ran synchronously between layers (NCCL `batch_isend_irecv` per direction, column-chunked
through `halo_buffer_mb`), not overlapped with compute. The sections below follow up: the NCCL transports, an
overlap of the exchange with the interior atoms' work, and how many of the ghost rows are needed.

## Fixed: weak-1M at 6 and 9 GPUs hung (NCCL watchdog, 10 min)

**Jobs and symptoms**
- Jobs 2285756 (6.0M atoms, 1x2x3, 2 nodes) and 2285757 (8.9M atoms, 1x3x3, 3 nodes).
- Both stopped in the first steps. The NCCL watchdog fired at 600 s; the 6-GPU job's log ends with:

  ```
  rank0,2,3,5: last enqueued 9 (COALESCED = batch_isend_irecv), completed 8
  rank1,4:     stuck in ALLREDUCE seq 4
  ```

**Cause:** a rank-local decision. `DomainSystem._set_halo` sized each rank's halo column chunks from its own
row count, so with `halo_buffer_mb` limiting the buffer, ranks with more halo rows split a layer's exchange into
more rounds than their neighbours. The ranks then issued different numbers of `batch_isend_irecv` calls and the
one with fewer moved on to the next all-reduce. One node at 1x1x3 has equal rows on every rank, which is why it
completed.

**Fix:** the chunk width now comes from the largest rank's rows (one all-reduce at each halo set-up), so every rank
runs the same rounds (commit cc3c5ef on `sulis-dev`, #120; test: the uneven-rows check in
`tests/domain_decomposition/test_domain_decomposition.py`). Reruns at 6 and 9 GPUs (jobs 2289701/2, 17 Nov) ran
four versions each without a hang.

## NCCL transports (`nccl_probe.py`, 16 Nov)

**Inside one node.** All three GPU pairs are `SYS` in `nvidia-smi topo -m` (different NUMA nodes, no NVLink):

| Transport | Pairs | 3-GPU ring (each GPU sends to and receives from both others) |
|---|---|---|
| Default (NCCL picks `SHM`, through host memory) | 12–20 GB/s | ~2 GB/s |
| `NCCL_P2P_LEVEL=SYS` (forced P2P) | worse than default | worse than default |
| `NCCL_P2P_LEVEL=SYS NCCL_P2P_USE_CUDA_MEMCPY=1` (copy-engine P2P) | — | ~4.2 GB/s |

**Between nodes** (job 2289700, 1 GPU on each of 2 nodes, `NET/IB` on mlx5_0, GPU Direct RDMA disabled):

| Message | One way 0→1 | Both ways at once | 1→0 alone |
|---|---|---|---|
| 4 MB | — | 3.5 GB/s | 3.4 GB/s |
| 64 MB | 12.1 GB/s | 3.9 GB/s | 3.6 GB/s |
| 256 MB | 12.3 GB/s | 3.9 GB/s | 3.6 GB/s |

`NCCL_NET_GDR_LEVEL=SYS` and `NCCL_NET_GDR_READ=1` measured the same (GPU Direct RDMA stays off). The halo exchange
sends both ways at once, so between nodes it gets ~4 GB/s, like copy-engine P2P inside a node. Why 1→0 alone is
slower than 0→1 was not investigated.

## Halo overlap (`TM_HALO_OVERLAP=1`, 17 Nov; now commits `f69c932`–`0fddb1c` on `sulis-dev`)

**What it does.** The owned atoms are ordered interior (no ghost neighbour) then boundary, and each domain's layers
run as tiles cut at the interior rows. Forward, the interior tile's layer runs while the ghost rows are in flight;
backward, the boundary tiles run first and the interior tiles while the ghost gradients go back. The exchange
callback runs on its own thread, and `DomainSystem` runs NCCL on a side stream and waits for that stream only. The
first call runs the same order without the overlap (a warm-up: with copy-engine P2P, cuBLAS's first-use module
loading inside the overlap deadlocked against NCCL's proxy thread). Results are bit-identical to the non-overlapped
3-class order and agree with the default order to 1e-11.

"Halo not hidden" is `TM_HALO_TIME=1`: CUDA events around each exchange round's wait on the stream, per step.

**345k atoms, 3 GPUs, one node (1x1x3):**

| Version | ms/step | Halo not hidden |
|---|---|---|
| Default NCCL | ~295 | 37–45 ms |
| Forced P2P | ~304 | 45–53 ms |
| Copy-engine P2P | ~277 | 16–24 ms |
| Overlap (default NCCL) | 267–273 | 3.5–10 ms (backward 0) |
| Overlap + copy-engine P2P | 261–262 | 0.1–0.4 ms |

**Weak 1M across nodes** (jobs 2289701/2, 50 timed steps; halo times are the mean over ranks, max in brackets):

| Version | 6 GPUs (2 nodes): ms/step | Halo not hidden | 9 GPUs (3 nodes): ms/step | Halo not hidden |
|---|---|---|---|---|
| `main` env build (cc3c5ef) | 2,968 | — | 2,986 | — |
| 63998ed, overlap off | 2,980 | 426 (460) ms | 2,988 | 452 (494) ms |
| Overlap | 2,722 (−8.6%) | 152 (191) ms | 2,712 (−9.2%) | 154 (200) ms |
| Overlap + copy-engine P2P | **2,656 (−10.9%)** | 96 (135) ms | **2,677 (−10.4%)** | 128 (172) ms |

- Atom-steps/s: 6 GPUs 2.24M, 9 GPUs 3.31M, i.e. 104% and 103% per GPU of the 1-GPU 1M rate (3.58e5). The 1-GPU
  baseline ran on another node on 15 Nov, so read these as "no loss", not as a gain.
- Without the overlap the exchange call takes 300–450 ms per step. Across nodes the overlap hides about two-thirds
  of it; the 100–130 ms left (~4% of the step) is the inter-node transfer the interior work cannot cover.

## Ghost rows actually needed (`halo_rows.py`, job 2290226)

Rows the exchange sends per layer (all ranks), and the fraction that is needed: by an edge of the neighbour list
(cutoff + skin, i.e. an exact trim at each rebuild), or by an edge within the model cutoff at the start positions
(the floor of a per-step trim):

| Atoms | Grid | Ghost rows sent | Feed a list edge | Within the cutoff (6.0 Å) |
|---|---|---|---|---|
| 29k | 1x1x3 | 17,496 | 96.9% | 72.2% |
| 29k | 1x3x3 | 45,522 | 85.4% | 63.8% |
| 345k | 1x1x3 | 82,957 | 96.3% | 75.0% |
| 345k | 1x3x3 | 185,799 | 91.9% | 71.1% |
| 3.0M | 1x1x3 | 381,024 | 97.2% | 72.2% |

The longest list edge is 6.5 Å (cutoff + skin), as expected. A trim at each rebuild saves 3–4% on slab grids and
8–15% on 1x3x3; a per-step selection would save 25–36% but needs a mask exchange every step. Not implemented: on one
node the overlap hides the halo; across nodes or with small domains the per-step selection is the one worth having.

## Capacity, automatic modes (`cap_dd.py`, jobs 2290571/2 and 2289701/2, 17 Nov; superseded by the fixed-mode table above)

Largest SrTiO3 system that runs domain-decomposed MD (set-up and 2 steps, i.e. three force calls; no forced
rebuild), 40 GB A100s, MACE-OMAT-0 medium fp32, build 63998ed with the overlap off. Each size is a fresh process;
the search doubles from 4M atoms per GPU, then bisects to within 10%. "Untiled" is `engine.auto_tile = False` (with
domains a rank's owned rows as one tile; on 1 GPU untiled with automatic checkpointing); "tiled" the default, the
engine choosing tiles when a call does not fit. Every failure was a CUDA out-of-memory error.

| GPUs | Nodes | Untiled max | Per GPU | Tiled max | Per GPU | Tiled per GPU vs 1 GPU | First tiled failure |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 663,255 | 663k | 7,407,720 | 7.41M | 100% | 8.0M |
| 3 | 1 | 1,642,545 | 548k | 21,257,640 | 7.09M | 96% | 22.9M |
| 6 | 2 | 3,292,515 | 549k | **42,448,320** | 7.07M | 95% | 45.6M |
| 9 | 3 | 4,851,495 | 539k | **62,435,840** | 6.94M | 94% | 67.4M |

- **Capacity scales across nodes almost linearly.** Each GPU keeps 94–96% of the single-GPU tiled limit; the
  loss is about what the ghost atoms take (on 3 GPUs at the limit, 472k ghosts per 7.09M owned atoms, ~7%; the 6-
  and 9-GPU grids split two axes, so more).
- **Tiling raises capacity 11–13x.** Untiled the engine needs ~55 KB/atom of device memory (`used_gib` near 38 GB
  at the limit; torch's own peak is only 1.5 GB). With domains the untiled limit per GPU is 17% below the 1-GPU
  one, because the ghost rows go through the same single tile.
- **Near the tiled limit** the tile chooser drops from 32,768-row tiles to 8,192. Step time at the limit: ~27–29 s
  (6.9–7.1M atoms per GPU).
- **Not the single-GPU maximum.** Plain single-GPU MD uses the counts-only graph and host offload from 2^20 atoms,
  which the domain path did not then; since 18 Nov it does (fixed-mode table above).

## Not covered
- **Offload speed above 9 GPUs**, and repeats of the 1–9 GPU offload and recompute runs (one run each): jobs
  2307103–6 queued for 12–30 GPUs.
- **Whether the grid shape causes the bumps** from 12 GPUs on: job 2307082 queued.
- **Why the interior/boundary cut costs 13.6 ms per step at 2 GPUs** and nothing at 3; no per-graph choice of the
  overlap yet.
- **#120's targets** of 70% strong scaling at 15k atoms per GPU (52.2% at 14.4k) and 95% weak scaling (85–92%): the
  exposed halo across nodes is what is left (fewer bytes, below).
- **The NCCL connection reset** in 2295043 (6 GPUs, 6.66M, repeat 1): seen once, passed on the retry, not explained.
- **Counts-only speed across nodes** (its capacity to 30 GPUs is in the table above; speed only on 1 and 3 GPUs).
- **Scaling beyond 30 GPUs** (10 nodes); the low-priority pool allows 10 nodes per user.
- **Balancing:** no `rebalance`. The edge imbalance is at most 1.024.
- **Overlap at 29k atoms on 9 GPUs**, where the halo was a third of the step.
- **Capacity with neighbour-list rebuilds** (the probes run 2 steps without a forced rebuild), and the plain
  single-GPU MD maximum on a 40 GB A100.
- **The halo transfer itself** (2.7–3 GB/s inside a node, ~4 GB/s both ways between nodes): fewer bytes (fp32/bf16
  halo rows, only the channels the next layer reads) not tried.
