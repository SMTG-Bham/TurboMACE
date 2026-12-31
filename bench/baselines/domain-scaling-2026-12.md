# Domain MD scaling on B200 and A100

The eight-GPU B200 runs missed all three [#120](https://github.com/SMTG-Bham/TurboMACE/issues/120)
targets. Strong scaling reached **60.72%** at 15k atoms per GPU (target 70%)
and **89.38%** at 172k (target 90%). Weak scaling at a million atoms per GPU
reached **86.92%** (target 95%). The largest gap is in the smallest domains.

These tables recompute the rates from archived runs. Both studies used
MACE-OMAT-0 medium fp32, rattled SrTiO₃, NVT Langevin at 300 K with a
2 fs step, 0.5 Å skin, one rank per GPU and NCCL. Timings cover step 10
through the last log, including neighbour rebuilds. They use the original
rank-zero interval. New runs record the maximum interval across ranks.
Keep the two timing protocols in separate reports.

Each row shows the median step time and the median global rate across
repeats without `--prof`. Some Sulis runs recorded CUDA events as
[described below](#exposed-halo-time). Rate/GPU divides the global rate by GPU count.
Efficiency divides that result by the one-GPU rate for the same series.
Spread is the rate range divided by its median. The Sulis archive also
reports means, so the last digits can differ. The workloads, memory
modes and connections differ between studies. Compare each series to
its own single-GPU result.

## One B200 node, 11 December 2026

Baskerville NCR, eight B200 GPUs with NVLink 5, build `da058107`, CUDA
13.3, PyTorch 2.9.1 and NCCL 2.27.7. Job 1003954 used automatic memory
planning. Each point has two repeats. The strong cases have 100 and
50 timed steps respectively, and the weak case has 30.

| Workload | GPUs | Nodes | Atoms/GPU | ms/step | Atom-steps/s | Rate/GPU | Efficiency | Spread |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Strong, 121,945 atoms | 1 | 1 | 121,945 | 100.50 | 1,213,371 | 1,213,371 | 100.00% | 0.02% |
| Strong, 121,945 atoms | 2 | 1 | 60,972 | 55.95 | 2,179,788 | 1,089,894 | 89.82% | 0.01% |
| Strong, 121,945 atoms | 4 | 1 | 30,486 | 30.88 | 3,949,430 | 987,357 | 81.37% | 0.06% |
| Strong, 121,945 atoms | 8 | 1 | 15,243 | 20.70 | 5,893,839 | 736,730 | 60.72% | 0.05% |
| Strong, 1,373,125 atoms | 1 | 1 | 1,373,125 | 1,107.44 | 1,239,914 | 1,239,914 | 100.00% | 0.21% |
| Strong, 1,373,125 atoms | 2 | 1 | 686,562 | 606.89 | 2,262,558 | 1,131,279 | 91.24% | 0.11% |
| Strong, 1,373,125 atoms | 4 | 1 | 343,281 | 305.29 | 4,497,849 | 1,124,462 | 90.69% | 0.22% |
| Strong, 1,373,125 atoms | 8 | 1 | 171,641 | 154.88 | 8,866,040 | 1,108,255 | 89.38% | 0.09% |
| Weak, 1M atoms/GPU | 1 | 1 | 975,560 | 786.93 | 1,239,707 | 1,239,707 | 100.00% | 0.16% |
| Weak, 1M atoms/GPU | 2 | 1 | 1,013,060 | 917.36 | 2,208,654 | 1,104,327 | 89.08% | 0.16% |
| Weak, 1M atoms/GPU | 4 | 1 | 1,005,446 | 918.90 | 4,376,722 | 1,094,180 | 88.26% | 0.16% |
| Weak, 1M atoms/GPU | 8 | 1 | 1,001,008 | 928.99 | 8,620,146 | 1,077,518 | 86.92% | 0.10% |

## Sulis A100 nodes, 18–23 November 2026

Three A100 PCIe 40 GB GPUs per node, 100 Gb/s InfiniBand, build `hx-site-w`,
halo overlap enabled, three repeats of 30 timed steps. The 345k strong
and 170k weak cases use untiled execution. The 1M weak case uses
`tiled-keep`. Jobs 2295043 and 2295044 supplied the six- and nine-GPU
points after the earlier startup failures.

| Workload | GPUs | Nodes | Atoms/GPU | ms/step | Atom-steps/s | Rate/GPU | Efficiency | Spread |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Strong, 344,605 atoms | 1 | 1 | 344,605 | 753.28 | 457,475 | 457,475 | 100.00% | 0.51% |
| Strong, 344,605 atoms | 2 | 1 | 172,302 | 409.66 | 841,206 | 420,603 | 91.94% | 1.81% |
| Strong, 344,605 atoms | 3 | 1 | 114,868 | 264.43 | 1,303,185 | 434,395 | 94.95% | 0.31% |
| Strong, 344,605 atoms | 6 | 2 | 57,434 | 149.54 | 2,304,357 | 384,060 | 83.95% | 0.14% |
| Strong, 344,605 atoms | 9 | 3 | 38,289 | 108.95 | 3,162,821 | 351,425 | 76.82% | 0.57% |
| Weak, 170k atoms/GPU | 1 | 1 | 163,840 | 355.33 | 461,095 | 461,095 | 100.00% | 2.03% |
| Weak, 170k atoms/GPU | 2 | 1 | 172,302 | 408.02 | 844,588 | 422,294 | 91.59% | 2.64% |
| Weak, 170k atoms/GPU | 3 | 1 | 173,038 | 397.38 | 1,306,342 | 435,447 | 94.44% | 0.43% |
| Weak, 170k atoms/GPU | 6 | 2 | 171,149 | 413.50 | 2,483,438 | 413,906 | 89.77% | 0.06% |
| Weak, 170k atoms/GPU | 9 | 3 | 167,091 | 412.30 | 3,647,387 | 405,265 | 87.89% | 0.15% |
| Weak, 1M atoms/GPU | 1 | 1 | 975,560 | 2,655.94 | 367,313 | 367,313 | 100.00% | 0.66% |
| Weak, 1M atoms/GPU | 2 | 1 | 1,013,060 | 2,924.49 | 692,811 | 346,406 | 94.31% | 0.49% |
| Weak, 1M atoms/GPU | 3 | 1 | 987,840 | 2,879.33 | 1,029,238 | 343,079 | 93.40% | 0.71% |
| Weak, 1M atoms/GPU | 6 | 2 | 992,513 | 2,943.44 | 2,023,172 | 337,195 | 91.80% | 0.13% |
| Weak, 1M atoms/GPU | 9 | 3 | 984,201 | 2,932.86 | 3,020,190 | 335,577 | 91.36% | 0.14% |

## Verification and reproduction

The largest absolute potential-energy difference across the selected
strong-scaling repeats and GPU counts was 3.99 × 10⁻⁹ eV/atom on B200
and 1.78 × 10⁻⁹ eV/atom on A100. Weak-scaling repeats of each cell
agreed to the precision of the log. Different weak cell sizes have
different trajectories and require separate references.

Use the archived `records.jsonl` files under `bench/baselines/` in the
TurboMACE data store. The B200 file is in `b200-dd-2026-12-11` (Git blob
`233b567ec914454698ce3eca811b576102ab7af1`). The A100 file is in
`sulis-dd-2026-11` (Git blob `7213f63aed5fc696ae0e4678a03627b981d198a2`).
Set `B200` and `SULIS` to those files. These records predate automatic
model and binary hashes. The associated run notes identify the builds.

```bash
turbomace bench domain --scaling "$B200" --jobs 1003954 --tag 'strong15-rep[12]'
turbomace bench domain --scaling "$B200" --jobs 1003954 --tag 'strong170-rep[12]'
turbomace bench domain --scaling "$B200" --jobs 1003954 --tag 'weak1M-rep[12]' --weak-atoms 1000000

sulis=(--jobs 2292731 2292732 2295043 2295044 --gpus 1,2,3,6,9 --repeats 3)
turbomace bench domain --scaling "$SULIS" "${sulis[@]}" --tag 's345k-r[123]'
turbomace bench domain --scaling "$SULIS" "${sulis[@]}" --tag 'w170k-r[123]' --weak-atoms 170000
turbomace bench domain --scaling "$SULIS" "${sulis[@]}" --tag 'w1M-r[123]' --weak-atoms 1000000
```

For an updated B200 comparison, start with the same two strong cells
and separate the halo wait from transfer time using `--prof`. Recheck
the weak case on the same build. Record ghost rows, energy differences,
host RSS and device memory in addition to throughput. Keep Gloo and
NCCL in separate series.


## Check profile coverage

The B200 profile with 121,945 atoms on eight GPUs records only rank 0.
It reports 2.029 ms per step waiting at the halo barrier and 0.766 ms
in the transfer callback. A busy rank can reach the barrier late and
report a shorter wait. Recover all eight ranks before deciding whether
to change the partition or the transfer. The synchronisation also
perturbs overlap. Use the unprofiled series above for performance claims.

The rank check found **14 complete profiles in 17 launches** in the two
archives. Besides that B200 profile, the two nine-GPU Sulis profiles
lack ranks 0–5 (`prof-r18`) and 0, 2, 4 (`prof-r41`). The issue affects
the rank breakdown. The separate `DD` timing and energy rows remain usable.

```bash
turbomace bench domain --rank-summary "$SULIS" --tag sp18-g3-prof --gpus 3
turbomace bench domain --rank-summary "$SULIS" --tag sp41-g3-prof --gpus 3
# This archived profile should fail with missing ranks 1 through 7.
turbomace bench domain --rank-summary "$B200" --tag prof15 --gpus 8
```

Job 2292645 on Sulis has three ranks, each with 50 measured steps.
All values are ms per step. Each range is the minimum to maximum over
ranks of that rank's mean time. The three step times in each run agree
to the printed 0.01 ms.

| Total atoms | Step | Engine | Halo wait | Halo transfer |
| ---: | ---: | ---: | ---: | ---: |
| 29,160 | 34.71 | 21.265–21.568 | 0.210–0.484 | 8.955–8.966 |
| 344,605 | 294.77 | 242.235–250.893 | 0.340–7.195 | 36.911–37.253 |

On this allocation, inspect transport before tuning the load split.
The transfer callback took longer than the barrier on every rank. In a
separate 344,605-atom comparison (job 2289699), `probe-default` measured
35.707–36.020 ms in that callback, compared with 48.120–48.176 ms for
`probe-p2p_sys`. Repeat both without profiling to measure a speed change.

### Exposed halo time

In the Sulis archive above, 295 launches had a complete, unambiguous set of
CUDA events on all ranks (4,477 of 4,626 `HALO` rows). Of 363 `DD` launches
with events under the same job, log and tag, 62 reused a tag across GPU
counts while the events omitted that count, and six lacked ranks. One
additional event had no matching launch. Keep those rows out of comparisons.
The check uses job and rank identities, never a guess from rounded times.

The table uses **344,605 atoms**, untiled, with 30 timed steps. Values are
milliseconds per step, the median of three repeats. For each repeat take
the median over ranks for each event column and the maximum over ranks
for the last column. Step time uses the archived rank-zero interval.
A displayed 0.00 can mean a wait below 0.005 ms on those builds.

| Job | GPUs / nodes | Overlap | Step | Callback | Forward gap | Reverse gap | Combined gap | Largest combined gap |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2297806 | 3 / 1 | off | 276.58 | 17.32 | 8.42 | 9.03 | 17.34 | 22.89 |
| 2297806 | 3 / 1 | on | 262.93 | 43.57 | 0.23 | 0.00 | 0.24 | 0.73 |
| 2295043 | 6 / 2 | on | 149.54 | 50.56 | 15.57 | 0.00 | 15.57 | 15.77 |
| 2295044 | 9 / 3 | on | 108.95 | 44.26 | 14.68 | 0.00 | 14.69 | 15.16 |
| 2297413 | 30 / 10 | on | 54.91 | 23.75 | 8.17 | 8.39 | 16.52 | 17.75 |

On a single node the callback grew while the exposed gap nearly vanished.
Across two and three nodes, look at forward exchange first. At ten nodes
both directions are worth measuring. In the first 30-GPU repeat the largest
forward gap was on rank 16 and the largest reverse gap on rank 8. The largest
combined gap, 17.94 ms, was on rank 6. Adding the two direction maxima
overstates the waiting on every rank. Each event interval can include a late
sender. Keep arrival delays separate when comparing a communication model.

To reproduce the table run the commands below for each repeat. These event
runs omit the synchronising barriers of `--prof`. Time the same jobs with
`TM_HALO_TIME` off as well before claiming a speedup on another build.

```bash
for i in 1 2 3; do
    for overlap in 0 1; do
        turbomace bench domain --rank-summary "$SULIS" --events --job 2297806 \
            --gpus 3 --tag "s345k-ov${overlap}-g3-r$i"
    done
    for point in 2295043:6 2295044:9 2297413:30; do
        turbomace bench domain --rank-summary "$SULIS" --events --job "${point%:*}" \
            --gpus "${point#*:}" --tag "s345k-r$i"
    done
done
```

### Interpreting the energy check on small hosts

Keep the scaling limit of 1e-8 eV/atom. The same limit on a small fp32
box can detect summation order alone. In a CPU Gloo control with
MP-0b2 small and fp32 splines, a 4 × 4 × 4 SrTiO₃ box (320 atoms)
already differed by 2.67e-8 eV/atom between one and two ranks at the
same initial positions. A diagnostic replay ordered each receiver's
neighbours by global sender id. On six fixed frames (steps 0, 1, 2, 5,
10 and 20 from the one-rank run), this removed every per-atom energy
difference. Force components still differed by up to 5.11e-7 eV/Å, so
independent trajectories could diverge again. At fp64 with the regular
order, the maximum differences were 1.43e-15 eV/atom in total energy
and 1.73e-14 eV/Å in force. Check fixed coordinates and fp64 when
diagnosing small host controls. This comparison does not test CUDA.
