# SM80 virial and energy reductions

All comparisons start at #1044 (`ccfef376`). The A100 implementation
of the virial sum now uses the same warp reduction as the B200.
The energy sum in the gradient clearing kernel uses one warp after
the block shares its inputs. Both changes retain the addition order.
The B200 energy experiment had mixed results, so its dispatch stays unchanged.

## Isolated A100 trials

Times in µs per call. Each pair is baseline → candidate. The first trial
times the kernel that accumulates the virial with edge derivatives.
The second times gradient clearing including energy reduction. A dash
indicates a different force kernel. Profiles are separate from wall time.

| System | Precision | Virial kernel | Full call | Clear and sum kernel | Full call |
| --- | --- | ---: | ---: | ---: | ---: |
| Si 64 | fp32 | — | 200.9 → 198.7 | 3.2 → 2.8 | 201.4 → 201.1 |
| Si 64 | mixed | — | 199.2 → 200.1 | 3.1 → 2.7 | 202.9 → 202.3 |
| Si 64 | fp64 | 14.2 → 12.4 | 287.5 → 286.5 | 3.5 → 3.1 | 288.6 → 288.2 |
| Si 512 | fp32 | 17.2 → 16.1 | 562.4 → 567.5 | 4.6 → 4.2 | 567.5 → 568.3 |
| Si 512 | mixed | 17.2 → 15.9 | 515.1 → 513.5 | 4.5 → 4.1 | 516.3 → 516.1 |
| Si 512 | fp64 | 19.9 → 20.4 | 874.6 → 880.4 | 5.1 → 4.8 | 881.8 → 873.4 |
| Si 4096 | fp32 | 47.6 → 38.4 | 3,191.3 → 3,179.3 | 13.8 → 13.0 | 3,197.2 → 3,196.0 |
| Si 4096 | mixed | 48.0 → 38.6 | 2,674.2 → 2,663.1 | 14.4 → 13.5 | 2,677.2 → 2,677.7 |
| Si 4096 | fp64 | 59.8 → 50.1 | 5,390.9 → 5,396.7 | 19.6 → 19.1 | 5,395.9 → 5,411.4 |
| SrTiO₃ 5000 | fp32 | 76.5 → 65.4 | 5,715.0 → 5,718.9 | 20.7 → 20.3 | 5,722.3 → 5,740.1 |
| SrTiO₃ 5000 | mixed | 78.6 → 66.5 | 4,906.8 → 4,900.6 | 21.5 → 20.5 | 4,896.6 → 4,893.6 |
| SrTiO₃ 5000 | fp64 | 92.3 → 80.2 | 9,739.6 → 9,736.3 | 26.4 → 25.9 | 9,721.8 → 9,757.8 |

## Combined trials

Wall time in µs and throughput in millions of atom-steps per second.
All calls request energy, forces and the strain derivative. The B200
build is an unchanged-architecture control. Interpret small changes
in full calls alongside the isolated kernel timings.

| GPU | System | Precision | Time | Change | Throughput |
| --- | --- | --- | ---: | ---: | ---: |
| A100 | Si 64 | fp32 | 200.2 → 198.1 | -1.07% | 0.320 → 0.323 |
| A100 | Si 64 | mixed | 201.8 → 200.0 | -0.85% | 0.317 → 0.320 |
| A100 | Si 64 | fp64 | 287.8 → 283.3 | -1.56% | 0.222 → 0.226 |
| A100 | Si 512 | fp32 | 562.0 → 564.5 | +0.44% | 0.911 → 0.907 |
| A100 | Si 512 | mixed | 514.6 → 512.7 | -0.38% | 0.995 → 0.999 |
| A100 | Si 512 | fp64 | 871.8 → 870.9 | -0.11% | 0.587 → 0.588 |
| A100 | Si 4096 | fp32 | 3,171.5 → 3,163.6 | -0.25% | 1.291 → 1.295 |
| A100 | Si 4096 | mixed | 2,663.3 → 2,666.0 | +0.10% | 1.538 → 1.536 |
| A100 | Si 4096 | fp64 | 5,376.8 → 5,359.8 | -0.32% | 0.762 → 0.764 |
| A100 | SrTiO₃ 5000 | fp32 | 5,712.8 → 5,701.3 | -0.20% | 0.875 → 0.877 |
| A100 | SrTiO₃ 5000 | mixed | 4,890.7 → 4,880.8 | -0.20% | 1.022 → 1.024 |
| A100 | SrTiO₃ 5000 | fp64 | 9,689.0 → 9,672.1 | -0.17% | 0.516 → 0.517 |
| B200 | Si 64 | fp32 | 114.9 → 115.8 | +0.73% | 0.557 → 0.553 |
| B200 | Si 64 | mixed | 122.7 → 122.7 | +0.06% | 0.522 → 0.521 |
| B200 | Si 64 | fp64 | 162.0 → 161.8 | -0.15% | 0.395 → 0.396 |
| B200 | Si 512 | fp32 | 260.5 → 260.5 | -0.01% | 1.966 → 1.966 |
| B200 | Si 512 | mixed | 250.6 → 250.8 | +0.06% | 2.043 → 2.042 |
| B200 | Si 512 | fp64 | 403.1 → 403.0 | -0.02% | 1.270 → 1.270 |
| B200 | Si 4096 | fp32 | 1,168.7 → 1,169.0 | +0.03% | 3.505 → 3.504 |
| B200 | Si 4096 | mixed | 1,043.1 → 1,043.4 | +0.03% | 3.927 → 3.926 |
| B200 | Si 4096 | fp64 | 1,989.5 → 1,988.4 | -0.05% | 2.059 → 2.060 |
| B200 | SrTiO₃ 5000 | fp32 | 1,966.0 → 1,966.9 | +0.05% | 2.543 → 2.542 |
| B200 | SrTiO₃ 5000 | mixed | 1,796.4 → 1,796.4 | 0.00% | 2.783 → 2.783 |
| B200 | SrTiO₃ 5000 | fp64 | 3,532.9 → 3,533.9 | +0.03% | 1.415 → 1.415 |

Memory peaks in MiB in separate deterministic runs, including model
preparation. Each process runs all four systems at one precision.
The reported peak is the largest over fp32, mixed and fp64. GPU memory
was sampled with NVML every millisecond. Host memory is the process
high-water mark.

| GPU | Device | Host RSS |
| --- | ---: | ---: |
| A100 | 2,954.3 → 2,954.3 | 1,208.2 → 1,180.7 |
| B200 | 3,211.1 → 3,211.1 | 1,271.5 → 1,215.9 |

## Method

Use MPA-0 medium for silicon and OMAT-0 for SrTiO₃. Use the geometries
in `bench.compare_native`, a resident graph with 0.012 Å skin, automatic
spline selection, four OpenMP threads and one BLAS
thread. The A100 ran CUDA 12.6 on BlueBEAR and the B200 ran CUDA 13.3
on Baskerville. Move coordinates within ±0.003 Å using NumPy seed zero.
Warm each case for at least 0.75 s and take four medians of 64 frames,
then the median of those four. Aggregate the two process medians in
baseline, candidate, candidate, baseline order. Average CUDA activities
over 12 separate moving frames.

Compare the original and final displaced frames separately with
`TM_DETERMINISTIC=1`. Use `bench.suite` in graph scope, EFS outputs,
structure repeats 4 and 8, fp32 and fp64, 320 warm-up iterations and
33 samples of 24 iterations. Compare the two builds at a 3% threshold.

The four EFS checks passed on both GPUs. Wall time changes ranged from
−0.42% to −0.10% on A100 and from −0.04% to +0.03% on B200. Deterministic
energy per atom, forces and volume-normalised strain derivatives matched
exactly on both frames in every case. BlueBEAR job 65168478 and Baskerville
job 1024190 also passed six tests each for the virial, fused tail, density
locations and graph replay.
