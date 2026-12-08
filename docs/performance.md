# Performance

## Typical speed

On one NVIDIA A100-SXM4-80GB, MACE-OMAT-0 medium evaluated 40,000 SrTiO₃ atoms
at **548,000 atom-steps/s** in fp32 on a prepared graph. Building the neighbour list
on every call brought the rate to **508,000 atom-steps/s**. Each step returns energy,
forces and stress. These are medians from three rounds on the same GPU.
[A100 measurements and comparison methods](https://github.com/SMTG-Bham/TurboMACE-data-store/tree/main/bench/baselines/compete-sx020-a100-2026-12)

| Atoms | Prepared graph, fp32 | Whole call, fp32 | Prepared graph, fp64 | Whole call, fp64 |
| ---: | ---: | ---: | ---: | ---: |
| 1,080 | 358,000 | 275,000 | 216,000 | 191,000 |
| 40,000 | 548,000 | 508,000 | 275,000 | 265,000 |

Rates are in atom-steps/s. The whole-call rate at 40,000 atoms was 2.0× Symmetrix-XL
0.2.0 in fp32 and 2.1× in fp64 through its ASE interface. In a separate M1 Max test,
MACE-MP-0 medium on Metal reached 21,000–74,000 atom-steps/s through ASE for 64–1,728 atoms.
[Hardware benchmark archive](https://github.com/SMTG-Bham/TurboMACE-data-store/tree/main/bench/baselines)

## Timing your own runs

Run the same workload on an idle machine. Keep the model, precision, thread count,
batch size, graph construction and requested outputs fixed. Warm up the model before
timing 30 or more calls. For CUDA, use events or synchronise before starting and stopping
the wall clock. A prepared-graph measurement excludes neighbour-list construction.

From the repository root, run the smoke workload on the baseline and candidate builds,
changing the output filename on the second run. The smoke configuration uses seeded
synthetic models.

```bash
python -m bench.suite run --config bench/configs/smoke.json --output baseline.json --require-all
# Repeat on the candidate build with --output candidate.json
python -m bench.suite compare baseline.json candidate.json
```

Report wall time, atom-steps/s and peak memory. Justify any regression above 3% on
the same hardware and configuration. Use `TM_PROFILE=1` separately to inspect per-op
timings because profiling disables CUDA graph replay.
[Benchmark suite](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/README.md)

## Choosing settings for speed and memory

- **CPU.** Set `num_threads` to the cores available to the model. For several CPU jobs, bind each job to its own cores. On NUMA machines also bind its memory to the same socket.
- **GPU.** Batch independent small structures. Request only the outputs you need. Validate fp32 against a representative fp64 calculation before switching precision. See [accuracy targets](accuracy.md).
- **Large systems.** CUDA selects tiles when a full call exceeds device memory. Check `model.engine.memory_report()` for engine allocations. PyTorch's memory counters cover only allocations through its allocator. See [large systems](guide/large-systems.md).
- **AMD GPUs.** Use the MI210 reports for the measured model, hardware and software configuration. See [the HIP guide](guide/hip.md).

## Initial MI210 measurements

On 11 November 2026, a 512-atom synthetic model on one shared ARCHER2 MI210
(`gfx90a`, ROCm 6.3.4) took 5.59 ms per call in fp64 spline mode and 4.69 ms in fp32
spline mode. Exact radial evaluation took 6.14 ms and 5.18 ms respectively. These
graph-scope timings include transfers and outputs with the neighbour graph cached.
The [initial measurements](https://github.com/SMTG-Bham/TurboMACE-data-store/tree/main/bench/baselines/hip-mi210-2026-11)
record owned device memory and process RSS separately. For regression testing, use
the later [controlled MI210 baseline](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-mi210-controlled-2026-11/REPORT.md)

## Single-GPU capacity and multi-GPU scaling

On an 80 GB A100, the tiled engine completed three consecutive energy, force and stress
calls on 25.74 million atoms in fp32 and 13.05 million in fp64 (SrTiO₃, MACE-OMAT-0
medium). Untiled capacities were 1.60 million and 0.847 million respectively.

![Single-GPU cell capacity by precision, implementation and memory mode](_static/paper/capacity.svg)

Largest completed SrTiO₃ cells on one A100. The hatched Symmetrix-XL value was reported
by its authors under a different, two-evaluation LAMMPS protocol.

The domain-scaling runs used one to thirty 40 GB A100 GPUs connected over PCIe and
InfiniBand. See [large systems](guide/large-systems.md) for the domain workflow and the
[scaling records](https://github.com/SMTG-Bham/TurboMACE-data-store/tree/main/bench/baselines/sulis-dd-2026-11)
for model settings, node layout and timings.

![Strong and weak scaling of molecular dynamics from one to thirty A100 GPUs](_static/multi_gpu/speedup30.png)

Strong scaling keeps the total system size fixed. Weak scaling keeps the work per GPU fixed.

## CPU engine

The generated measurements below cover energy, forces and stress on a prebuilt graph
on one Xeon socket. Each comparison names its model, CPU and thread count.

<details>
<summary>CPU throughput by model, socket and precision</summary>

[View the full table](_generated/cpu.md)

</details>

<details>
<summary>CPU comparison with Symmetrix-XL and mace-torch</summary>

[View the full table](_generated/cpu_codes.md)

</details>

## Batched relaxation and MD

For rattled 512-atom MgO cells, fp32 on one A100-80GB, the native drivers took
0.668 s per structure for relaxation and 2.13 s per structure for 1,000 MD steps.
These were single runs on a shared cluster. The following tables include neighbour
lists and show the exact workloads, structure sizes and software versions.

[View the MD and relaxation measurements](_generated/benchmarks.md)
