# Performance

## Typical speed

A 21-round interleaved repeat on one A100-SXM4-80GB evaluated a 40,000-atom SrTiO₃ cell with MACE-OMAT-0 medium in fp32. Each evaluation requested energy, forces and stress. The LAMMPS row includes integration and neighbour-list updates over 100 steps.

| Timed workload | TurboMACE (atom-steps/s) | Comparator | Speed ratio |
| --- | ---: | --- | ---: |
| Prepared graph | 547,000 | mace-torch + cuEquivariance 0.13 | 5.97× |
| Whole call including neighbours | 508,000 | Symmetrix-XL 0.2.0 through ASE | 2.03× |
| LAMMPS MD loop | 507,000 | Symmetrix-XL 0.2.0 in LAMMPS | 1.94× |

The {download}`figure provenance record <_static/paper/PROVENANCE.txt>` identifies the paper figures, benchmark inputs and plotting script.

![Prepared-graph throughput on one A100 by size and precision](_static/paper/throughput.svg)

## Timing your own runs

Run the same workload on an idle machine. Keep the model, precision, thread count,
batch size, graph construction and requested outputs fixed. Warm up the model before
timing 30 or more calls. For CUDA, use events or synchronise before starting and stopping
the wall clock. A prepared-graph measurement excludes neighbour-list construction.

From the repository root, run the smoke workload on the baseline and candidate builds,
changing the output filename on the second run. The smoke configuration uses seeded synthetic models. Install the `test` extra for the smoke dependencies. Use `build_tools/build.sh` or run `python build_tools/record_build.py --build-dir /path/to/exact-build` for each installed native build before timing it. Record from the build environment, where the matching `nanobind` and `scikit-build-core` versions are installed. `compare` reports runs without recorded or compatible build provenance as incomparable.

```bash
python -m bench.suite run --config bench/configs/smoke.json --output baseline.json --require-all
# Repeat on the candidate build with --output candidate.json
python -m bench.suite compare baseline.json candidate.json
```

Record wall time, atom-steps/s and peak memory. The smoke suite checks synthetic workloads. For an engine timing on a compatible Sr/Ti/O checkpoint, run `turbomace bench engine model.tmace --device cuda`. Use `TM_PROFILE=1` separately to inspect per-op
timings because profiling disables CUDA graph replay.
[Benchmark suite](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/README.md)

## Choosing settings for speed and memory

- **CPU.** Set `num_threads` to the cores available to the model. For several CPU jobs, bind each job to its own cores. On NUMA machines also bind its memory to the same socket.
- **GPU.** Batch independent small structures. Request only the outputs you need. Validate fp32 against a representative fp64 calculation before switching precision. See [accuracy targets](accuracy.md).
- **Large systems.** CUDA selects tiles when a full call exceeds device memory. Check `model.engine.memory_report()` for engine allocations. PyTorch's memory counters cover only allocations through its allocator. See [large systems](guide/large-systems.md).
- **AMD GPUs.** Use the MI210 reports for the measured model, hardware and software configuration. See [the HIP guide](guide/hip.md).

## Single-call timing on B200

These measurements use one NVIDIA B200 on a shared Baskerville node with CUDA 13.3.
Each mixed-precision `compute_graph` call reads new host positions for a resident neighbour
graph and returns energy, forces and the strain derivative to the host. The timer excludes
position generation and neighbour construction. Each entry averages two medians in reverse
run order, after warm-up. Times are in microseconds.

| Model | Silicon atoms | Before (53bed10e) | Current default | Current with `TM_FWD_STAGE=1` |
|---|---:|---:|---:|---:|
| MP-0 medium | 512 | 300.60 | 288.84 | 278.15 |
| MPA-0 medium | 512 | 324.77 | 312.26 | 300.02 |
| MP-0 medium | 4,096 | 1321.56 | 1286.88 | 1267.10 |
| MPA-0 medium | 4,096 | 1378.97 | 1342.18 | 1326.04 |

Staging is optional. Test it in a separate process with the same model and precision.
For large fp32 systems `TM_FWD_CPT=2` can also help. In a separate B200 sweep on 53bed10e
it saved 2.5–4.4% on these models at 4,096 and 32,768 silicon atoms but cost 2.5% on MPA-0
at 512 atoms. These figures apply to the tested hardware and workloads.

## Initial MI210 measurements

On 11 November 2026, a 512-atom synthetic model on one shared ARCHER2 MI210
(`gfx90a`, ROCm 6.3.4) took 5.59 ms per call in fp64 spline mode and 4.69 ms in fp32
spline mode. Exact radial evaluation took 6.14 ms and 5.18 ms respectively. These
graph-scope timings include transfers and outputs with the neighbour graph cached.
The report records owned device memory and process RSS separately. The later controlled MI210 baseline covers 124 cases on an exclusive allocation. [MI210 baseline tracker](https://github.com/SMTG-Bham/TurboMACE/issues/203)

## Single-GPU capacity and multi-GPU scaling

On an 80 GB A100, the tiled engine completed three consecutive energy, force and stress
calls on 25.74 million atoms in fp32 and 13.05 million in fp64 (SrTiO₃, MACE-OMAT-0
medium). Untiled capacities were 1.60 million and 0.847 million respectively. The 25,738,940-atom probe took 118.97 s for its third call and used 65.89 GB of pinned host memory. The 26.19 million-atom probe exceeded available memory.

Under the same three-call capacity protocol, untiled Symmetrix-XL 0.2.0 reached 1.352 million (speed profile) and 1.080 million (capacity profile) in fp32, and 0.541 million and 0.446 million respectively in fp64. The figure’s tiled Symmetrix-XL segment used a separate LAMMPS protocol.

![Single-GPU cell capacity by precision, implementation and memory mode](_static/paper/capacity.svg)

Largest completed SrTiO₃ cells on one A100. The hatched Symmetrix-XL value was reported
by its authors under a different, two-evaluation LAMMPS protocol.

The domain-scaling runs used one to thirty 40 GB A100 GPUs connected over PCIe and InfiniBand. For a fixed 2.03 million-atom cell, 30 GPUs achieved 90.4% strong-scaling efficiency relative to one GPU. A separate 30-GPU capacity probe completed two MD steps at 270.05 million atoms with host offload. See the [large systems guide](guide/large-systems.md) and the [checked-in scaling records](https://github.com/SMTG-Bham/TurboMACE/tree/452e07e1/tests/fixtures/benchmarks/sulis-dd-2026-11).

![Strong and weak scaling of molecular dynamics from one to thirty A100 GPUs](_static/multi_gpu/speedup30.png)

Strong scaling keeps the total system size fixed. Weak scaling keeps the work per GPU fixed.

## CPU engine

The generated measurements below cover energy, forces and stress on a prebuilt graph
on one Xeon socket. The controlled CPU runs use commit `30d33575` and GCC 13.3. These are historical measurements. Later CPU changes are outside their scope, and the CPU code comparison used Symmetrix-XL 0.1.2. Each comparison names its model, CPU and thread count.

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
