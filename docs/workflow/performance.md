# Performance and benchmarking

This page shows how to run the benchmark suite, how to time GPU code correctly, and the performance numbers published in the repository, with their caveats.

The suite supports both CPU precisions. Reports record the selected CPU ISA and
extension hash, plus `TM_ISA` and `TM_PLAN`, so configuration changes cannot silently
pass the comparison gate. Regenerate older baselines with the current runner.

## Published numbers

All figures below come from the repository `README.md`. They are indicative: each table comes from a single machine and, for the GPU, a single GPU model and one test system.

### CPU

MACE-MP-medium, fp64, M1 Max (10 threads), energy + forces + stress:

| Atoms | 64 | 216 | 512 | 1000 |
| --- | --- | --- | --- | --- |
| Speedup vs mace-torch | 20× | 28× | 30× | 33× |

### GPU

MACE-OMAT-0 medium, SrTiO3 supercells, A100-40GB, energy + forces + stress, in atom-steps/s. The reference is the `symmetrix bench` serial figure at the same precision, used as a black box (symmetrix-xl 0.1.1). "torch-sim" is the Verlet-skin MD path; "batched" runs 8 systems per call.

| Atoms | Precision | symmetrix serial | TurboMACE serial (torch-sim) | TurboMACE batched ×8 (torch-sim) |
| --- | --- | --- | --- | --- |
| 320 | fp64 | 39.6k | 97.0k (2.5×) | 167.1k (4.2×) |
| 320 | fp32 | 54.9k | 115.2k (2.1×) | 240.4k (4.4×) |
| 1080 | fp64 | 59.1k | 148.3k (2.5×) | 178.3k (3.0×) |
| 1080 | fp32 | 107.3k | 202.7k (1.9×) | 280.4k (2.6×) |

### Apple GPU (Metal)

128-channel synthetic model (`128x0e+128x1o`, l_max 3, r_max 4.5), diamond cells, M1 Max (32-core GPU), energy + forces + stress through the ASE calculator, fp32. Measured on a laptop that was also running other software, so single runs vary by up to 2x; the committed baseline (`bench/baselines/m1max-metal.json`) and the comparison scripts below let you reproduce it.

| Atoms | TurboMACE Metal | TurboMACE CPU fp32 | symmetrix-xl CPU (best, 8 threads) | mace-torch CPU fp64 |
| --- | --- | --- | --- | --- |
| 512 | 68k atom-steps/s (7.5 ms/step) | 15.5k | 12.9-13.9k | about 0.3k |
| 1728 | 84k atom-steps/s (20.5 ms/step) | 17.4k | 13.8k | about 0.2k |

symmetrix has no Metal backend (its CPU numbers use Kokkos-OpenMP with kernels compiled by a Homebrew g++; Apple clang cannot compile them), and mace-torch cannot run on the Apple GPU, so these are GPU against CPU comparisons. The step time at 1728 atoms went 81-96 ms (generic kernels), 51 (tiling, fast math), 32-36 (float4 spline rows, depth-first symmetric contraction), 20.5 (separate conv backward passes). Small systems are dispatch bound (a 64-atom step is about 3 ms for 80 dispatches). `PERF_NOTES.md` has the profile and the ideas that did not pay off.

:::{warning}
Treat these as indicative. Each backend table comes from one device and one test system, and the CPU table from one laptop-class CPU. The CUDA table uses trained foundation-model weights; the Metal table and the benchmark suite below use seeded synthetic models, whose timings do not predict the performance of every trained model.
:::

`PERF_NOTES.md` in the repository records that the bare engine call is faster than the torch-sim path, and the profiles and negative results behind the table. In that file, the bare-engine rows for the same systems are 108.7k, 130.3k, 159.3k and 223.6k atom-steps/s.

For reference, the same notes record steady-state device times of 2.68 ms (320 atoms) and 6.79 ms (1080 atoms) per energy + forces + stress call for fp64, and 2.25 ms and 4.86 ms for fp32, on the same system and GPU.

## Batched relaxation and MD

`turbomace.relax` and `turbomace.md` (see {doc}`relax` and {doc}`md`) compared with the same work done through torch-sim (driving `TurboMACE` or mace-torch) and through ASE, one structure at a time. torch-sim, ASE and mace-torch are used through their public APIs only.

**Method.**

- Every tool gets the same structures, model, precision, optimiser or ensemble, and the same step count or convergence rule. Each tool runs on its own engine, and the GPU is freed between tools.
- Times are wall clock, including neighbour lists and host work, after a warm-up of the TurboMACE driver. Speedups compare seconds per structure, because the ASE tools only run the first few structures of each size.
- Accuracy is reported next to speed:
  - relaxation: final structures re-evaluated by one calculator, and the count that end in a different minimum;
  - MD: NVE against ASE's `VelocityVerlet` step for step, energy drift, and NVT averages against torch-sim.

**Reproduce.** `sbatch --account=<project> --export=ALL,TM_ENV=<python env> scripts/cluster/relax_sweep.slurm` (and `relax_gpu.slurm`, `md_gpu.slurm`) writes the JSON results; `TM_ENV` is a Python environment with torch, ase, mace-torch, torch-sim and TurboMACE, and the module lines at the top of each script are BlueBEAR's. To publish a new set:
1. archive the JSONs with a `manifest.json` in `bench/baselines/<set>/`;
2. run `python -m bench.report --set bench/baselines/<set>`, which regenerates the tables below, the two plots and the README summary;
3. check with `python -m bench.report --check` that the committed tables match the archive.

```{include} ../_generated/benchmarks.md
```

## Running the benchmark suite

The suite is `python -m bench.suite`, run from the repository root. It has three subcommands: `list`, `run` and `compare`. It uses seeded synthetic MACE models by default, so the standard cases need no foundation-model download.

```bash
conda activate "$PWD/.conda/dev"
python -m bench.suite list --config bench/configs/smoke.json
python -m bench.suite run --config bench/configs/smoke.json \
    --output bench/results/smoke.json --require-all
```

`make bench-smoke` and `make bench-cpu` are convenience targets. Reports under `bench/results/` are ignored by Git; archive useful baselines deliberately.

### Configurations

| Configuration | Cases | Coverage |
| --- | ---: | --- |
| `smoke.json` | 5 | Exact/spline graph calls, a molecule, a periodic batch and neighbors |
| `cpu.json` | 22 | 8-512 atoms per bulk system, 1/4 threads, batches of 1/4/8, six architectures, outputs `e`/`ef`/`efs`, both neighbor backends and ASE |
| `cuda.json` | 15 | 64-512 atoms, fp64/fp32, batches up to 8, graph reuse/rebuild, density/attention blocks, end-to-end and ASE |
| `metal.json` | 20 | Apple GPU, fp32: 64-1000 atoms, batches of 8, outputs, graph reuse/rebuild, density/attention/three-layer blocks, 32- and 128-channel models, resident MPS tensors (`scope: mps`), end-to-end, ASE and torch-sim on `mps` |
| `torchsim.json` | 7 | Optional CPU/CUDA fixed-state calls, cached/rebuilt neighbors, batching and CUDA fp32 |
| `scaling.json` | 9 | Larger CPU workloads: 1,000/4,096/10,648 atoms, batches of eight 216-atom systems, and a model with 128 scalar/vector channels |

The scaling configuration is heavy: it uses four threads and can need substantially more memory and time. Increase the per-case timeout:

```bash
python -m bench.suite run --config bench/configs/scaling.json \
    --output bench/results/scaling.json --timeout 1800 --require-all
```

On a CPU-only machine the torch-sim configuration records its GPU cases as skipped; copy it and keep the three CPU cases for a complete `--require-all` run.

### Scopes

Each case declares a scope that determines what the timer includes:

| Scope | Measurement |
| --- | --- |
| `graph` | Engine inference on a graph prepared before timing |
| `e2e` | Structure-to-result call, including neighbor-list work |
| `ase` | ASE calculator calls with calculator caching reset |
| `torchsim` | Public torch-sim model interface, including its graph/cache policy |
| `neighbors` | Neighbor-list construction, using the selected backend |

Compare the same scope, outputs, batch size, device and precision. A graph-only engine time and an end-to-end calculator time answer different questions. The suite repeats fixed structures, so it measures steady-state inference; it is not a molecular-dynamics benchmark.

### Options and your own model

| Option | Subcommand | Effect |
| --- | --- | --- |
| `--config` | `list`, `run` | Configuration file (default `bench/configs/smoke.json`) |
| `--model` | `list`, `run` | Override all cases with a trusted local `.model` checkpoint or `.tmace` program; never downloads |
| `--output` | `run` | Report path (required) |
| `--timeout` | `run` | Seconds per isolated case (default 300) |
| `--require-all` | `run` | Fail on unsupported or skipped cases too |

```bash
python -m bench.suite run --config bench/configs/cpu.json \
    --model /absolute/path/to/model.model \
    --output bench/results/trained-model.json --timeout 600 --require-all
```

:::{warning}
Only load model checkpoints you trust: PyTorch checkpoint loading can execute code.
:::

Case statuses are `success`, `skipped`, `error` and `timeout`. Use `--require-all` for a complete baseline or regression run; errors and timeouts fail the run. An accuracy failure makes that case an error even if timing completed. Each case runs in a fresh process, and the report is saved after each case.

## Comparing revisions: the 3% gate

Every pull request that touches the engine reports wall time, atom-steps/s and peak memory, and a regression of more than 3% must be justified (see `CONTRIBUTING.md`). Check it by repeating the same configuration on the same machine, on an otherwise idle machine:

```bash
python -m bench.suite run --config bench/configs/cpu.json \
    --output bench/results/cpu-baseline.json --require-all
# change and rebuild the engine, then:
python -m bench.suite run --config bench/configs/cpu.json \
    --output bench/results/cpu-candidate.json --require-all
python -m bench.suite compare bench/results/cpu-baseline.json \
    bench/results/cpu-candidate.json --threshold 0.03 \
    --output bench/results/cpu-comparison.json
```

`compare` uses the median wall time. Missing cases, changed workloads, unsuccessful cases and incompatible provenance do not count as passing. Reports are comparable only if hardware, dependencies, model and fixture hashes and recorded build settings match. `compare` also needs the build provenance record written by `build_tools/build.sh` (`make build`); after a plain `pip install -e .`, run `python build_tools/record_build.py --build-dir <dir>`.

:::{note}
Shared CI runners check benchmark execution and accuracy, not timing regressions. Performance gates belong on an otherwise idle, controlled machine. The 3% threshold is project policy, not a statistical-significance test: inspect the raw samples and rerun noisy cases before calling a small change a regression.
:::

## Comparing with mace-torch, symmetrix-xl and torch-sim batching

Two standalone scripts time the other implementations the way a user calls them, on the same weights and structures, over a series of cell sizes, and print the result as a multiple of the baseline and as atom-steps/s (`--metric speedup|atom-steps|both`, `--plot`, `--output`):

```bash
python -m bench.compare_serial                    # speedup over serial mace-torch: mace-torch, symmetrix-xl, TurboMACE
python -m bench.compare_batched --sizes 8,64,216 --batches 1,4,16,64   # mace-torch + torch-sim batching vs TurboMACE batching
```

They default to a seeded synthetic model (no download) or take a mace-torch checkpoint (`--model`). See `bench/README.md` for the tool specifications, symmetrix setup and caveats (mace-torch cannot run on the Apple GPU; timings on a busy machine vary).

The batched drivers have their own comparisons: `bench/compare_relax.py` and `bench/sweep_relax.py` for {doc}`relax`, and `bench/compare_md.py` and `bench/sweep_md.py` for {doc}`md`. Their published results are in the section *Batched relaxation and MD* above.

## Profiling

Set `TM_PROFILE=1` to print per-op timings: wall time per op on the CPU engine, CUDA-event timings per op on the GPU engine, and GPU times per op (with the conv receiver/sender split) on Metal (`TM_TIMING=1` prints one summary line per Metal call), as a table on standard error. Profiling disables CUDA graph replay. On the CPU engine, leave the variable unset to turn it off (see {doc}`configuration`).

```bash
TM_PROFILE=1 python my_script.py
```

On BlueBEAR, Nsight counters are not permitted (`ERR_NVGPUCTRPERM`). Use `torch.profiler`/CUPTI kernel times or `TM_PROFILE=1` instead.

## Timing GPU code correctly

- Use event-timed, steady-state loops: 30 or more calls after a warm-up. The first call per process compiles NVRTC kernels, and even later a single first call can stall by about 10 ms.
- Synchronise before and after each timed sample (or use CUDA events) so you measure completed device work. CUDA launches are asynchronous.
- Time a representative call: energy, forces and stress, the same batch size, the same precision.
- `torch.cuda.max_memory_allocated` under-reports TurboMACE memory, because the engine's CUDA workspace is allocated outside torch's allocator.
- The numbers in this documentation use "atom-steps/s": atoms times calls per second, counting all atoms in a batch.

## Reproducing a run

Keep together: the result JSON, the exact configuration, the Git revision, the environment snapshot (`make snapshot`), and the machine, GPU, thread count and driver. The configuration supplies seeds for the synthetic model and structures, but seeds alone do not promise identical weights across dependency versions. See `bench/README.md` for the full procedure.
