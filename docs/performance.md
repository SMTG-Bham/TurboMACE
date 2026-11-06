# Performance

This page gives typical speeds, the published comparison with other tools, and how to choose settings for
speed and memory. All numbers are indicative: each comes from one machine, one model and one kind of
structure.

## Typical speed

**Single-point evaluations** (energy, forces and stress, steady state):

| Hardware | Model | System | TurboMACE | Compared with |
| --- | --- | --- | --- | --- |
| A100 40 GB, fp64 | MACE-OMAT-0 medium | SrTiO3, 1080 atoms | 148k atom-steps/s through torch-sim | 2.5x symmetrix-xl 0.1.1 serial |
| A100 40 GB, fp32 | MACE-OMAT-0 medium | SrTiO3, 1080 atoms | 203k atom-steps/s; 280k batched x8 | 1.9x and 2.6x symmetrix-xl serial |
| 16 Ice Lake cores, fp32 | MACE-OMAT-0 medium | SrTiO3, 320 atoms | 27 ms per step | 1.7x symmetrix-xl, about 75x mace-torch (fp64) |
| M1 Max, 10 threads, fp64 | MACE-MP-0 medium | 64-1000 atoms | | 20-33x mace-torch |
| M1 Max GPU (Metal), fp32 | synthetic 128-channel model | diamond, 1728 atoms | 84k atom-steps/s | 6x symmetrix-xl on the CPU |

"Atom-steps/s" is atoms times evaluations per second, counting every atom of a batch. On the CPU fp32 is about
1.9 times as fast as fp64.

**Polar models** (MACE-POLAR-1-S, energy, forces and stress through the ASE calculators, `bench/polar.py`; a
workstation shared with other jobs, so indicative). k-space: rattled NaCl; real space: a cluster of 64 water
molecules.

| Hardware | Precision | NaCl 64 | NaCl 512 | NaCl 1728 | water 192 |
| --- | --- | --- | --- | --- | --- |
| RTX 4080 SUPER | fp32 | 2.3 ms (14x) | 5.2 ms (12x) | 15.9 ms (11x) | 6.6 ms (5.9x) |
| RTX 4080 SUPER | fp64 | 12.4 ms (4.0x) | 54 ms (3.1x) | 160 ms | |
| 16 desktop cores | fp32 | 23 ms (8.3x) | 77 ms (10.6x) | | 85 ms (5.6x) |
| 16 desktop cores | fp64 | 78 ms (3.6x) | 152 ms (10.4x) | | 129 ms (6.6x) |

In brackets: how many times longer mace-torch 0.3.17 takes on the same device and precision (it ran out of GPU
memory for 1728 atoms in fp64). The GPU rows (6 November, after the k-space power tables) are medians of six
runs alternated with the previous build; mace-torch is the median of five calls (`--repeat 20`; the default
times only two, which still include warm-up, and the CPU rows are from such a run). The electrostatics are
float64 in both precisions, so they weigh most on GPUs with slow float64 such as the RTX 4080. The power tables
and the reorganised k-space kernels cut them from 32 to about 5 ms of GPU time in the 1728-atom fp32 step, which
went from 42 to 16 ms (2.6x; 2.4x at 512 atoms, 1.24x at 1728 atoms in fp64, where the float64 network
dominates). Their cost grows with the square of the atom count, as in mace-torch ({doc}`guide/polar`).

**First call.** Loading a model builds the spline tables and, on CUDA, compiles kernels specialised for the
model. For MACE-OMAT-0 medium this takes about 0.5 s on 16 CPU cores and a few seconds on CUDA, once per
process. Warm up before timing anything.

## Batched relaxation and MD

`turbomace.relax` and `turbomace.md` (see {doc}`guide/relax` and {doc}`guide/md`) against the same work done
through torch-sim (driving TurboMACE or mace-torch) and ASE (one structure at a time), on the same
structures, model, precision and settings. Times are wall clock including neighbour lists. The tables and
plots below are generated from the archived results by `python -m bench.report`.

```{include} _generated/benchmarks.md
:relative-images:
```

## Choosing settings for speed

| Setting | Faster choice | Cost |
| --- | --- | --- |
| `precision` | `"fp32"`: 1.3-2x on GPUs, about 1.9x on CPUs | errors of about 1e-7 eV/atom and 3e-6 eV/Å ({doc}`accuracy`) |
| `radial` | `"spline"` (default) | `"exact"` is about 1.6x slower on the CPU and 2x on CUDA |
| `model.engine.tf32 = True` | CUDA fp32: dense layers 10-15% faster | errors of about 1e-3 relative |
| Batching | Give `relax`, `md` or `compute` many structures at once | none; small structures gain most |
| `skin` (`relax`, `md`, ASE, torch-sim) | default `0.5` Å: the neighbour list is rebuilt only when needed | `0` rebuilds every call |
| Front end | `turbomace.relax` / `turbomace.md` | ASE drives one structure at a time with Python overhead per step |
| Threads (CPU) | `OMP_NUM_THREADS` = physical cores of the job | |
| CPU module | automatic: the AVX2 and AVX-512 builds are 1.4-1.7x faster than baseline x86-64 | see `TM_ISA` in {doc}`reference/configuration` |

Small systems on CUDA (under 256 atoms) replay a captured CUDA graph automatically, which removes kernel
launch overhead; batching many small structures is still much faster than calling them one by one.

## Choosing settings for memory

On CUDA, `relax`, `md` and `compute` size their batches from the free device memory and halve the batch
after an out-of-memory error, so most runs need no tuning. When a single structure is very large:

- **fp32** halves the memory of the network values.
- **Tiling** is automatic: when a system does not fit, interaction layers run over blocks of atoms.
  MACE-OMAT-0 medium in fp32 runs about 375k atoms of SrTiO3 untiled and 12 million tiled on one 80 GB A100,
  at some cost in speed.
- **`model.engine.checkpointing = True`** recomputes each layer's internals during the backward pass:
  about 1.3x less memory per atom, about 8% slower, identical results.
- **Spline tables** have a budget (by default 1/16 of GPU memory between 512 MiB and 4 GiB on CUDA, 2 GiB on
  the CPU, 512 MiB on Metal; `load(..., spline_mem_budget=bytes)` changes it). Models whose radial functions
  depend on the element pair (MACE-OMAT-0, MACE-MPA-0) need tables per pair of elements present, so many
  elements in one structure grow them. Over budget, CPU and CUDA fall back to `radial="exact"` with a warning
  (slower; on CUDA it also limits the system size), and Metal raises an error. Raise `spline_tol` or the
  budget, or use fewer distinct elements.
- `model.engine.memory_report()` lists device memory by category.
- Beyond one GPU, use {doc}`guide/large-systems`.

`torch.cuda.max_memory_allocated` does not see TurboMACE's memory, which is allocated outside torch's
allocator; use `nvidia-smi` or `memory_report()`.

## Timing your own runs

- Time steady-state calls (after a few warm-up calls), 30 or more of them.
- CUDA work is asynchronous: synchronise (`torch.cuda.synchronize()`) before reading the clock, or use CUDA
  events.
- Compare like with like: the same outputs (energy, forces, stress), batch size, precision and device.
- `TM_PROFILE=1` prints the time of every operation to standard error (it disables CUDA graph replay, so
  total times are slightly higher).

## Reproducing the benchmarks

The repository's benchmark suite times fixed workloads with seeded synthetic models, so it needs no model
download:

```bash
python -m bench.suite run --config bench/configs/smoke.json --output smoke.json --require-all
python -m bench.suite run --config bench/configs/cpu.json --model /path/to/model.tmace --output cpu.json
```

`python -m bench.compare_serial` and `python -m bench.compare_batched` compare TurboMACE with mace-torch
(and symmetrix-xl, if installed) on your own model; `bench/README.md` describes every tool and the archived
result sets.
