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
process. Warm up before timing anything. On CUDA the compiled kernels are cached on disk (`TM_KERNEL_CACHE`),
which takes about 2.6 s off the first call of every later process (MACE-OMAT-0 medium, fp32, A100). The
table build runs on OpenMP threads; with one core (for example a job that leaves `OMP_NUM_THREADS=1`) it
takes about 7 s for MACE-OMAT-0 medium with three elements.

## Batched relaxation and MD

`turbomace.relax` and `turbomace.md` (see {doc}`guide/relax` and {doc}`guide/md`) against the same work done
through torch-sim (driving TurboMACE or mace-torch) and ASE (one structure at a time), on the same
structures, model, precision and settings. Times are wall clock including neighbour lists. The tables and
plots below are generated from the archived results by `python -m bench.report`.

```{include} _generated/benchmarks.md
:relative-images:
```

## Path-integral MD

`turbomace.pimd.pimd` ({doc}`guide/pimd`) evaluates every bead of every walker in one engine call per step, so
its force cost is that of classical MD on `P x N` atoms. On top of that it pays a fixed cost per step for the
ring polymer: four normal-mode products, two thermostat draws and two host synchronisations (neighbour-list check
and non-finite check). `python -m bench.pimd` measures both against `turbomace.md` on `P` replicas of the same
box (MACE-OFF23 small, fp32, liquid-density water, one RTX 4080 SUPER, 0.25 fs, PILE-L):

| Water box | Beads | ms per step | Bead-atom steps/s | Classical MD, P replicas (ms) | Ratio |
| --- | --- | --- | --- | --- | --- |
| 32 molecules (96 atoms) | 8 | 2.27 | 3.4e5 | 1.30 | 1.75 |
| 32 molecules | 32 | 4.99 | 6.2e5 | 4.13 | 1.21 |
| 64 molecules (192 atoms) | 8 | 2.80 | 5.5e5 | 1.70 | 1.65 |
| 64 molecules | 32 | 6.59 | 9.3e5 | 6.57 | 1.00 |

The ring-polymer part takes about 0.55 ms per step (propagation and noise) whatever the size. It dominates small
cases and vanishes into the force cost from a few thousand bead atoms. Capturing it as a CUDA graph and syncing
less often are tracked in issue #67. A PLUMED bias adds one centroid copy to the host per step, plus PLUMED's
own time per walker. `pimd(..., return_stats=True)` times the stages separately (forces, neighbours,
propagation, bias, output; each with a device sync, so use it for profiles, not for totals).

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
`turbomace.md` on CUDA also lets steps run ahead of the host and checks the neighbour-list skin once every few
steps (`TM_MD_SYNC`, trajectories unchanged): on an A100 a 64-atom MACE-OMAT-0 medium NVT step went from 1.30 to
1.03 ms in fp32 (84 instead of 67 ns/day at 1 fs), 135 atoms from 2.00 to 1.72 ms.

In fp64 on CUDA, convolution backward passes whose specialised kernel needs very many registers run as two
kernels, each over part of the paths (`TM_CONV_SPLIT`): about 3% faster from 100k atoms on MACE-OMAT-0 medium,
no change at 1000 atoms. In fp32 splitting was slower, so it is not used.

## Choosing settings for memory

On CUDA, `relax`, `md` and `compute` size their batches from the free device memory and halve the batch
after an out-of-memory error, so most runs need no tuning. When a single structure is very large:

- **fp32** halves the memory of the network values.
- **Tiling** is automatic: when a system does not fit, interaction layers run over blocks of atoms.
  MACE-OMAT-0 medium in fp32 runs about 1.6 million atoms of SrTiO3 untiled and 17 million tiled on one 80 GB
  A100, at some cost in speed. Tiles are as large as memory allows (up to 32k atoms), and from 2^20 atoms `compute()` keeps the
  engine's buffers across neighbour-list rebuilds when the new list fits beside them. MACE-OMAT-0 medium fp32,
  SrTiO3, A100-80, a new neighbour list every call: 2.0 million atoms 5.4 s per call (3.7e5 atom-steps/s), 4.0
  million 12.3 s with 8k-atom tiles, 10.0 million 36.4 s (2.75e5), 12.0 million 43.5 s; untiled 400k atoms 1.06 s
  (3.8e5). Above about 2 million atoms the layers recompute their forward pass tile by tile in the backward pass
  (about a quarter of a call).
- **Host offload** is automatic too: when no tile size fits, each tiled layer's input features wait in pinned
  host memory during the layer's backward pass (`model.engine.host_offload`, identical results). MACE-OMAT-0
  medium fp32 then needs about 3.3 KB of device memory per atom instead of 4.6, so one 80 GB A100 runs 25
  million atoms of SrTiO3; it costs 2.5 KB of host memory per atom (64 GB at 25 million atoms) and about 1% of
  speed at the same tile size (the copies from host memory run beside the computation). Near the limit the
  first call may use smaller tiles than later ones: the tile size grows once the free memory at the end of a
  call is known (24 million atoms: about 96 s per call after the first). On a shared node, ask the scheduler
  for that much host memory.
- **`model.engine.checkpointing = True`** recomputes each layer's internals during the backward pass:
  about 1.3x less memory per atom, about 8% slower, identical results. With tiling turned off (`auto_tile = False`) a
  call that would not fit checkpoints by itself (`model.engine.auto_checkpoint`, default automatic): MACE-OMAT-0
  medium fp32 then needs about 54 KB per atom instead of 70.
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
