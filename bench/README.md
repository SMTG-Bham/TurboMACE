# Reproducible benchmarks

## `turbomace bench <name>`

Every benchmark runs by name: `turbomace bench --list` lists them, with the devices and packages each needs, and
`turbomace bench <name> --help` shows its options. Arguments after the name go to the benchmark unchanged, except
the selector flags below.

| Name | Driver | Selector flags |
|---|---|---|
| `engine` | built in (`turbomace_doctor`): `turbomace bench engine MODEL.tmace` | |
| `suite` | `suite.py` (`run --config NAME`, `list`, `compare`, `qtb-water`); `suite hip ...` runs `hip.py` | a config name stands for `bench/configs/NAME.json` |
| `smoke` | `suite.py run --config smoke` (default `--output bench/results/smoke.json`) | |
| `cpu-gate`, `serial`, `batched`, `neighbors`, `memory`, `multi-gpu`, `capacity`, `pimd-ipi`, `qtb` | `cpu_gate.py`, `compare_serial.py`, `compare_batched.py`, `bench_neighbors.py`, `memory_breakdown.py`, `multi_gpu.py`, `plan/capacity.py`, `pimd_ipi.py`, `qtb_water.py` | |
| `cold-start`, `ase`, `export`, `lammps` | `cold_start.py` (fresh-process import, load, first and second call), `ase_overhead.py` (ASE calculator vs `compute()` vs the engine on small cells), `export_time.py` (`turbomace-export` time and size), `lammps_md.py` (`pair_style turbomace` NVE atom-steps/s) | `neighbors --device cpu`: the native list against ASE, vesin and matscipy |
| `md`, `relax` | `compare_md.py`, `compare_relax.py` | `--sweep`: `sweep_md.py`, `sweep_relax.py` |
| `dispersion` | `bench_dispersion.py` | `--host`: `dispersion_cpu.py` |
| `polar` | `polar.py` | `--outputs`: `polar_outputs.py`; `--cpu`: `polar_cpu.py` |
| `phonons` | `phonon_frontends.py` | `--sweep`: `phonon_sweep.py` |
| `pimd` | `pimd.py` | `--multi-gpu`: `pimd_multi_gpu.py`; `--dispersion`: `pimd_dispersion.py` |
| `domain` | `domain/dd.py` | `--capacity`: `domain/cap_dd.py`; `--check`: `domain/check_energies.py` |
| studies | `qtb-anharmonic`, `qt-gle-water`, `gle-harmonic`, `pimd-adiabatic` (`--cost`: `pimd_adiabatic_cost.py`), `pimd-exchange`, `suzuki-chin`, `md-thermostat` | |
| tools | `report` (`report.py`), `stats` (`repeat_stats.py`), `piglet-xml` (`piglet_xml.py`) | |

Every name except `engine` needs this source checkout. The command runs the `bench/` of the checkout the installed
`turbomace` comes from (an editable install), or of `TURBOMACE_BENCH_ROOT`, and says which on stderr. `python -m
bench.<module>` also works; the cluster jobs use it. The registry is `python/turbomace_doctor/benchmarks.py`, and
`tests/interfaces/test_bench_cli.py` fails when a module under `bench/` is neither registered nor listed as shared
code.

Run from the repository root in the development environment from [build_tools/README.md](../build_tools/README.md).
Reports under `bench/results/` are ignored by Git. The inputs for the published tables are in
[`tests/fixtures/benchmarks/`](../tests/fixtures/benchmarks/). Set `TM_BENCH_OUT` to a writable directory for new
benchmark-plan results.

## The regression suite

`bench.suite` is the regression gate for TurboMACE itself. It uses seeded synthetic MACE models by default, so the
standard cases need no download.

```bash
.conda/dev/bin/python -m bench.suite list --config bench/configs/smoke.json
.conda/dev/bin/python -m bench.suite run --config bench/configs/smoke.json \
    --output bench/results/smoke.json --require-all
.conda/dev/bin/python -m bench.suite run --config bench/configs/cpu.json \
    --output bench/results/cpu-baseline.json --require-all
```

`make bench-smoke` and `make bench-cpu` run these two configurations.

### Workloads

| Configuration | Cases | Coverage |
|---|---:|---|
| `smoke.json` | 5 | Exact/spline graph calls, a molecule, a periodic batch and neighbors |
| `cpu.json` | 23 | 8–1000 atoms per bulk system, 1/4 threads, batches of 1/4/8, six architectures, outputs `e`/`ef`/`efs`, both neighbor backends and ASE |
| `cuda.json` | 15 | 64–512 atoms, fp64/fp32, batches up to 8, graph reuse/rebuild, density/attention blocks, end-to-end and ASE |
| `metal.json` | 20 | Apple GPU, fp32: 64–1000 atoms, batches of 8, outputs, graph reuse/rebuild, density/attention/three-layer blocks, 32- and 128-channel models, resident MPS tensors, end-to-end, ASE and torch-sim on `mps` |
| `torchsim.json` | 7 | Optional CPU/CUDA fixed-state calls, cached/rebuilt neighbors, batching and CUDA fp32 |
| `scaling.json` | 9 | Larger CPU workloads: 1,000/4,096/10,648 atoms, batches of eight 216-atom systems, a 128-channel model |

`scaling.json` needs more memory and time; raise the per-case limit with `--timeout 1800`. On a CPU-only machine,
`torchsim.json` records its GPU cases as skipped, so keep only its three CPU cases for a `--require-all` run.
Synthetic models exercise the supported architectures; their timings do not predict every trained model.

Each case declares a scope, which decides what the timer includes:

| Scope | Measurement |
|---|---|
| `graph` | Engine inference on a graph prepared before timing |
| `e2e` | Structure-to-result call, including neighbor-list work |
| `ase` | ASE calculator calls with calculator caching reset |
| `torchsim` | Public torch-sim model interface, including its graph/cache policy |
| `neighbors` | Neighbor-list construction with the selected backend |

Compare the same scope, outputs, batch size, device and precision. Repeated fixed structures measure steady-state
inference, not an MD trajectory: a cached graph measures reuse and an uncached one the invalidation path, and
neither gives the rebuild frequency of a moving system. Warm-ups run before the timed samples; model loading, export
and setup are outside the timers. CUDA timings synchronise before and after each sample.

To add cases, copy a configuration and edit its `defaults` and `cases`. Defaults merge recursively into each case,
which needs a unique `name`. Useful fields: `model.variant`/`model.seed`, `structure.kind`/`structure.repeat`/
`structure.seed`, `scope`, `batch`, `threads`, `outputs`, `radial`, `precision`, `cache`, `warmup`, `samples`,
`iterations`. Local model paths are relative to the configuration file. `--timeout` limits each isolated worker.

### Results and accuracy

A report keeps per-sample seconds, median/minimum/p95, median absolute deviation, atom-steps/s, systems/s, setup and
first-call latency, accuracy, peak memory, the workload and provenance. Process peak memory includes Python, the
model preparation and (in the final peak) the accuracy oracle, so it is not the cost of one inference. CUDA reports
device-wide snapshots and Torch allocator peaks separately; Torch counters omit the native engine's allocations.

Synthetic and checkpoint models are checked against the mace-torch fp64 model API on an independently built graph.
Exported `.tmace` programs are checked against TurboMACE's CPU exact mode. Neighbor cases compare edge sets with
vesin. Default absolute tolerances:

| Mode | Energy, eV/atom | Force, eV/Å | Stress, eV/Å³ |
|---|---:|---:|---:|
| fp64 exact | 1e-10 | 1e-9 | 1e-10 |
| fp64 spline | 1e-6 | 1e-5 | 1e-6 |
| fp32 | 2e-5 | 2e-4 | 2e-5 |

An accuracy failure makes the case an error even when timing completed. Case statuses are `success`, `skipped`,
`error` and `timeout`; use `--require-all` for a baseline, since otherwise a successful run can contain skips. Each
case runs in a fresh process with thread limits set before numerical libraries load, and the report is saved after
each case.

CPU cases also carry a `profile`: after the unprofiled timed samples, three more calls (`--profile-calls N`) record
per-stage and per-op times and the share of the wall time they cover. `TM_PROFILE` itself is refused in benchmark
runs.

### Reproducing and comparing

Keep together: the result JSON, configuration and Git revision; the environment snapshot from
`build_tools/snapshot.py`; the build settings; the machine, allocation, threads and affinity; and any explicit model
file (the report records its hash). `build_tools/build.sh` records build provenance against the loaded extension's
hash; a report without it is not comparable (record a manual build with `build_tools/record_build.py --build-dir`).

```bash
.conda/dev/bin/python -m bench.suite compare \
    bench/results/cpu-baseline.json bench/results/cpu-candidate.json \
    --threshold 0.03 --output bench/results/cpu-comparison.json
```

The comparison uses median wall time; a slowdown above 3% fails, as in [CONTRIBUTING.md](../CONTRIBUTING.md), and
an accepted regression needs a written justification. Missing, failed or changed cases and incompatible provenance
are never a pass. The Git revision, extension hash, assigned cores and CMake project hash may differ; changes to the
runner, dependencies, hardware, workloads, compiler flags or BLAS make the reports incomparable. Inspect raw samples
and rerun noisy cases: the threshold is a policy, not a significance test. On a cluster,
`scripts/cluster/merged_gate.slurm` (stage `bench`) runs `bench/configs/cuda.json` on the candidate and on `BASE`
(default `origin/main`) with one harness, then compares.

To benchmark a trusted model of your own, pass `--model /absolute/path/to/model.model` (or a `.tmace`). PyTorch
checkpoint loading can execute code, so only load files you trust, and choose fixtures with elements the model
supports.

## Controlled CPU timing gate

A 3% limit on a CPU change only means something when base and candidate are built and timed in the same job, on an
idle node, pinned and interleaved. One command does that on BlueBEAR (site-specific lines are at the top of the
script):

```bash
sbatch --export=ALL,BASE=<worktree or git ref>,CAND=<worktree or git ref> scripts/cluster/cpu_gate.slurm
```

`CAND` defaults to the submission directory and `BASE` to `origin/main`. The job takes an exclusive node and pins
one socket. Other variables (all listed in the script header): `CONFIGS`, `ROUNDS` (3 or more), `THRESHOLD`, `ONLY`
and `SKIP` (regular expressions on case names), `MODEL`, `OUT`, `REQUIRE_CONTROLLED=1`, `PREPARE_ONLY=1`.
`BASE=CAND` times one build against itself to measure the node's noise.

`bench/cpu_gate.py` starts a fresh interpreter per build, case and round, alternating the builds `ROUNDS` times. The
accuracy oracle and profile run in round 1 only. It sets `TM_BENCH_ENGINE_ROOT` (the checkout whose revision and
build are recorded) so one harness measures both builds, and `TM_BENCH_VALIDATE=repeat` for later rounds. Output in `OUT`: `base.json` and `cand.json` (suite reports with
every round's median), `compare.json`, `table.txt`/`table.md`, `gate.json` (verdict and flagged cases), `runs.jsonl`
and `environment.txt`. The exit status is 0 only when every case passes.

| Config | Cases |
|---|---|
| `cpu.json` | the 23 one-thread cases |
| `cpu-fp32.json` | fp32 twins of the main graph cases |
| `cpu-16t.json` | 16 threads, fp64 and fp32, 64–10648 atoms |
| `cpu-sweep.json` | 1–64 threads at 1000 atoms, fp64 and fp32 |
| `cpu-large.json` | one 97336-atom case, 16 threads, fp32 |
| `cpu-real.json` | 40–10985-atom SrTiO3 cells for a real checkpoint; pass a model with Sr, Ti and O as `MODEL` |

The first four make the default `CONFIGS`. Verdicts per case:

- `pass`: within the threshold, or faster.
- `regression`: more than 3% slower and every candidate round slower than every base round.
- `inconclusive`: more than 3% slower but the rounds overlap; rerun with `ROUNDS=5 ONLY=<case>`. Not a pass.
- `incomparable`: missing, failed or changed, or different provenance.

`noisy` flags a case whose round medians spread by more than the threshold; `uncontrolled` one whose run reported a
pinning or load problem. With `BASE=CAND`, any case beyond the threshold is listed as too noisy to gate on.
`python -m bench.suite compare` applies the same round rule to any two reports with round medians (`--strict` for
the plain median rule).

Linux CPU workers record `environment_check`: unset `OMP_PROC_BIND`/`OMP_PLACES` with several threads, more
threads than allowed CPUs, no restriction to part of the node, and other processes busy during the timed calls.
`--require-controlled` fails a run, or makes a comparison incomparable, when that evidence is missing or bad.

To record a baseline, run the gate with `BASE=CAND` on an exclusive node, check `gate.json`, and save `base.json`
with a manifest of the node, job, revision, build hashes and configurations. Compare a later candidate against it
only on the same node type and build settings; otherwise rerun the base in the same job.

## Comparisons with other MACE implementations

These scripts answer "how much faster than mace-torch?": they time each implementation the way a user calls it, on
the same weights and structures, over a range of sizes, and print multiples of the baseline and atom-steps/s
(`--metric speedup|atom-steps|both`, `--plot file.png`, `--output file.json`). Models default to a seeded synthetic
128-channel model (`--model synthetic:small|medium|large`) or take a trusted mace-torch file. Structures are rattled
diamond cells; each step displaces the atoms (drawn before the clock starts) and evaluates energy, forces and
stress. Tools are written `name[:device[:precision]]`, with device `cpu` or `gpu`.

```bash
python -m bench.compare_serial                     # one structure per call through ASE, 8-1728 atoms
python -m bench.compare_serial --model my.model --sizes 64,216,512,1000,2000 \
    --tools mace:cpu,symmetrix:cpu,turbomace:cpu,turbomace:gpu --metric speedup --plot bench/results/serial.png
python -m bench.compare_batched --sizes 8,64,216 --batches 1,2,4,8,16,32
python -m bench.compare_batched --device gpu --sizes 64 --batches 1,8,64,256 --metric atom-steps
```

`compare_batched` times B cells per call: mace-torch through torch-sim (the baseline), `turbomace-torchsim`,
TurboMACE's batched `compute([atoms, ...])` and serial loops, and records the largest energy, force and stress
differences.

**MD and relaxation.** `compare_md` and `sweep_md` time `turbomace.md` against torch-sim's `integrate` and ASE
integrators driving TurboMACE, with the same model, ensemble, temperature, time step and steps. `compare_md` also
reports NVE drift and NVT temperature and energy agreement. `compare_relax` and `sweep_relax` time
`turbomace.relax` against torch-sim's `optimize` with the same optimiser, cell treatment and `fmax`, and re-evaluate
every final structure. All drivers warm each engine before the clock starts.

```bash
python -m bench.compare_md --model synthetic:small --count 16 --steps 200
python -m bench.sweep_md --model build/models/mace-omat-0-medium.model --device gpu --precision fp32 --large
python -m bench.compare_relax --model synthetic:small --count 32 --optimizers lbfgs,fire
python -m bench.sweep_relax --model build/models/mace-omat-0-medium.model --device gpu --precision fp32 \
    --tools turbomace --refill eager,auto,0.5 --max-atoms 4096 --total-atoms 32768
```

`sbatch --account=<project> --export=ALL,TM_ENV=<python env> scripts/cluster/md_gpu.slurm` runs the MD tests and
both MD scripts on an A100; `relax_gpu.slurm` and `relax_sweep.slurm` do the same for relaxation. Add
`TM_BENCH_REPEATS=3` for repeated runs in fresh processes, then summarise them with `python -m bench.repeat_stats`.

**Capacity.** `python -m bench.plan.capacity --package tm --out C1-tm.jsonl` searches for the largest cell that
completes three jittered energy, force and stress calls, in fresh processes. `--md-steps 100` instead requires 100
velocity-Verlet steps at 300 K with every evaluation checked. If the search reaches `--max-atoms` without a
failure, the largest size is a lower bound.

Reading the numbers:

- mace-torch cannot run on the Apple GPU, so on a Mac its tools use the CPU. Only Symmetrix-XL built from source on
  macOS has a Metal backend (`symmetrix:gpu`).
- symmetrix needs its Python package and `symmetrix_extract_mace`; exports are cached by checkpoint and versions. Its
  kernels compile at run time with `$CXX` (Homebrew `g++` on macOS when unset). Match `--threads` across tools.
- Each TurboMACE tool gets its own engine so tools do not evict each other's cached graphs.
- The calculators' own neighbour handling is included. Timings on a busy laptop vary by up to 2x: use more `--steps`
  and compare minima.

## Specialised benchmarks

**Path-integral MD.** `bench.pimd` times `turbomace.pimd` on water boxes with P beads against classical MD on P
replicas, and reports host syncs, per-stage times and three memory figures (engine buffers, Torch allocator,
device-wide change). `--plumed` adds a restraint per walker; `--neighbor-list centroid` shares centroid candidates
between beads (compare full-step time before enabling it); the `contraction` subcommand compares D3 on all beads,
on fewer beads and at the centroid.

```bash
python -m bench.pimd --model ~/.cache/mace/MACE-OFF23_small.tmace --device cuda --precision fp32 \
    --molecules 32 64 --beads 8 32 --steps 200 --skin 1.0 --output bench/results/pimd-cuda-fp32.json
python -m bench.pimd_multi_gpu --model ~/.cache/mace/MACE-OFF23_small.tmace --precision fp32 \
    --molecules 32 64 128 --beads 32 --walkers 1 2 4 8 --steps 200 --output bench/results/pimd-multi-gpu.json
TM_IPI=$PWD/.conda/ref/bin/i-pi python -m bench.pimd_ipi --model ~/.cache/mace/MACE-OFF23_small.tmace \
    --system box --molecules 32 --beads 32 --steps 400 --clients cuda:1 cuda:4 cpu:4 --walkers 1 8 \
    --output bench/results/pimd-ipi-box.json
python -m bench.pimd_dispersion --model ~/.cache/mace/MACE-OFF23_small.tmace --beads 32 \
    --systems water:32 water:64 benzene:2 --output bench/results/pimd-dispersion.json
```

`pimd_multi_gpu` compares one device with a `MultiGPU` pool and checks that the walkers' kinetic energies agree.
`pimd_ipi` compares i-PI with `turbomace-ipi` clients against native `turbomace.pimd`; `--target-sem-mev 1` projects
the wall time to a 1 meV/atom standard error. `pimd_dispersion` gives the share of a step spent in D3 or D4. The
studies (`pimd-exchange`, `qtb-anharmonic`, `pimd-adiabatic`, `qt-gle-water`, `gle-harmonic`) are described in the
[PIMD](https://turbomace.readthedocs.io/en/latest/guide/pimd.html),
[quantum thermal bath](https://turbomace.readthedocs.io/en/latest/guide/quantum-thermal-bath.html) and
[centroid potential](https://turbomace.readthedocs.io/en/latest/guide/pimd-coarse-graining.html) guides.

**Polar models.** `bench.polar` times a MACE-POLAR checkpoint against mace-torch through ASE on NaCl cells and water
clusters. mace-torch needs `mace-torch==0.3.17` and `graph_longrange==0.4.4` (install them with `--no-deps --target
.conda/oracle` and set `PYTHONPATH=$PWD/.conda/oracle`). Use `--repeat 20` or more so mace-torch's warm-up is
excluded, and `--no-mace` to A/B an engine change.

```bash
python -m bench.polar --model ~/.cache/mace/MACE-POLAR-1-S.model --device cuda --precision fp32 \
    --sizes 2 4 6 --clusters 64 --repeat 20 --output bench/results/polar-cuda-fp32.json
```

**Dispersion.** `bench.bench_dispersion` times MACE alone, host composition and resident composition of MACE plus
D3/D4 on a CUDA build with dispersion (synthetic fp32 MACE, PBE, energy, forces and strain; `--atm` adds the
three-body term). `bench.dispersion_cpu` times the host D3/D4 contexts alone on SrTiO3 cells; run one process per
setting of `TM_ATM_SIMD`, `TM_C6_CACHE_MB` or `TM_EEQ_MINRES` to A/B the host paths. The scalar three-body loop
takes minutes per call at 2560 atoms on one thread, so cap `--repeat` there.

```bash
python -m bench.bench_dispersion --models d3 d4 --repeats 3 4 --samples 15 --output bench/results/dispersion-pair.json
OMP_NUM_THREADS=16 python -m bench.dispersion_cpu --sizes 2 4 8 --cases d3 d3_atm d4_noatm d4 --repeat 3
```

**Domain decomposition.** `turbomace bench domain REPS STEPS` times MD of one structure over the ranks, one engine
memory mode per series (`--mode untiled|tiled|tiled-keep|offload`, `--grid PxxPyxPz`). `--capacity` searches the
largest system per mode and `--check RECORDS --require 1,3,6,9` requires the same energy on every GPU count. Every
rank runs the command, one per GPU; rank 0 prints a `DD {json}` line that `collect.py` turns into records:

```bash
MASTER_ADDR=$(hostname) MASTER_PORT=29500 srun -n 3 --gres=gpu:3 turbomace bench domain 41 60 --model omat.tmace
```

**Device memory (CUDA).** `python -m bench.memory_breakdown model.tmace --sizes 6 12 20 --precision fp32 fp64
--output mem.json` prints the engine's device memory per atom by category for rattled SrTiO3 cells.

**CUDA graph replay.** Record each case's replay eligibility when comparing schedules. `TM_PROFILE=1` disables
replay, so keep profiles separate from wall timings.

**HIP.** Record the exact build, run the hardware validation, then time and compare in the suite's format:

```bash
python build_tools/record_build.py --build-dir build/hip
python scripts/hip/validate.py
python -m bench.hip --output bench/results/hip-baseline.json
python -m bench.hip --output bench/results/hip-candidate.json   # after rebuilding with the same toolchain
python -m bench.suite compare bench/results/hip-baseline.json bench/results/hip-candidate.json
```

The default matrix has eight graph cases (fp64/fp32, spline/exact, two sizes), 35 steady-state calls each;
`--scopes graph e2e ase`, `--variants`, `--repeats` and `--model` change it. HIP timing includes host-to-device
staging and readback. A report must carry the HIP build, runtime and device provenance and the native owned-device
and host-RSS peaks to be comparable; the owned-device peak excludes hipBLAS workspace and runtime allocations, so it
is not a complete device-memory peak. `scripts/hip/bench_displacements.py` times serial and batched Vibrations and
Phonons, and `scripts/hip/qualify_foundation.py` checks a trained checkpoint. For opt-in runtime compilation and
graph replay, keep a generic reference and require positive dispatch counters; see
[runtime preparation](https://turbomace.readthedocs.io/en/latest/guide/hip-runtime-preparation.html).

## Publishing results

Put the result JSON files and their `manifest.json` in one directory, then run `python -m bench.report --set <dir>`.
It regenerates `docs/_generated/benchmarks.md`, and the plots in `docs/_static/benchmarks/`;
`python -m bench.report --check` fails if the committed tables do not match the archives.

The CPU engine tables come from one `cpu_gate.slurm` run per CPU type (`--cpu-set`, repeatable; default the
`tests/fixtures/benchmarks/*-cpu-controlled-2026-11-15/` sets). Each set's `manifest.json` names its runs, the ISA
module of each (`modules`), the main-table run (`table_run`), the exact-radial run (`exact_run`) and an optional
`reference` set. They become `docs/_generated/cpu.md`. `--codes-set` gives
`docs/_generated/cpu_codes.md`, `--dispersion-set` gives `docs/_generated/cpu_dispersion.md`, and `--cpu-relax`
replaces the CPU rows of the relax/MD set.

## External PLUMED

Use a local MACE-OFF23 small `.tmace` model and the
[optional PLUMED extension](../build_tools/README.md#optional-plumed-batch-extension).
The [PIMD guide](../docs/guide/pimd.md#use-a-plumed-centroid-bias) lists the supported
input policies, drivers and restart protocols. Run from the checkout with the kernel selected.

```bash
export PLUMED_KERNEL="$PWD/.conda/plumed/lib/libplumedKernel.so"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
MODEL="$HOME/.cache/mace/MACE-OFF23_small.tmace"
python -m bench.plumed --model "$MODEL" --device cpu --walkers 1 8 32 --beads 4 \
    --steps 100 --repeat 5 --history 100 1000 10000 --output cpu.json
python -m bench.plumed --model "$MODEL" --device cuda --walkers 1 8 32 --beads 4 \
    --steps 100 --repeat 5 --output cuda.json
python -m bench.plumed --model "$MODEL" --device cuda --molecules 8 64 --npt \
    --beads 0 1 8 32 --print-stride 1 100 --walkers 1 --output periodic.json
python -m bench.plumed --model "$MODEL" --device cpu --beads 8 --checkpoint 10 \
    --steps 100 --modes python native --actions metad --output checkpoints.json
python -m bench.plumed --model "$MODEL" --device cuda --beads 0 1 --actions energy metad \
    --modes python native overlap --walkers 1 8 --steps 40 --repeat 3 --output model.json
python -m bench.plumed --model "$MODEL" --device cuda --walkers 1 --beads 4 --history 10000 \
    --actions history --modes python native overlap --steps 100 --repeat 3 --output hills.json
```

`--beads 0` runs classical MD. Positive counts run PIMD. The `torch` distance control is
PIMD-only, checkpointing requires PIMD, and `energy` requires MD or one bead. Incompatible
combinations are skipped. `--molecules 0` selects isolated water. For just the reference binding use
`--modes python`. The `--history` scan uses that binding even when the trajectories use native code.
`--actions history` starts each timed trajectory from the same fixed HILLS file and includes the
restart cost. Compare direct summation with grids using `--grid-bins 0 120 240`.

Each wall sample covers a complete run, including file setup, initial forces and finalisation.
The script warms up for ten steps and reports the median per advanced step. It counts each bead
as a separate system for atom-steps/s. `commands_us` times warmed calculation and update on host
arrays without centroid formation, transfers or dynamics. `batch_setup_ms` measures opening all
contexts separately. A separate statistics pass counts rebuilds, synchronisations and retries.
Peak RSS is process-wide. PyTorch peaks cover allocations visible to its allocator and may include
earlier live graphs. Engine allocations are reported separately. Run a single case per process
for memory comparisons.

### Example measurements

These local measurements used PLUMED 2.10.2, Python binding 2.10.0, fp32, one CPU thread,
one isolated water per walker, four beads, a distance restraint, no PRINT and 0.25 fs steps.
Times are ms per batch step for five 100-step runs. The same CUDA-enabled engine was used
for CPU and CUDA. The overlap worker had a second CPU core available.

| Device | Walkers | Unbiased | Device restraint | Python | Native | Native overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| i7-14700KF | 1 | 0.636 | 0.704 | 0.770 | 0.751 | — |
| i7-14700KF | 8 | 2.545 | 2.658 | 2.793 | 2.838 | — |
| i7-14700KF | 32 | 9.542 | 9.499 | 9.836 | 9.992 | — |
| RTX 4080 SUPER | 1 | 0.436 | 0.550 | 0.585 | 0.559 | 0.546 |
| RTX 4080 SUPER | 8 | 0.838 | 0.909 | 1.040 | 0.996 | 0.946 |
| RTX 4080 SUPER | 32 | 2.006 | 2.073 | 2.487 | 2.353 | 2.210 |

At 32 walkers CUDA throughput increased from 154,421 atom-steps/s with Python to 173,720
with overlap. The sweep reached 281 MB of PyTorch allocations and 1.36 GB process RSS.
CPU native reached 38,429 atom-steps/s and the CPU sweep peaked at 632 MB RSS.
On CPU, the 32-context command loop took 240 µs through Python and 114 µs in serial C++.
The native end-to-end time was 1.6% longer on this CPU run. In a separate sweep with four available CPU cores, `--threads 1`, `2` and `4` took 118, 81 and
45 µs respectively. Whole steps took 9.73, 9.73 and 9.61 ms. Leave the thread count at one
unless the kernel and actions support concurrent contexts and a whole-step benchmark benefits.

The following exploratory measurements used the local development engines while CPU tests
were running. For eight classical MD walkers with `ENERGY`, Python, native and overlap took 0.927, 0.847
and 0.919 ms on CUDA. The model dependency limits overlap. On CPU the two synchronous paths
took 1.03 and 1.09 ms. Use synchronous native first for energy-dependent runs.

At 10,000 hills, direct evaluation took 78.8 µs against 7.5 and 7.6 µs for 120 and 240 bins.
Maximum differences over 501 distances between 0.401 and 1.599 Å were 1.60e-5 and 6.81e-6 eV,
and 0.0080 and 0.0026 eV/Å. Both grid forces agreed with direct at the two endpoints, which
are far from these hills. Restart took 37, 44 and 47 ms respectively. Building the direct history
from 1,000 to 10,000 hills cost 71 µs per step including deposition. On a short 100-step run
with one walker, the native direct and 120-bin cases took 1.21 and 1.17 ms/step on CPU,
and 1.24 and 1.24 ms/step on CUDA. Check convergence and the grid boundaries for the actual CV.

### CUDA timeline

Use one overlap case with Nsight Systems. The extra profile pass traces up to 32 steps.
Keep profiling out of the wall comparison above.

```bash
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite -o plumed-eight \
    python -m bench.plumed --model "$MODEL" --device cuda --steps 40 --repeat 2 \
    --walkers 8 --beads 4 --modes overlap --trace --output profile.json
python -m bench.plumed_trace plumed-eight.sqlite
```

For eight walkers the host worker spent 1.859 ms in PLUMED over 32 evaluations after step zero.
CUDA kernels ran during 1.803 ms of those calls (97.0%). The main thread spent 0.167 ms joining
the worker. The trace contained 52,424 bytes host-to-device and 32,413 bytes device-to-host
across the whole driver. The overlap fraction describes concurrent activity. Use the unprofiled
wall samples to measure the speedup.
