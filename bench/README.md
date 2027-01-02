# Reproducible benchmarks

How to run, compare, gate and publish TurboMACE benchmarks. Measured results are in the reports under
[`baselines/`](baselines/). Raw results, finished experiments and their scripts are in the TurboMACE data store. The
[guide of 22 December 2026](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/README.md) also has the checklists written for individual kernel changes.
Some reports name a script that has left `bench/`. Find it at the revision the report gives, or at `b884fcb5`.

## CUDA workload matrix

For the SM100 mixed projection compare the default with
`TM_SM100_MIXED_PROJECTION=0` on the same binary and frames. Include
wide displacements and cool and hot trajectories. Keep the reference
and direct force checks on every frame. Record the shape transition
with `tests/backends/cuda/test_cuda_sm100_projection.py` and
`TM_OMAT_TMACE`.

For SM80 graph replacement, use moving frames with repeated list expiry.
Compare with `TM_GRAPH_OVERLAP=0` and confirm `cuda graph: eager replacement`
in a separate debug run. Keep the replacement calls in the timings.

For A100 fp32 single-species density models, include the 4,096-atom
boundary and compare the default with `TM_LIN_TC=0` in fresh processes.
Record the padded degree and check both directions with `TM_DEBUG=1`
outside timed runs.

Run `turbomace bench cuda-workloads` on Linux or WSL for the
[single-GPU measurements](baselines/cuda-workloads.md). Use
`turbomace bench cuda-simulation` for full NVE and FIRE runs and
`turbomace bench cuda-history` to test how changes in the element set
affect subsequent MgO calls. The module commands below run the same drivers.

Use a clean checkout,
CUDA build, one idle GPU and one CPU thread. Supply a full medium export with
the elements in the requested cases. Set the model paths below before running.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
rev=$(git rev-parse HEAD)
mkdir -p bench/results/workloads
out=bench/results/workloads
for section in scale systems motion interfaces; do
  python -m bench.cuda_workloads --revision "$rev" --model "$MPA" --section "$section" > "$out/$section.jsonl"
done
for model in MP0 OMAT; do
  python -m bench.cuda_workloads --revision "$rev" --model "${!model}" --section models > "$out/$model.jsonl"
done
for precision in fp32 fp64; do
  for radial in spline exact; do
    python -m bench.cuda_workloads --revision "$rev" --model "$MPA" --section precision \
      --precision "$precision" --radial "$radial" > "$out/$precision-$radial.jsonl"
  done
done
python -m bench.cuda_simulation --revision "$rev" --model "$MPA" > "$out/sim.jsonl"
python -m bench.cuda_history --revision "$rev" --model "$MPA" > "$out/default.jsonl"
for budget in 768 4096; do
  python -m bench.cuda_history --revision "$rev" --model "$MPA" --budget-mib "$budget" > "$out/$budget.jsonl"
done
```

For interleaved public comparisons, use a matching Symmetrix export and replace
`--section scale` with `--section public --public-model "$SX"`. Run
`public-large` and `public-materials` in fresh processes. The first two
sections require Mg and O. For the last, include all requested elements or
limit each invocation with, for example, `--systems Si sheet Cu slab cluster`.
Use `--section smoke --blocks 1` only for setup checks.

For #1023, compare the automatic mixed CUDA linears with the previous
768-row crossover in separate processes. Use a clean environment with the
default atomic receiver and no other tuning overrides. Repeat on both A100
and B200 with MPA-0 medium and OMAT-0 medium. Keep the models in separate
output directories.

```bash
args=(--revision "$(git rev-parse HEAD)" --model "$MPA" --precision mixed --section mixed-density)
env -u TM_LIN_SMALL_N python -m bench.cuda_workloads "${args[@]}" > auto.jsonl
TM_LIN_SMALL_N=768 python -m bench.cuda_workloads "${args[@]}" > previous.jsonl
```

This section measures accuracy only. Each worker evaluates the same
ordered graph in exact CUDA fp64 and three times in mixed precision.
`--blocks` changes the mixed call count. Match the model, extension,
fixture hashes and per-system edge counts before comparing. Errors are
reported separately for each structure, including site energies and
stress divided by that structure's volume. Inspect the spline diagnostic
and the notices as well as the errors. A successful exit verifies the
calculation completed even if the energy error exceeds 1e-6 eV per atom.

Keep stdout JSONL and stderr logs. The first record includes the supplied
revision and hashes of the files actually loaded. Check them before comparing.
Use a separate process per section to reproduce the element history and keep
profiling separate from timing. Inspect every error record and the exit status.
These workload measurements complement the matched-build `bench.suite compare`
gate for engine changes.

### Deterministic sender reductions on CUDA

Use a trusted two-interaction silicon program on an unshared A100 or B200.
The matrix uses rattled diamond Si with 1,000, 20,480 and 32,768 atoms.
Start with `--sizes 8` to check the environment. Use fresh output paths.

```bash
python -m bench.cuda_sender --model "$MPA" --sizes 8 --output smoke.json
python -m bench.cuda_sender --model "$MPA" --output si.json
python -m bench.cuda_sender --model "$MPA" --scale 0.74 --output compressed.json
python -m bench.cuda_sender --model "$MPA" --radial exact --output exact.json
```

Each size uses a fresh eager fp64 per-edge reference and six fp32 workers.
Both eager and forced CUDA graph runs compare deterministic rows, opt-in
integer sums and float atomics. The atomic control allows the other default
non-deterministic schedules too. The workers clear inherited `TM_*` tuning
apart from the kernel cache and NVRTC library paths. Each wall time covers
one `compute_graph` on a resident full graph through delivery of host energy,
forces and virial. First calls, capture and steady-state samples are separate.
The report includes peak process RSS in bytes, a baseline and sampled total
device memory in MiB. Sampling can miss short peaks.

Check `complete` and `summary` before comparing times. Every call, including
warmup, contributes to maximum absolute errors in energy per atom, force
components and stress components. An unexpected dispatch, fallback, change
in deterministic bits between calls or workers, or larger fixed-point error
than rows suppresses the ratios and returns a nonzero status. Partial output
retains finished workers. Ratios over one in `rows_over_fixed` favour integer
sums. Repeat on the target models and the compressed cells before considering
a change to the default. Run `tests/backends/cuda/test_cuda_native_746.py`
separately for deliberate overflow and retry.

## `turbomace bench <name>`

Every benchmark runs by name: `turbomace bench --list` lists them, with the devices and packages each needs, and
`turbomace bench <name> --help` shows its options. Arguments after the name go to the benchmark unchanged, except
the selector flags below.

| Name | Driver | Selector flags |
|---|---|---|
| `engine` | built in (`turbomace_doctor`): `turbomace bench engine MODEL.tmace` | |
| `crystal-auto`, `crystal-strain`, `crystal-updates`, `crystal-admission`, `local-update-breakeven` | `crystal_auto.py`, `crystal_strain.py`, `crystal_updates.py`, `crystal_admission.py`, `local_update_breakeven.py` | CUDA crystal and local-update studies |
| `auto-list-displacement`, `first-md`, `md-schedule` | `auto_list_displacement.py`, `first_md.py`, `md_schedule.py` | CUDA neighbour-list reuse, first trajectories and MD scheduling |
| `suite` | `suite.py` (`run --config NAME`, `list`, `compare`, `qtb-water`); `suite hip ...` runs `hip.py` | a config name stands for `bench/configs/NAME.json` |
| `smoke` | `suite.py run --config smoke` (default `--output bench/results/smoke.json`) | |
| `cpu-gate`, `serial`, `batched`, `neighbors`, `memory`, `multi-gpu`, `capacity`, `pimd-ipi`, `qtb` | `cpu_gate.py`, `compare_serial.py`, `compare_batched.py`, `bench_neighbors.py`, `memory_breakdown.py`, `multi_gpu.py`, `plan/capacity.py`, `pimd_ipi.py`, `qtb_water.py` | |
| `cold-start`, `ase`, `export`, `lammps` | `cold_start.py` (fresh-process import, load, first and second call), `ase_overhead.py` (ASE calculator vs `compute()` vs the engine on small cells), `export_time.py` (`turbomace-export` time and size), `lammps_md.py` (`pair_style turbomace` NVE atom-steps/s) | `neighbors --device cpu`: the native list against ASE, vesin and matscipy |
| `md`, `relax` | `compare_md.py`, `compare_relax.py` | `--sweep`: `sweep_md.py`, `sweep_relax.py` |
| `collective-variables`, `umbrella-md` | `collective_variables.py`, `umbrella_md.py` | Collective variable costs and batched umbrella windows |
| `domain-cpu` | `domain/cpu_sockets.py` | one CPU process per socket ([results](domain/cpu_sockets.md)) |
| `domain-staggered` | `domain_staggered.py` | CUDA, four ranks |
| `skin-stretch`, `skin-stretch-driver` | `skin_stretch.py`, `skin_stretch_driver.py` | CUDA kernel (needs `nvcc`) and full MD driver |
| `dispersion` | `bench_dispersion.py` | `--host`: `dispersion_cpu.py` |
| `cg-reuse` | `cg_reuse.py` | `--sass`: `cg_reuse_sass.py` (two `TM_KERNEL_CACHE` directories, cuobjdump) |
| `polar` | `polar.py` | `--outputs`: `polar_outputs.py`; `--cpu`: `polar_cpu.py`; `--check-precision`: `polar_precision.py`, [`--open-limit`](baselines/polar-open-rotation-2026-12-27.md): `polar_rotation.py` |
| `phonons` | `phonon_frontends.py` | `--sweep`: `phonon_sweep.py` |
| `phonon-displacements` | `phonon_displacements.py` | `--strategies`: `all`, `symmetry`, `coloring`, `both`, `hops3`, `hops2` |
| `pimd` | `pimd.py` | `--multi-gpu`: `pimd_multi_gpu.py`; `--dispersion`: `pimd_dispersion.py` |
| `domain` | `domain/dd.py` | `--capacity`: `domain/cap_dd.py`; `--check`: `domain/check_energies.py`; `--scaling`: `domain/scaling.py`, `--rank-summary`: `domain/profiles.py` |
| `liquid-mts` | `liquid_mts.py` | Fit a conservative split and check residuals and CPU costs on held-out liquid trajectories |
| [`fast-model-md`](baselines/fast-model-md-2026-12-29.md) | `fast_model_md.py` | `--model MODEL.tmace --system srtio3 --output DIR` fits a fast model, times MD that calls the full model every few steps and compares NVE runs with ordinary ones. Give ordinary steps up to one that fails. |
| [`quartic-validation`](baselines/b200-quartic-nve-780.md) | `quartic_validation.py` | `--model PATH --element Si --temperature 450 --seed 13107 --ps 96` compares the public driver with full-force controls. Use the same equilibrated start in every arm. |
| `gaudi` | `gaudi/ef_steps.py` (Gaudi2 card) | `--ab`: `gaudi/ab.py`; `--kernels`: `gaudi/kernel_times.py`; `--timeline`: `gaudi/host_timeline.py`; `--bundles`: `gaudi/bundles.py` |
| `cuda-sender` | `cuda_sender.py` | `--model MODEL.tmace --output OUT.json` on one CUDA device with NVML or `nvidia-smi` |
| [`cuda-spline-tables`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-spline-tables-970.md) | `cuda_spline_tables.py` | `select`, `grow`, `host`, `layout` or `grid`, then `MODEL.tmace --sets 8 12 30 --precision fp32 fp64 --output OUT.json`. One process per case, run twice (the first can compile kernels). Needs an unshared GPU. NVML or `nvidia-smi` samples CUDA device zero by GPU UUID. |
| [`shared-opes`](#shared-opes-histories-on-mpi-ranks) | `shared_opes.py` | One water walker per MPI rank with PLUMED built for shared OPES. |
| studies | `qtb-anharmonic`, `gle-harmonic`, `pimd-adiabatic` (`--cost`: `pimd_adiabatic_cost.py`), `conditional-force`, `mean-force-variance`, `md-thermostat`, `plumed-metad-grid`, `plumed-walkers`, `plumed-md`, `surrogate-swap`, `swap-overlap`, `readout-ridge`, `readout-stability`, `readout-sweeps`, `readout-stream`, `training-changing`, `centred-energy`, `training-graph-buckets`, `phonon-bloch`, `materials-transfer`, `hybrid-muon`, `native-sampling` (`--deposition`: `sampling_deposition.py`), `sampling-statistics`, `shared-walkers` | |
| tools | `report` (`report.py`), `stats` (`repeat_stats.py`), `piglet-xml` (`piglet_xml.py`), `gaudi-fixtures` (`gaudi_fixtures.py`), `op-inventory` (`op_inventory.py`), `split-radial` (`split_radial.py`) | |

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
| `cuda.json` | 17 | 64–1000 atoms, fp64/fp32, batches up to 8, graph reuse/rebuild, density/attention blocks, end-to-end and ASE |
| `metal.json` | 21 | Apple GPU, fp32: 64–1728 atoms, batches of 8, outputs, graph reuse/rebuild, density/attention/three-layer blocks, 32- and 128-channel models, resident MPS tensors, end-to-end, ASE and torch-sim on `mps` |
| `gaudi2.json` | 8 | Intel Gaudi2 (`device: hpu`, fp32) on MACE-MP-0 medium (`build/gaudi/fixtures/mp0_medium.tmace`, from `python -m bench.gaudi_fixtures`): bulk 216, 1728 and 10,648 atoms, end-to-end, ASE, a batch of 16, triclinic, molecule. Records the card's module id, driver, `tpc-clang` and named device buffers. On Sol: `GAUDI_STAGES=bench sbatch scripts/cluster/sol_gaudi.slurm` |
| `torchsim.json` | 7 | Optional CPU/CUDA fixed-state calls, cached/rebuilt neighbors, batching and CUDA fp32 |
| `scaling.json` | 9 | Larger CPU workloads: 1,000/4,096/10,648 atoms, batches of eight 216-atom systems, a 128-channel model |

`scaling.json` needs more memory and time; raise the per-case limit with `--timeout 1800`. On a CPU-only machine,
`torchsim.json` records its GPU cases as skipped, so keep only its three CPU cases for a `--require-all` run.
Synthetic models exercise the supported architectures; their timings do not predict every trained model.

Prepare the Gaudi2 fixtures on a CPU host from a trusted MACE-MP-0 medium export. For the
small resident and domain checks, run the following from the checkout.

```bash
python -m bench.gaudi_fixtures --program "$MP0_TMACE" --sizes 864
```

This writes `residual_ops`, `mp0_ops_108` and `mp0_864` in `build/gaudi/fixtures`.
The default includes a synthetic program built from the test helpers and the reference
executor's values and gradients. Omit `--sizes 864` to add the two larger benchmarks
needed for a complete `ef_steps.py` run. Those cost considerably more CPU memory and time.
The output directory includes the supplied program under the name `mp0_medium.tmace` used
by the Gaudi tools. Select a fresh `--out` directory if a different program already exists.
Transfer the directory intact. Run the first command on the receiving host before
requesting card time. It checks the names and hashes of all programs and NPZ files
listed in a trusted `manifest.json`. Older manifests lack the NPZ hashes and need to
be regenerated. Then run the step comparison on one card.

```bash
python -m bench.gaudi_fixtures --verify
turbomace bench gaudi mp0_ops_108 mp0_864 --steps 4
```

Gaudi2 scripts in `bench/gaudi/` include the following tools.

- `ef_steps.py` checks each call against the CPU fp64 and fp32 spline references and the
  fp64 exact-radial reference where present (required up to 20,000 atoms). The G2 limits
  are 2e-5 eV/atom, 2e-4 eV/Å and 2e-5 eV/Å³. Error fields are maxima over all calls.
  A failing comparison or a change between repeated calls returns nonzero. The first
  step includes compilation. A single call leaves repeatability and warm throughput
  unset. `edges` includes padding and `live_edges` excludes it.
- `ab.py`: in-process interleaved A/B of two `GaudiModel` configurations (`--a`/`--b` keyword arguments as JSON,
  `--b-env NAME=VALUE`), alternating call by call so the shared node's drift cancels; prints B/A with a bootstrap
  95% interval and a verdict against the 3% gate. Every pair, including warm-up, must agree on
  energy, forces and any requested stress within the G2 limits. These comparisons use displaced
  structures. Check the unmodified structure with `ef_steps.py` first. The separate `--halo-cells`
  mode compares host and HCCL exchange and checks every rank. Both modes return nonzero for a
  parity failure, a slowdown or inconclusive timing (fewer than two pairs or an interval crossing
  the slowdown limit). Use an idle allocation for the final decision.
- `kernel_times.py`: per-kernel device times, one sync around each launch (plans off).
- `host_timeline.py`: when each host phase of a step starts and returns, and the number of launches.

The Gaudi2 baseline `gaudi2-hpu.json` (`gaudi2.json` on one Gaudi2 card, ASU Sol gaudi002, SDK 1.24.2, shared node;
recorded 16 November 2026 at `a0b0dae`, Slurm job 1651791) is in the data store. Host-side timings vary by about 10%
between processes on the shared node, so A/B in one allocation (`ab.py`) before acting on a 3% difference.

Each case declares a scope, which decides what the timer includes:

| Scope | Measurement |
|---|---|
| `graph` | Inference on a graph prepared before timing. HIP includes host transfers, CUDA uses resident inputs. Both include output allocation. |
| `resident` | CUDA and HIP inference using device inputs and reusable device outputs. Wait for the device before and after each sample. |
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

The other files in [`configs/`](configs/) are matrices for particular kernels, sizes or models.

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

The worker checks for one energy per structure, a three-component
force per atom when requested and a 3 × 3 stress or strain derivative
per structure for `efs`. It checks the shapes of both predictions and
reference data before selecting the fully periodic systems for stress
accuracy. It keeps the raw strain derivatives for repeat checks.

For large cases with `"validate": "repeat"`, the worker requires
finite outputs and an identical repeat. The comparison includes field
names, data types, shapes and bytes, including the signs of zeros. The
worker snapshots outputs outside the measured interval so reusing the
same result buffers cannot hide changes. This checks repeatability only.
Use the full oracle on a smaller case to establish accuracy.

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

The comparison checks that the sample count and median match the report.
Where the worker recorded elapsed nanoseconds, it also checks each sample
against the clock reading divided by the iteration count. A missing sample,
stale median or changed warm-up count makes the comparison `incomparable`.
Use the same harness to regenerate both reports after correcting the cause.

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

`CAND` defaults to the submission directory and `BASE` to `origin/main`. A git ref, also the default `BASE`, needs
`REQS=<pip requirements file>` for its environment. The job takes an exclusive node and pins
one socket. Other variables (all listed in the script header): `CONFIGS`, `ROUNDS` (3 or more), `THRESHOLD`, `ONLY`
and `SKIP` (regular expressions on case names), `MODEL`, `OUT`, `REQUIRE_CONTROLLED=1`, `PREPARE_ONLY=1`.
`BASE=CAND` times one build against itself to measure the node's noise.

`bench/cpu_gate.py` starts a fresh interpreter per build, case and round, alternating the builds `ROUNDS` times. The
accuracy oracle and profile run in round 1 only. It sets `TM_BENCH_ENGINE_ROOT` (the checkout whose revision and
build are recorded) so one harness measures both builds, and `TM_BENCH_VALIDATE=repeat` for later rounds. Output in `OUT`: `base.json` and `cand.json` (suite reports with
every round's median), `compare.json`, `table.txt`/`table.md`, `gate.json` (verdict and flagged cases), `runs.jsonl`
and `environment.txt`. The exit status is 0 only when every case passes.

Within each build the gate checks every worker against round 1. Keep the
fixture, exported program, workload size, thread settings and both CPU
modules fixed. The base module and the one selected for the instruction
set can each change **between** builds. A failed repeat or a change within
one build produces a case error. See `error` in `base.json` or `cand.json`
for the round and cause.

`timing.round_samples_seconds` retains the samples of every round. The
comparison recomputes each round median and checks the median of those
medians. `timing.samples_seconds` still describes one round, the lower
middle round by elapsed time for an even number of rounds. For older
reports with only the round medians, the comparison checks the reported
overall median against them. Regenerate old reports if any round might
have used a different model or binary. The stored median alone cannot
establish which binary ran each round.

| Config | Cases |
|---|---|
| `cpu.json` | the 23 cases above, one of them with 4 threads |
| `cpu-fp32.json` | fp32 twins of the main graph cases |
| `cpu-16t.json` | 16 threads, fp64 and fp32, 64–10648 atoms |
| `cpu-sweep.json` | 1–64 threads at 1000 atoms, fp64 and fp32 |
| `cpu-large.json` | one 97336-atom case, 16 threads, fp32 |
| `cpu-real.json` | 40–10985-atom SrTiO3 cells for a real checkpoint; pass a model with Sr, Ti and O as `MODEL` |

The first five make the default `CONFIGS`. Verdicts per case:

- `pass`: within the threshold, or faster.
- `regression`: more than 3% slower and every candidate round slower than every base round.
- `inconclusive`: more than 3% slower but the rounds overlap; rerun with `ROUNDS=5 ONLY=<case>`. Not a pass.
- `incomparable`: missing, failed or changed, or different provenance.

`noisy` flags a case whose round medians spread by more than the threshold; `uncontrolled` one whose run reported a
pinning or load problem. With `BASE=CAND`, any case beyond the threshold is listed as too noisy to gate on.
`python -m bench.suite compare` applies the same round rule to any two reports with round medians (`--strict` for
the plain median rule).

Linux CPU, CUDA and HIP workers record host conditions in `environment_check`. They check
`OMP_PROC_BIND` and `OMP_PLACES` with several threads, thread counts against the allowed CPUs,
affinity and other CPU activity. Monitor GPU use and clocks separately.
`--require-controlled` fails a run, or makes a comparison incomparable, when that evidence is missing or bad.

To record a baseline, run the gate with `BASE=CAND` on an exclusive node, check `gate.json`, and save `base.json`
with a manifest of the node, job, revision, build hashes and configurations. Compare a later candidate against it
only on the same node type and build settings; otherwise rerun the base in the same job.

## Timing CUDA changes

- Compare builds and environment overrides in separate processes, and reverse the order in a second round.
- Use the same export, frames, skin and requested outputs on both sides. Report the first call, neighbour-list builds
  and warm calls separately.
- Include moving frames as well as a fixed structure. Repeating one structure never pays for list rebuilds.
- Confirm which kernel or schedule ran with `TM_DEBUG=1` in an untimed run. `TM_PROFILE=1` disables CUDA graph replay,
  so keep profiles apart from wall timings.
- Test both sides of any size or density threshold you change, and check energies, forces and stress against fp64 with
  exact radial evaluation.
- Many CUDA tests need a trained export: set `TM_REPEATED_MP0` or `TM_REPEATED_MPA0` to its absolute path.

### Fixed bonds in single-device MD

Use the same checkpoint and device in fresh processes. For example, compare
216 rigid water molecules at 300 K with MACE-MP-0b2 small, a Langevin bath
and 2 fs steps. Run from a checkout with an installed TurboMACE.

```bash
for mode in sweep tensor eager default; do
    extra=(--reference /tmp/water-sweep.npz)
    if [ "$mode" = sweep ]; then extra=(--frame /tmp/water-sweep.npz); fi
    turbomace bench bond-md --model "$MODEL" --device cuda --case water \
        --reps 6 --steps 50 --warmup 5 --repeat 3 --mode "$mode" \
        "${extra[@]}" --output "/tmp/water-$mode.json"
done
```

`sweep` iterates over the bonds and `tensor` solves each molecule with tensor
operations. `eager` and `default` solve them in one native loop on the CPU or
one kernel on CUDA, where `default` also replays the integrator halves. A run
without the expected replay fails. A reference
must match the checkpoint digest, precision, step count and system. Start
with a few steps for close comparisons. A long trajectory can diverge from
roundoff. Check the bond residual, stress, energy and all final atom fields.

For the single-device controls of #514, use MACE-OMAT-0 medium,
`--precision fp32 --reps 10` (2,985 atoms) or `--reps 22` (31,929 atoms).
Choose `--case solute` to constrain the six acetamide bonds or
`--case solution` to hold the water rigid as well. Both use Bussi at 300 K
and 1 fs. Use separate reference files for each case.

Each timed run includes setup, graph capture, integration and final readout.
Compare median wall time and atom-steps/s. Process peak RSS and peak PyTorch
allocation include warmup. The engine buffer total excludes the CUDA context
and spline tables. The driver sync counter omits scalar reads inside the
sweeps and tensor solves. Use a profiler to count all synchronizations.

## Comparisons with other MACE implementations

### Warm CUDA calls against a matching Symmetrix export

Use the same checkpoint, atomic numbers and 1,024 spline points for each competitor export. Use distinct
environments for Symmetrix and XL. The default competitor is `experimental` (0.3.1).
XL uses ASE with fp32 or fp64. `xl` leaves pipeline selection to the calculator,
and `xl-staged` requires its staged pipeline. Unsupported modes fail.
For displaced SrTiO₃ use `--case sto5000` or `--case sto40000`.

```sh
python -m bench.compare_native --tmace omat0.tmace --json omat0-sto.json \
    --case sto5000 --precision fp32 --mode ase --competitor xl-staged \
    --oracle omat0.model --max-diff 5e-5 1e-3 1e-4 --output bench/results/sto.json
```

The optional `--oracle` checks both engines against a trusted float64
mace-torch checkpoint before timing and requires three limits. The example
uses screening limits. The oracle runs on CUDA and can need much more
memory than inference. Its allocations contribute to the process peak RSS.

To reproduce one [A100 comparison](baselines/a100-native-2026-12-15.md), supply the same weights and
species in both export formats and an external NPZ of ASE constructor arrays (`numbers`, `positions`,
`cell`, `pbc`). Use a finite-volume cell and Symmetrix 0.3.1. No conversion or download is performed.

```sh
python -m bench.compare_native --tmace mpa0.tmace --json mpa0-si.json --fixture si4.npz \
    --precision mixed --output bench/results/native.json
```

To recreate the five [archived structures](baselines/a100-fixtures-b200-2026-12-15.md)
without an NPZ, replace `--fixture si4.npz` with `--case si512`. Other choices are
`si64`, `si4096`, `si32768` and `bto20480`. Match the JSON export to the species.
The JSON result includes the initial geometry SHA-256 over positions, atomic numbers
and cell, following the A100 archive convention. Periodicity is checked separately in tests.

For the B200 replay, use `--burn 0.6 --rounds 3` and run twice in fresh processes,
once with `--first tm` (the default) and once with `--first sym`. This reverses
the initial warm-up and timing order. Write each result to a distinct file.

Use `fp32`, `fp64` or `mixed` (Symmetrix `float32-mixed`). Native calls update a resident TurboMACE
graph with a 0.012 Å skin and use the public `MACEFoundation` evaluator with its default settings.
Use `--mode ase` separately for both calculators. Three preflight frames start at the fixture geometry
and check finite outputs and changing forces. `max_diff` gives maximum energy, force and stress
differences in eV/atom, eV/Å and eV/Å³. Set `--max-diff E F S` to reject discrepancies above those
limits. Agreement between engines is separate from validation against exact radials.

Both engines use the same seed-zero ±0.003 Å coordinate offsets, 0.45 s of initial calls and
30 warm-ups per round. Each round times 100 synchronous calls below 2,000 atoms and 32 otherwise.
Order alternates across five rounds through 4,096 atoms and three above (`--rounds` overrides).
`ratio` divides the TurboMACE median of round medians by the Symmetrix value. The JSON file adds
individual timings in µs. Peak RSS and the device memory snapshot cover both models in one process.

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

## CUDA crystals and local updates

Run `python -m bench.crystal_updates --model /path/to/mpa0.tmace --precision fp64`
on CUDA to measure local and full graph preparation, warm evaluations and
maximum discrepancies. Compare the single, clustered, scattered and
rattled cases separately. See the [B200 results](baselines/b200-reuse-877.md).

Use `python -m bench.crystal_auto --model /path/to/mpa0.tmace --cases strain direct moving basis relax`
on SM100 to compare automatic repeating-cell evaluation with the full
path, including a basis-constrained BFGS relaxation. The force tolerance
for that relaxation is 1e-4 eV/Å. The benchmark rebuilds the full graph
to check the final residual. See [the results](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-auto-877.md).

Run `python -m bench.crystal_strain --model /path/to/mpa0.tmace --precision fp64`
for homogeneous scans on two silicon sizes and BaTiO₃. Pass matching
`--sym-si` and `--sym-bto` JSON exports for the optional public Symmetrix
comparison. The `full` and `compact` arms have prepared graphs. The
`rebuild` and `symmetrix` arms take the changed cell and coordinates.

`bench/local_update_breakeven.py` compares `prepare_local_updates`
with a resident full graph of the same reach for different mobile-site
distributions, and reports the break-even call count; see
[local-update break-even](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-local-breakeven-1025.md).

`bench/crystal_admission.py` records which crystals and workflow frames
the exact SM100 crystal path (`TM_CRYSTAL_AUTO`) accepts, whether the
ASE calculator reaches it, and the warm-call cost of a rejection. See
[crystal admission](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-crystal-admission-1024.md). Its
`--study sequence` times verification over long sequences of internal
and homogeneous motion and motif changes; see
[crystal sequences](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-crystal-sequences-1025.md).

## CUDA MD and neighbour lists

For the minimum-stretch rebuild check (#960), build the standalone
kernel with the command in [skin_stretch.py](skin_stretch.py) and run
`python -m bench.skin_stretch --model mp0_medium.tmace --rounds 6`.
Use the architecture of the allocated GPU. The benchmark checks fresh
image tuples, energy, forces, strain and speculative rollback before
timing the three rules in every order. Keep the imposed motion cases
separate from ordinary MD and relaxation. For the packaged detector, run
`python -m bench.skin_stretch_driver --model mp0_medium.tmace --rounds 12`.
It alternates the default and `TM_MD_STRETCH=0` on the same build, reports
wall time, atom-steps/s and peak PyTorch allocation and audits final
outputs separately. Only the standalone comparison requires nvcc.

Pass `--adaptive` to switch after two nearby rollbacks in a changing
cell or two nearby rebuilds when fixed-cell motion retains the system
momentum. The `drift` case gives the two NVE crystals different boosts
at startup. Timings include graph capture, switching and fallback costs.
Use `--count-replays` for a separate untimed count of PyTorch CUDA graph
replays, including those inside the relaxation optimiser.

Review [the A100 and B200 measurements](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/skin-stretch-960.md)
before enabling a new rule.
`--batch N --reps 3,3,3` runs larger batches, `compress` and `anneal`
are variable-cell runs without imposed motion, and `--widen` lifts the
8-system and 2,048-atom watch limits for measurement only; see
[larger batches](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-stretch-batches-1025.md).

`bench/first_md.py` times the first native NVE trajectory in fresh
processes for two model instances in turn, with the kernel cache warm on
the home filesystem, warm on local disk, empty, or empty with the CUDA
driver cache disabled; see [first MD](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-first-md-1025.md).

`bench/auto_list_displacement.py` compares the automatic `compute(atoms)`
neighbour list with `skin=0` under larger random-walk and jitter steps; see
[larger displacements](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-auto-list-displacement-1025.md).

### Fixed-cell MD scheduling on SM100

The default `turbomace bench md-schedule` comparison opens the eligibility
checks for [other thermostats and timesteps](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-md-schedule-1025.md),
including NVE, against tuning disabled. The usual precision and packed-row
rules still apply. In particular `forced` cannot establish that a small
fp32 alloy ran with a 0.64 Å skin.

For the [MPA-0 timing outliers](https://github.com/SMTG-Bham/TurboMACE/issues/1025#issuecomment-7886185076),
use an idle B200 with the same trusted MPA-0 program for all runs.

```bash
alloy=(python -m bench.md_schedule "$MPA" --precision fp32 --systems hea500
       --thermostats langevin bussi --timesteps 1 --rounds 3)
"${alloy[@]}" --arms default narrow --output current.json
"${alloy[@]}" --arms wide-control narrow --output widths.json
"${alloy[@]}" --arms control default --output schedule.json
"${alloy[@]}" --arms default narrow --log-stress --output stress.json
```

* `default` uses the shipped policy. For CrMnFeCoNi at 700 K the automatic
  tuning choice of 1 Å in fp32 can become 2 Å after the packed-row minimum.
* `narrow` requests 0.64 Å with sparse virials. `wide-control` fixes 1 Å with
  tuning disabled. Both require 1 fs Langevin or Bussi. They isolate the
  earlier choices on today's build. They do not reproduce a historical binary.
* `control` disables tuning and keeps automatic skin selection. Compare it
  with `default` to check scheduling when both widths agree.

Each round runs ABBA with one warmed driver per arm. Keep every sample,
including outliers. Compare both adjacent pairs and repeat with reversed
`--arms` to swap the initial order. `saved` is one minus the ratio of
the second median time per step to the first. Inspect `tuned_skin` (null
when disabled), effective `skin`, rebuilds, replays and the maximum energy,
stress, position and velocity differences across all pairs. Keep runs
with stress logging separate. Failed trajectories, unmatched logs and
identical schedules cannot produce a new comparison.

## Specialised benchmarks

**Path-integral MD.** `bench.pimd` times `turbomace.pimd` on water boxes with P beads against classical MD on P
replicas, and reports host syncs, per-stage times and three memory figures (engine buffers, Torch allocator,
device-wide change). `--plumed` adds a restraint per walker; `--neighbor-list centroid` shares centroid candidates
between beads (compare full-step time before enabling it); the `contraction` subcommand compares D3 on all beads,
on fewer beads and at the centroid, and `--cases 4/8` evaluates it on 4 beads at every eighth step.

For timestep studies, compare static averages at the same physical times.
The same options are available through `turbomace bench pimd-water`.

```bash
python -m bench.pimd water --model model.tmace --device cuda --beads 32 \
    --walkers 4 --duration-fs 6000 --discard-fs 1200 --output water-pile.json
python -m bench.pimd water --model model.tmace --device cuda \
    --precision fp32 --walkers 8 --duration-fs 3000 --discard-fs 1000 --sample-fs 20 \
    --piglet-xml water-6beads.xml water-8beads.xml water-12beads.xml \
    --output water-piglet.json
```

Supplying `--inner-model small.tmace` runs the full-ring interval comparison
at 0.5 fs. Add `--intervals 1 4 --beads 32 --eco-beads 16` and the PIGLET XML
files for a matched ordinary, Eco and PIGLET study. Use a separate output.
The [guide](../docs/guide/piglet.md#delay-a-correction-on-every-bead)
explains the harmonic check, the two references and the paired observations.

For the PIGLET settings of [#135](https://github.com/SMTG-Bham/TurboMACE/issues/135)
use a licensed MACE-OFF23 small export and the corresponding GLE4MD fits.
The generated box and per-bead-count seeds follow `examples/pimd/eco_water.py`.
The first retained frame is at the discard time or the first sample,
whichever is later. Step zero is always excluded.

The default starting box contains 32 waters at 300 K. Supply
`--structure` to read a prepared periodic box, including a triclinic one.
For smaller devices reduce `--walker-batch` or set `--max-atoms` to bound
the number of atoms per force microbatch. For a quick workflow check
use `--synthetic` in place of the model and add `--device cpu --molecules 4
--box-equilibration 4 --beads 4 --duration-fs 12 --discard-fs 0
--sample-fs 6 --motion-steps 4` to the first command, with a new output file.

The JSON stores the initial box and each finished case. Repeat the
command to run missing cases. A generated box is reused without another
equilibration. With `--structure`, keep the original file. The benchmark
checks its digest and rereads it on each start to preserve ASE constraints,
fields and per-atom inputs. It checks the reordered positions, cell and
masses against the report before continuing. If an older run resumed
with these inputs, repeat it in a new file because some cases may have
lost the inputs ([#1201](https://github.com/SMTG-Bham/TurboMACE/issues/1201)).
PIGLET still requires an unconstrained system.

After an interruption the unfinished case starts over. Keep the software,
hardware and settings fixed. Use a new file for a different comparison.
Time grids must include the discard and end times. PILE needs a multiple
of 6 fs between samples so all six timesteps land on each observation.

Each group contains per-walker energy estimates, 50-bin intermolecular
RDFs and paired differences from the group's reference. Errors are
standard errors across walker differences, with `null` for one walker.
The reported speedup compares wall times for the same simulated duration.
It excludes warmup, RDF analysis and the separate motion probe.
`process_peak_rss_bytes` covers the process so far. The Torch peak and
planned engine bytes describe separate device allocations.

To isolate the outer interval, hold the D3 contraction at four beads.
Use the same four-bead reference for the saved report and the summary.
With the MACE-OFF23 small export, the command below uses the water box,
timestep and trajectory lengths of [#137](https://github.com/SMTG-Bham/TurboMACE/issues/137).

```bash
python -m bench.pimd contraction --model model.tmace --device cuda --steps 8000 --walkers 8 \
    --reference 4 --cases 4 4/2 4/4 4/8 --output water-intervals.json --resume
python -m bench.pimd contraction --summarize water-intervals.json --reference 4
```

With `--resume`, repeat the same command after an interruption. The first
run saves the equilibrated box and replaces the JSON after each completed
case. An interrupted case starts from the saved box. Completed cases keep
their original timings and per-walker results. Keep the model, settings,
device, software and load fixed when combining timings. A mismatched or
edited report stops the run. Use a fresh output file for a new study.

Without `--resume`, the command runs all cases again. Older reports can
still be read with `--summarize`. They lack the starting box needed to
resume. The separate `--fixed-paths` screen has no case checkpoints.

All cases use the same log and trajectory strides. The total step count
must be divisible by every requested interval. The report includes
paired walker differences in the two energy estimates and each RDF bin.
Use `--molecules` for smaller workflow checks.

For a paired OBABO comparison, use the same water model on an idle
device. Measure a large periodic box and many independent small ones
in separate processes. Both examples use 6,144 bead atoms.

```bash
turbomace bench pimd --schedule --model water.tmace --device cuda --molecules 64 --walkers 1 --beads 32 --output large-box.json
turbomace bench pimd --schedule --model water.tmace --device cuda --molecules 1 --walkers 64 --beads 32 --output many-boxes.json
```

Each round (`--rounds`) runs all six orders of the three schedules after
warm-up. The schedules use bead coordinates, persistent modes and
persistent modes with joined local PILE steps. Compare `median_ms_per_step`,
the median absolute deviation, bead-atom steps/s and the changes in each
block. For `joined_vs_modes`, for example, each change is the joined
time divided by the modes time minus one. A negative value means that
the joined update ran faster. If the sign varies between blocks, repeat
on an idle device. The timings include initialisation and graph recording. Each
arm has a separate synchronised profile. Check `stage_ms_per_step.propagation`
and the half-step capture and replay counts. Repeat with `TM_PIMD_GRAPH=0`
for a direct control or `--log-interval 1` to observe every step. Keep
`TM_PROFILE` off. Torch allocation peaks are per run, the engine reports
its retained workspaces, and peak RSS covers the process.

All runs start with the same seed. The report checks each walker, final
states and log cadence and records the differences between repeats.
Investigate changed fingerprints before interpreting the times. Only
the first two schedules share noise. The joined updates use a different
sequence with the same distribution. These short timings and repeated
seeds cannot establish convergence of a physical observable.

For equal work across batches, compare `--beads 32 --walkers 1 --molecules 64`
with `--beads 32 --walkers 64 --molecules 1`. The latter uses independent
small periodic boxes. Repeat each first with `--mode-state`, then with both
`--mode-state --combine-thermostat`. Use `ms_per_step` for end-to-end timing.
The separate diagnostics run synchronizes stages and reports the integrator
under `stage_ms_per_step.propagation`. Compare output cadences with `--log-interval`.
The product check counts differing fp64 elements against the current loop
and each walker alone, in both transform directions. It needs no model.

```bash
turbomace bench pimd --products --device cpu --output bench/results/pimd-products-cpu.json
python -m bench.pimd products --device cuda --output bench/results/pimd-products-cuda.json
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

`pimd_multi_gpu` compares one device with a `MultiGPU` pool. Use
`--split-beads` for one shared ring of 32 beads (64, 128 and 256 water
molecules by default). Keep that flag and add `--walkers 4 --exchange-interval 10`
to share one temperature ladder. Without bead sharing the whole ladder
would stay on one GPU. The interval must allow at least one exchange round.

The report includes model and structure hashes, device order, the scheduled
work for each device and each repeat's elapsed time. The first single-device
run serves as a check for the other single-device runs. All pooled runs are
compared with the fastest single-device run. The case shows the worst pooled
errors in final bead positions and momenta, sampled potential and centroid-virial
kinetic energy, and the relative difference of each walker's mean kinetic energy.
`max_bead_momentum_error` uses the units of `PIMDResult.bead_momenta`.
Each repeat must contain every walker, a complete final state and the requested
log rows, including the last step when it falls between samples. Check the
exchange counts and per-repeat errors before interpreting the best times.
Efficiency and GPU-hours charge all requested devices, including idle ones.
The first device reuses its model after releasing the single-device workspace.
Torch peaks and the engine's buffer snapshots are separate measurements.

`pimd_ipi` compares i-PI with `turbomace-ipi` clients against native `turbomace.pimd`; `--target-sem-mev 1` projects
the wall time to a 1 meV/atom standard error. `pimd_dispersion` gives the share of a step spent in D3 or D4. The
studies (`qtb-anharmonic`, `pimd-adiabatic`, `conditional-force`, `mean-force-variance`, `gle-harmonic`) are described in the
[PIMD](https://turbomace.readthedocs.io/en/latest/guide/pimd.html),
[quantum thermal bath](https://turbomace.readthedocs.io/en/latest/guide/quantum-thermal-bath.html) and
[centroid potential](https://turbomace.readthedocs.io/en/latest/guide/pimd-coarse-graining.html) guides.

**Batching the i-PI requests.** Start with a local comparison and a trusted
water model. Set `TM_IPI` to the i-PI executable and `TM_PIMD_MODEL` to the
exported `.tmace` file. The live tests compare the potential and centroid-virial
kinetic energy logs of one socket and four batched sockets at matching seeds.

```bash
python -m pytest -q tests/bench/test_ipi_batch.py
turbomace bench pimd-ipi --model "$TM_PIMD_MODEL" --system box --molecules 8 \
    --beads 5 --clients cpu:4 --batch-wait-ms 5 --walkers 1 --steps 17 --pimd-steps 17 \
    --target-sem-mev 1 --sample-interval 3 --output bench/results/ipi-check.json
```

With `--batch-wait-ms`, one benchmark process with an ASE client per
socket shares one model per device. It submits a full batch when all
sockets have requests or flushes a partial batch after the specified
wait from the oldest request. Zero collects only work already queued.
The server can schedule fewer requests than there are sockets. Use at
most one socket per bead. Without the flag each client has its own process.

Use `--cuda-devices` to run both drivers on the same ordered set of GPUs.
The native sampler shares bead forces across the pool. Start with a single
device and repeat with two. Choose socket counts at least as large as the
device count. Measure several wait times on the same host.

```bash
turbomace bench pimd-ipi --model "$TM_PIMD_MODEL" --precision fp32 \
    --system box --molecules 64 --beads 32 --steps 400 --pimd-steps 400 \
    --batch-wait-ms 2 --clients cuda:8 cuda:32 --cuda-devices cuda:0 cuda:1 \
    --walkers 1 --repeat 3 --target-sem-mev 1 --discard-steps 100 \
    --output bench/results/ipi-pair.json
```

* Check `requests`, `computed_beads`, `cached_requests` and the histogram
  `batch_sizes`. ASE can reuse an unchanged geometry. A partially filled
  batch uses at most one GPU per structure. The summary excludes a socket
  case from rate comparisons if every batch is smaller than the pool.
* The service rate for a batched client covers the first request through
  the final reply after warming up the model. The native rate covers the
  fastest repeat. Use `wall_s`, `wall_ms_per_step`, `bead_atom_steps_per_s`
  and `gpu_hours` for costs including setup. These include server and
  worker startup for i-PI or one model load, warm-up and the fastest
  repeat for native PIMD. GPU-hours charge every requested GPU.
* `process_peak_rss_bytes` is the peak for the batched worker or native
  sampler process. Engine buffers and the native PyTorch allocator are
  reported separately. Use a device monitor for total GPU memory.
* `precision.projected_gpu_hours` extrapolates production at the measured
  variance and sampling efficiency, adding setup and discard once. The
  timing and statistics come from the same run. For native timings, the
  zero-based `selected_repeat` points to that entry in `walls_s` and
  `precision_by_repeat`. These timing repeats reuse noise streams.
  Only regular samples enter the estimate. With 17 steps and interval 3,
  native PIMD must also log step 17, but both estimates use steps 3 through
  15 after discarding step zero. The starting boxes and short examples
  above are throughput controls. Use equilibrated runs
  and check convergence before budgeting a production estimate.

**Polar models.** `bench.polar` times a MACE-POLAR checkpoint against mace-torch through ASE on NaCl cells and water
clusters. mace-torch needs `mace-torch==0.3.17` and `graph_longrange==0.4.4` (install them with `--no-deps --target
.conda/oracle` and set `PYTHONPATH=$PWD/.conda/oracle`). Use `--repeat 20` or more so mace-torch's warm-up is
excluded, and `--no-mace` to A/B an engine change.

```bash
python -m bench.polar --model ~/.cache/mace/MACE-POLAR-1-S.model --device cuda --precision fp32 \
    --sizes 2 4 6 --clusters 64 --repeat 20 --output bench/results/polar-cuda-fp32.json
```

For a numerical stress test, compare fp32 with the float64 PyTorch reference executor on the 25 compressed
periodic H/O cells in [#1119](https://github.com/SMTG-Bham/TurboMACE/issues/1119). Use an exported
`.tmace` model with H and O. Each structure runs alone. The command reports every failure in the JSON
file and exits with status 1 if any frame exceeds the scaled energy, force or stress limit. The model
checksum identifies the export. Use `--radial spline` for a separate spline check.
Add `--require-table bspline` or `--require-table cubic` to check the actual format of
every operator after each frame. This option leaves the engine choice alone. For example,
to compare the CPU default with the old tables, repeat the run with `TM_BSPLINE=0`
and require cubic. A fallback fails the check even if every error is below its limit.
The report lists the failed frames and keeps the first mismatching memory report.
Use `--nearby` to include 12 more displacements, or `--holdout` for an independent set of 64.
The [CPU table comparison](baselines/polar-tables-2026-12-30.md) gives coefficient sizes
and failures for both precisions on the S, M and L exports across all 101 cells.
Use [`--split-stress`](baselines/polar-channels-2026-12-30.md) on CPU with the default
fp32 and exact settings to compare the separate energy terms and audit their fp64 sum.
The [operator precision study](baselines/polar-stages-2027-01-02.md) checks which
updates and preceding features need fp64 on those cells and 64 fresh displacements.
The [two-rank CPU check](baselines/polar-domains-2027-01-02.md) counts reductions
in both directions of each charge update and checks all eight output fields.
The [weight precision comparison](baselines/polar-storage-2026-12-29.md) tests reduced storage with
fp64 arithmetic and gives the model checksums and commands.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m bench.polar_precision --model polar-L.tmace \
    --output polar-precision.json
```

**Dispersion.** `bench.bench_dispersion` times MACE alone, host composition and resident composition of MACE plus
D3/D4 on a CUDA build with dispersion (synthetic fp32 MACE, PBE, energy, forces and strain; `--atm` adds the
three-body term). `bench.dispersion_cpu` times the host D3/D4 contexts alone on SrTiO3 cells; run one process per
setting of `TM_ATM_SIMD`, `TM_C6_CACHE_MB`, `TM_D3_IMAGES` or `TM_EEQ_MINRES` to A/B the host paths. The scalar three-body loop
takes minutes per call at 2560 atoms on one thread, so cap `--repeat` there.

```bash
python -m bench.bench_dispersion --models d3 d4 --repeats 3 4 --samples 15 --output bench/results/dispersion-pair.json
OMP_NUM_THREADS=16 python -m bench.dispersion_cpu --sizes 2 4 8 --cases d3 d3_atm d4_noatm d4 --repeat 3
```

Run `torchrun --standalone --nproc-per-node=4 -m bench.domain_staggered mp0_medium.tmace`
on four CUDA GPUs to compare shared and staggered cuts for uniform Si, diagonal
density variation and a cavity. The script verifies energy, forces and stress,
then reports setup, slowest-rank time, throughput and peak Torch allocation.
Add `--auto --steps 256` to compare the automatic selector with shared cuts,
including complete fp64 NVE trajectories.

**Domain decomposition.** `turbomace bench domain REPS STEPS` times MD of one structure over the ranks, one engine
memory mode per series (`--mode untiled|tiled|tiled-keep|offload`, `--grid PxxPyxPz`). `--capacity` searches the
largest system per mode and `--check RECORDS --require 1,3,6,9` requires the same energy on every GPU count. Every
rank runs the command, one per GPU; rank 0 prints a `DD {json}` line that `collect.py` turns into records:

```bash
MASTER_ADDR=$(hostname) MASTER_PORT=29500 srun -n 3 --gres=gpu:3 turbomace bench domain 41 60 --model omat.tmace
```

The first 10 steps are warm-up. Request at least 20 steps. The steady-state
time is the largest rank interval from step 10 to the last complete log
step, including neighbour rebuilds. Use `--backend gloo` to compare
host-staged transfers against the default NCCL. Keep profiling and timing
in separate jobs. The report records the largest rank RSS and PyTorch
allocator peak separately from the device-wide memory in use at the end.
The device snapshot includes other processes and driver allocations.

For a profile, choose a multiple of ten steps and a unique tag. Use one
task per GPU. Rank zero writes one `DDPROF` record per rank after the timed
interval, with the last graph's owned atoms, ghosts and edge counts.
Run the following on one eight-GPU node, with `OMAT_TMACE` set to the export.

```bash
MASTER_ADDR=$(hostname) MASTER_PORT=29501 srun -n 8 --gres=gpu:8 turbomace bench domain 29 110 \
    --prof --model "$OMAT_TMACE" --tag strong15-profile >strong15-profile.log
turbomace bench domain --rank-summary strong15-profile.log --gpus 8 \
    --tag strong15-profile --output profile.json
```

The summary checks for exactly one profile of each rank. With an archive
from `bench.domain.collect` use the same command on the `.jsonl` file.
`halo_wait` includes a synchronising collective, `halo_xfer` measures the
transfer callback. Both occur inside `compute`. Avoid adding nested times
or maxima from different ranks. The [profile checks](baselines/domain-scaling-2026-12.md#check-profile-coverage)
show how to compare these counters.

Use CUDA events to measure the gap that remains during overlap. Leave
`--prof` off so that the profiling barriers do not interrupt it.

```bash
TM_HALO_TIME=1 MASTER_ADDR=$(hostname) MASTER_PORT=29502 srun -n 8 --gres=gpu:8 \
    turbomace bench domain 29 110 --model "$OMAT_TMACE" --tag strong15-events >strong15-events.log
turbomace bench domain --rank-summary strong15-events.log --events --gpus 8 \
    --tag strong15-events --output events.json
```

With a collected archive, `--job` selects one launch when tags repeat across jobs.
Use `gap_ms` for the exposed forward and reverse time on the same rank.
The callback can overlap device work. The
[Sulis comparison](baselines/domain-scaling-2026-12.md#exposed-halo-time)
shows how the remaining wait changes with the number of nodes. For throughput,
repeat with both event collection and profiling off.

Collect the job logs and check strong scaling for a fixed cell with
matching labels on each rank count. Quote the tag pattern to keep the
shell from expanding it.

```bash
python -m bench.domain.collect records.jsonl logs/*.log
turbomace bench domain --scaling records.jsonl --tag 'strong170-rep[12]' \
    --gpus 1,2,4,8 --target 90 --output strong.json
```

Use `--weak-atoms 1000000` to request a fixed load per GPU. Choose the
cubic repeat immediately below or above the ideal side at each count.
The report checks the energy at every log step against the reference
of the same size, including repeats. It requires two runs per count by
default. Use `--repeats 1` for exploratory runs. A single weak-scaling
run at a given cell size has no energy comparison. `--target` checks the
efficiency at the largest requested GPU count, in percent. A missed
target still writes the table and returns a failure status.
For the archived results and exact selection commands, see
[domain scaling](baselines/domain-scaling-2026-12.md).

**Device memory (CUDA).** `python -m bench.memory_breakdown model.tmace --sizes 6 12 20 --precision fp32 fp64
--output mem.json` prints the engine's device memory per atom by category for rattled SrTiO3 cells.

**HIP.** Record the exact build, run the hardware validation, then time and compare in the suite's format:

```bash
python build_tools/record_build.py --build-dir build/hip
python scripts/hip/validate.py
python -m bench.hip --output bench/results/hip-baseline.json
python -m bench.hip --output bench/results/hip-candidate.json   # after rebuilding with the same toolchain
python -m bench.suite compare bench/results/hip-baseline.json bench/results/hip-candidate.json
```

The default matrix has eight graph cases (fp64/fp32, spline/exact, two sizes), 35 steady-state calls each;
`--scopes graph resident e2e ase`, `--variants`, `--repeats` and `--model` change it. The HIP host scopes include
input staging and readback. A report must carry the HIP build, runtime and device provenance and the native owned-device
and host-RSS peaks to be comparable; the owned-device peak excludes hipBLAS workspace and runtime allocations, so it
is not a complete device-memory peak. `scripts/hip/bench_displacements.py` times serial and batched Vibrations and
Phonons. For a trained checkpoint, use the [foundation qualification and CPU control](../docs/guide/hip.md#check-a-trained-short-range-checkpoint).
Run `scripts/hip/qualify_foundation.py --help` for options to repeat the fp64 spline sweep and retain complete outputs.
For opt-in runtime compilation and
graph replay, keep a generic reference and require positive dispatch counters; see
[runtime preparation](https://turbomace.readthedocs.io/en/latest/guide/hip-runtime-preparation.html).

For a matched comparison, use the same exported program, source revision,
driver settings appropriate to each device and the same cases. Run the
following commands on the respective hosts. The HIP `resident` and `torchsim` scopes require
a compatible ROCm PyTorch build. The latter selects `TM_HIP_TORCHSIM=1`
in the HIP worker and requires matching torch-sim versions to pair reports.
Use `--batch 8` to time eight independent systems per call. For the
torch-sim scope, `--no-cache` forces neighbour reconstruction every call. The host scopes still work with CPU PyTorch.

```bash
python -m bench.hip --device hip:0 --scopes resident e2e ase --model model.tmace --output bench/results/amd.json
python -m bench.hip --device cuda:0 --scopes resident e2e ase --model model.tmace --output bench/results/nvidia.json
```

Copy the two reports to one host. With a clean checkout at the same
revision on both hosts, pair measurements by configuration, fixture, model
and validation settings. Record each build with `build_tools/record_build.py`
before measuring. The exported model can have a different local path when
its file and loaded program hashes match.

```bash
python -m bench.suite pair bench/results/amd.json bench/results/nvidia.json --output bench/results/pair.json
```

Each pair retains the runtime and device records, accuracy errors, first-call
and warm samples, atom throughput, memory boundaries and environment checks.
The time ratios divide HIP seconds by CUDA seconds, so values above one mean
a longer HIP call. A missing oracle, failed case or mismatched manifest
prevents pairing. Inspect `controlled` and the raw samples before drawing
conclusions. Host load checks cannot establish exclusive GPU access.

Each resident worker uploads the graph and allocates reusable float64 E/F/virial outputs
once before the cold call, including for an fp32 engine. Its sample times exclude
the initial upload and the subsequent accuracy readback. The report records Torch
peaks during the timed region separately from device-wide snapshots and HIP native
capacity. Do not sum these measurements. Use the same-device comparison gate for
regressions only. Cross-device results describe a specific pair of systems.

To measure device graph construction, compare fresh processes on one AMD GPU.
Select `--no-cache` to rebuild for every timed call and leave
`TM_HIP_DEVICE_GRAPH_CHECK` unset. For example, with ROCm PyTorch run

```bash
python -m bench.hip --scopes resident --no-cache --graph-builder host --repeats 1 2 4 --output bench/results/host-build.json
python -m bench.hip --scopes resident --no-cache --graph-builder device --repeats 1 2 4 --output bench/results/device-build.json
python -m bench.suite compare bench/results/host-build.json bench/results/device-build.json --compare-hip-builder
```

Use `--scopes graph` on both sides for the host-array path. Timings include
inference. The comparison requires the same HIP binary, bitwise repeats,
passing numerical checks and an exact count of the requested builds during
timing. Inspect `memory.hip_engine_memory_report` for retained scratch and the
largest hipCUB sort and scan requests. Use several repeats and representative
trained models before choosing a crossover. Keep qualification and timing in
separate processes.

For the experimental HIP replay A/B, keep the binary, device, input and
sender settings fixed. Use a fresh process per mode with `TM_GRAPH` unset.

```bash
python -m bench.hip --scopes resident --replay staged --output bench/results/staged.json
python -m bench.hip --scopes resident --replay direct --output bench/results/direct.json
python -m bench.suite compare bench/results/staged.json bench/results/direct.json --compare-hip-replay
```

Both modes opt in to experimental graphs. The worker brackets the timed
samples with native counters. Any eager execution, recapture or fallback
during timing fails the run. `memory.hip_timed_replay` records the number
of staged or direct replays and bytes staged or avoided, excluding setup,
warmup and validation. The comparison checks that these byte counts match
and that both accuracy runs repeat bitwise. Synchronization at the sample
boundaries is identical. The counters measure logical copy volume and do
not estimate device bandwidth or time saved.

Add `--event-calls 3` to collect HIP event timings after each successful case.
The runner launches a fresh worker for the same program, graph and HIP binary
with `TM_PROFILE=1`. It discards setup, the cold call and warmup calls. The
`hip_event_profile.samples` list stores milliseconds for each call, including
the number of engine evaluations. The `parts_ms` entries are already inside
`ops_ms`. Keep host phases and nested parts separate. Timings in the main
samples and the memory peaks always come from the unprofiled worker.

The event worker records `hip_event_profile.linear_shapes` for dense
and element-dependent linear maps. Counts cover the profiled calls only.
Each GEMM entry gives the row-major dimensions, leading dimensions,
transposes and whether the output accumulates into an existing block.
Bias launches have separate entries. Empty species ranges make no calls.
The profile fails if it would omit a shape after 512 distinct entries.
These are host submissions. A single hipBLAS call can launch multiple
kernels. Library workspace is outside the engine buffer totals. Compare
device-wide use and allocator peaks separately on a dedicated device.

For the [HIP exact radial study](https://github.com/SMTG-Bham/TurboMACE/issues/248),
estimate logical graph weight and derivative bytes on CPU first. On a
dedicated AMD device, start with the smaller repeats. Record the build
with the suite's build-provenance tools. Use a trained export without
additional graph inputs and repeat the study on relevant heads and
attention models.

```bash
python -m bench.hip_radial --estimate model.tmace --repeats 1 2 4 8 --output sizes.json
python -m bench.hip --model model.tmace --radials exact spline --scopes graph \
    --repeats 1 2 4 --event-calls 5 --output paired.json
python -m bench.hip_radial paired.json --output radial.json
```

The summary requires both paths, complete oracle checks, matching fixtures,
device and HIP binary, and the same profiled and timed graph layout for
each case. Each exact run retains full-graph buffers even when receivers
are tiled. The per-call median wall times and peaks come from the original
workers. The event workers separately time the final hipBLAS products
writing the weights (`radial Wm`) and derivatives (`radial dWm`). Groups
requiring an intermediate output use `radial staged final`, including
activation and scatter. `final_total` takes the median after summing the
parts within each call. These nested times are already included in their
parent operations. The event clock rounds to 0.001 ms.

Compare the weight and derivative capacities with the total owned device
peak and inspect the full event profile for other dominant work. Check
the GPU's idle state independently. A time ratio here compares exact and
cubic evaluation. Testing final-layer fusion would require a separate
comparison against the exact control.

### Check GPU activity around HIP timings

On Linux, add `--require-idle-samples` to `python -m bench.hip` to check
the physical device behind the selected HIP ordinal. This resolves the
PCI address with `hipDeviceGetPCIBusId` and reads `gpu_busy_percent` from
`/sys/bus/pci/devices/<address>/` on an AMD device. For example, run one
graph case and a separate event profile with host checks enabled.

```bash
python -m bench.hip --device hip:0 --scopes graph --repeats 2 \
    --precisions fp64 --radials exact --variants residual \
    --require-controlled --require-idle-samples --event-calls 3 \
    --output bench/results/checked-hip.json
```

The worker waits 250 ms before each of four observations on each side of
the benchmark, outside the setup and timing measurements. The separate
event worker gets its own checks. A nonzero value before the run prevents
that worker from starting the measurement. Any nonzero value afterwards
fails the case. A missing mapping or unreadable counter also fails the
check. Each successful worker records both lists in `hip_idle_samples`.
When comparing HIP reports use the flag on both runs and the same PCI
address. Existing reports without the flag have no device activity check.

These snapshots can miss work between samples. Verify the node, GPU
identity, exclusive allocation and competing processes separately. The
PCI address alone cannot identify a physical card across hosts. The
`controlled` field and `--require-controlled` cover host conditions only.

For a sender-only comparison on one idle GPU use the same binary and fixtures.

```bash
python -m bench.hip --sender block --output bench/results/block.json
python -m bench.hip --sender wave --output bench/results/wave.json
python -m bench.hip --sender wave --sender-chunk-rows 7 --output bench/results/chunks.json
python -m bench.suite compare bench/results/block.json bench/results/wave.json --compare-hip-sender
python -m bench.suite compare bench/results/wave.json bench/results/chunks.json --compare-hip-sender
```

The ordinary comparator rejects changed settings. `--compare-hip-sender`
allows the two sender settings to differ and requires identical HIP binaries and
bitwise repeats for each policy. Results include the two sender-list footprints
and owned allocation peaks. A prebuilt graph with fewer rows than a chunk runs one pass.
Use `--require-controlled` for the host checks and separately verify that the GPU is idle.

### Time a full simulation on AMD

Run a fresh process on an idle ROCm device for each policy. The runner enables
`TM_HIP_SIMULATION=1` for the selected AMD card. Use `--device cpu` to test
the harness locally. The available policies are `nve`, `nvt` (Bussi), `npt`
(Langevin with CRescale), `fire`, `cell_fire`, `lbfgs` and `cell_lbfgs`.

```bash
python -m bench.hip_simulation --model MODEL.tmace --device 0 --policy npt --system Si --atoms 64 --batch 4 --steps 100 --samples 5 --output npt.json
python -m bench.hip_simulation --model MODEL.tmace --device 0 --policy cell_lbfgs --system sheared --atoms 64 --steps 10 --output relax.json
```

The runner times complete calls after model loading, with a device fence at
each end. It reports the first call separately, then wall times, atom-steps/s,
peak process RSS, PyTorch and native memory counters and driver statistics.
Optimisation uses a fixed step budget with a tight force threshold. Early
convergence or failure invalidates that timing. Use `--max-atoms` to vary
batching and check rebuild, retry and evaluation counts. The output includes
the final energy of each repeat, the mean logged temperature for dynamics
and the largest per-atom energy excursion for NVE. The last sample's
coordinates are checked against CPU fp64 exact radial evaluations outside the
timing window. The runner exits with an error if that accuracy check fails.
Separately qualify ensemble statistics and convergence on representative runs.

For the benchmark-only neighbour prefetch experiment, compare
`--rebuild-mode sync`, `serial` and `overlap` with an explicit `--skin`.
The [HIP guide](../docs/guide/hip.md#measure-neighbour-rebuild-overlap)
explains the second stream, the handover checks, how to count wasted
searches and how to interpret the event timings.

### Check incremental CUDA spline tables

On a single idle CUDA device, compare adding Li to the seven- and
eleven-element starting sets of MACE-OMAT-0 medium. For MACE-MPA-0
also try the thirty-element set. Do not use `--add 3` with that set,
which already contains Li.

```bash
python -m bench.cuda_spline_tables grow "$TM_OMAT_TMACE" --verify-growth --sets 8 12 --add 3 --repeats 4 --output omat-growth.json
python -m bench.cuda_spline_tables grow "$TM_OMAT_TMACE" --verify-growth --bspline --sets 8 12 --add 3 --repeats 4 --output omat-bspline-growth.json
python -m bench.cuda_spline_tables grow "$TM_REPEATED_MPA0" --verify-growth --sets 8 12 30 --repeats 4 --output mpa-growth.json
```

Each precision and composition starts with three profiled processes.
One adds the last element with reuse enabled, one rebuilds with
`TM_TABLE_INCR=0` and one sees the full set for the first time. The
logical device tables, stored errors and deterministic energy, forces
and stress must agree. The profile includes column scaling, search and
fill times. An exact or host fallback stops this comparison. Zero reused
pairs is a valid measurement, for example when the grid or polynomial
order changes. Check the `reused` and `built` counts in `summary`.

The second command forces B-splines in each worker. It checks the device
table type for the starting set, the addition and the fresh build, including
timed calls. Use `--bspline` for this check. Workers clear an inherited
`TM_BSPLINE` setting. Leave the option off to measure automatic selection,
which can change the table format when a new element arrives.

Timed processes alternate which growth path goes first and include a
fresh control per round. They disable profiling and table hashing, keep
the preparation trace and fingerprint the first result outside timing.
Both phases use cold interval searches, warm kernel caches, fp32 or
fp64, deterministic execution and `TM_CONV_ATOMIC=0`. Use even
`--repeats`. For normal cache behaviour run `grow` separately without
`--verify-growth`.

The report includes the model and extension hashes, device UUID and
checkout revision. Inspect `load_s` for preparation and `first_s` for
the addition or fresh call. Compare the steady median, atom-steps/s,
peak RSS and sampled peak and retained VRAM. A median slowdown above 3%
for the adding call or steady time against the forced rebuild exits
nonzero. Overlapping rounds give `inconclusive` in that case. Repeat
noisy comparisons on controlled hardware. Sampling can miss short peaks.

### Compare CUDA host spline layouts

Run the following on one idle GPU with enough memory for the model and the chosen tables.

```bash
python -m bench.cuda_spline_tables layout MODEL.tmace --sets 2 8 --precision fp32 fp64 --repeats 2 --output layout.json
```

The `layout` study keeps the host builder and its parallel loops enabled.
A uses the older parallel interleave (`TM_TABLE_DIRECT=0`). B fills fp32
rows in upload order. Both use the same conversion for the fp64 control.
Use `--quintic` for six coefficients per column. Use `--budget` in bytes
to accommodate larger sets.

Each fresh build and each one-element extension has a separate pair of
verification processes. They use `TM_PROFILE=1` to check the upload path,
logical coefficient hashes, stored errors and deterministic energies,
forces and stresses. In `verification`, `conversion` separates the parallel
interleave from upload. Direct rows have only an `upload` time.

The `cases` array contains ABBA blocks of fresh processes with profiling
and table hashing off. A single `TM_TABLE_TRACE` line per upload records
shape, logical bytes and device buffer capacity. Each worker checks the
first and last results outside the timed calls. The study stops on a
different path, allocation or output, an unexpected fallback, missing
evidence or a change of GPU UUID, model, extension or runtime.

Compare `rss_after_first_mb` and `rss_steady_mb` with `peak_rss_mb` for
host memory in MiB. The `peak_vram_*` fields are samples and may miss
short peaks. `summary` reports medians separately for fresh builds and
extensions. For fp32, a first-call or steady-state median over 3% slower
than A is a regression if the ranges are disjoint and inconclusive if
they overlap. For the identical fp64 paths, a median change over 3% in
either direction is inconclusive. Both outcomes return nonzero. Review
the `noisy` flag and repeat variable timings. Use the `host` study for a
device-builder control and run the usual suite comparison separately.

### Compare cubic-only and automatic CUDA spline selection

Use the same MACE-MPA-0 medium export and one exclusive A100 or B200.
The eight cases in [cuda_spline_policy.json](configs/cuda_spline_policy.json)
reuse the seed-zero, 1,536-atom cells of the
[original B200 study](https://github.com/SMTG-Bham/TurboMACE/blob/0ef91485/bench/baselines/b200-spline-tables-970.md).
They cover two, eight, twelve and thirty elements in fp32 and fp64.
The measured call includes the neighbour search, energy, forces, stress
and transfers to the host. After timing, the suite checks all three
outputs against the CPU fp64 exact model and checks a repeat.

Start from a clean environment with the CPU pinned near the device,
a recorded build and a trusted export in `MPA`. Keep the default budget
on both sides. The baseline tries cubic and falls back to exact.
When cubic tables exceed the budget, automatic selection tries quintic
B-splines, then quintic interpolation, before falling back to exact.

```bash
unset TM_BSPLINE TM_CUDA_QUINTIC TM_PROFILE TM_TABLE_HASH TM_TABLE_TRACE
export TM_DETERMINISTIC=1 TM_CONV_ATOMIC=0
args=(--config bench/configs/cuda_spline_policy.json --model "$MPA" --require-all --require-controlled)
TM_CUDA_QUINTIC=0 python -m bench.suite run "${args[@]}" --output cubic-only.json
python -m bench.suite run "${args[@]}" --output automatic.json
python -m bench.suite compare cubic-only.json automatic.json --require-controlled \
    --compare-cuda-quintic --output comparison.json
```

The 3% comparison checks the GPU UUID, binary, budget and recorded switches.
Of the recorded table switches, only `TM_CUDA_QUINTIC` can differ.
Leave `TM_BSPLINE` unset for both runs. The cubic control ignores it,
but it would override the automatic choice. Read both radial reports to distinguish an
actual change from two identical choices. A zero-byte exact entry means the
MLP ran. Repeat noisy pairs in reverse launch order and keep both sets of
timings. Report first-call latency separately. Record atom-steps/s from
`timing.atoms_per_second` and host RSS from before the oracle.

The device memory figure is a device-wide snapshot after timing. For
sampled peaks and preparation profiles, run all five choices separately.
Check capacity first. The archived 30-element forced fp64 cubic run peaked
near 19,800 MiB. Sampling can miss brief allocations.

```bash
python -m bench.cuda_spline_tables select "$MPA" --verify-selection \
    --sets 2 8 12 30 --precision fp32 fp64 --output select.json
```

The command first warms up the cubic, B-spline, quintic and exact paths on
the two-element cell in each precision. B-spline rows have a separate
compiled receiver. These eight warm-ups are excluded from the 80 measured
runs, two fresh processes per choice, precision and cell. The automatic
and exact runs use the device default budget. The forced cubic, B-spline
and quintic runs allow up to 64 GiB per table. Each measured worker
compares the first and final outputs bitwise, then evaluates the same
structure on CPU in fp64 with exact radial functions. The CPU evaluation
starts after both the timed loop and the device memory sampling window.

Require `status: verified` in the completed report. Check `cuda_radial` and
`tables` for the observed modes and allocated bytes. Automatic selection
can fall back to exact. A forced choice must match the requested path.
The study stops on a changed GPU, binary, fixture, reference or repeat,
or if energy per atom, forces or stress exceed the suite limits. The JSON
keeps the failing row. Use the controlled comparison above for the 3%
decision. The four-way study keeps profiling enabled.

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

## PLUMED metadynamics grids

`turbomace bench plumed-metad-grid` times direct and gridded one-dimensional METAD through TurboMACE's PLUMED context
at fixed histories and reports the differences from the direct sum. Use
`--backend native` with the optional C++ context, or `--backend python`
for the binding. Both check that every grown history has the expected
number of hills, times, centres, widths and bias factor. Use `--workdir`
to retain PLUMED files after the comparison. See the
[15 December comparison](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/plumed-metad-grid-2026-12-15.md).

## Screen a liquid force split

Give `turbomace bench liquid-mts` independent training and held-out
trajectories at different temperatures. Use one file per trajectory.
Each NPZ holds `numbers` in the same atom order, a fixed diagonal
`cell` in Å, scalar `dt_fs`, and finite `positions` (Å) and `forces`
(eV/Å) of shape (frames, atoms, 3), equally spaced in time.
Use the same periodic cell in every file and keep sampling intervals
equal when comparing force changes.

```sh
turbomace bench liquid-mts --train train-320.npz train-400.npz \
    --test test-280.npz test-365.npz --cutoff 3 --model MODEL.tmace \
    --output bench/results/liquid --ratios 2 3 4 5 6 8
```

The fit uses one cubic force spline per element pair. It minimises the
squared error in force components plus `--change-weight` (default 4)
times that in their changes between consecutive frames, with a ridge
penalty of 0.0001. Use a weight of zero for the control. Integrating
the spline gives its potential. By default the cutoff must fit inside
half the shortest box side. Use `--all-images` to count every image of
each included pair in range, up to a cutoff of one shortest side.
This all-pairs implementation is for small cells.

For intact water in consecutive O,H,H triples add `--water`. The fit
uses the pair splines between molecules and a symmetric quartic in the
three internal distances within each molecule. It rejects O–H lengths
outside (0.6, 1.4) Å and H–H lengths below or equal to 0.5 Å. During
the sweep a lost molecule aborts that trial. The saved `unsafe_water_step`
identifies the first invalid inner step, counted from one. The assessment
keeps that failure alongside the completed trials. See the [OFF23 small
measurements](baselines/water-split-2026-12-29.md) for ordinary masses and
repartitioned hydrogen.

With `--water-sites A B` the same intramolecular terms act on the atoms.
The intermolecular splines instead act on three sites per molecule.
Shift O by A times the sum of its two O–H vectors, and each H by B times
its own O–H vector. The fit and the dynamics both distribute site forces
back to the atoms. The option implies `--water`. Both options work with
`--windows`. The [virtual site measurements](baselines/water-sites-2026-12-29.md)
compare the extra cost with the benefit of longer steps and more matches.

Each `residual-K.npz` contains the held-out force difference, one-sided
Hann-windowed power of the full force and residual, and linear normalised
autocorrelation of the residual for each atom and axis. The JSON lines
give RMS, tail, lag-one correlation, and residual power divided by full
power above the Nyquist frequency of each proposed outer step.
With `--model`, the command checks three frames of labels per file and
times both force calls. The inner time measures the kicks, which skip
the spline integrals. See the [fit and force timings](baselines/water-sites-2026-12-29.md#fitting-and-inner-forces)
for the cost of fitting with only the active cubic spline weights.
For ratio m the speed bound uses the full cost
divided by (inner cost + full cost / m), relative to full dynamics at
the **inner** step. Divide that bound by the timestep gain of the best
valid full-force baseline, and include time for generating labels and
fitting before deciding to pursue a split.

To check stability, add `--nve-fs 480 --inner-fs 0.5 --full-ratios 1 2 3`
and supply the last frame's `velocities` (atoms, 3) in ASE units in each
test file. This first compares 12 single-step residual kicks against
direct Verlet. It then starts each trial from the same state and saves
`full-K-Q.npz` and `split-K-Q.npz` for trajectory K and step ratio Q.
The full controls use Q times the reference step. The split trajectories
take Q inner steps per outer step. In both cases `velocities` and
`total_ev` are at outer endpoints, `positions` includes every step,
and all include the initial state. Use `--hydrogen-mass 4.032` to
repartition masses in every arm and preserve the original kinetic
energy after removing translation. Compare each run against the
small-step reference with the same masses. The 20 meV/atom abort limit
only catches severe failures. Set accuracy tolerances before running.

Use `--assess` ([source](liquid_mts_assess.py)) to check water or aluminium
using the [short-run limits](baselines/liquid-mts-cpu-2026-12-26.md#nve-rejection-checks).
Give the number of independent test trajectories and the requested duration
per trial. Use a separate directory per model, fit, cell and mass choice.

```bash
turbomace bench liquid-mts --assess bench/results/liquid --starts 2 \
    --duration-fs 480 --output liquid-check.json
```

Use at least two distinct starts. The report requires a direct ratio-one
reference and the same set of ratios at each start. It checks masses,
cell, atom order, initial conditions and sampling times. New files also
carry the source hashes, fit parameters and requested ratios so missing
or mixed trials are detectable even when an entire ratio is absent.
Older files can only establish the observed grid.

The JSON includes the measured errors and failed criteria on every
trial. `passing_ratios` lists only ratios passing at every start.
An invalid direct reference prevents acceptance. The command returns
1 if no split passes, 2 for invalid input and 0 otherwise. Test transport,
energy drift and amortised wall time on longer independent runs before
using the results to choose production settings.

## Estimate batches of consecutive Langevin steps

`--windows` ([source](liquid_windows.py)) uses the same fit and held-out
files as `liquid-mts`, including final velocities. It generates an ABOBA
trajectory with the full model, saves the independent Gaussian draws in
memory and measures how often each proposed step could match. It tests
three predictors on the same path. One uses the fitted force alone. The
others hold or extrapolate the last known force error through a whole
window. Only the full force determines the trajectory.

```bash
turbomace bench liquid-mts --windows --water --cutoff 3 --model OFF23-small.tmace \
    --train train-320.npz train-400.npz --test start-280.npz start-365.npz \
    --temperature 300 --friction 10 --dt-fs 1 --widths 2 4 8 16 --output windows.json
```

Give friction in inverse ps. Each step needs independent noise in all
velocity components. The formula excludes constraints and momentum
projection during the run. The report charges a whole batch even on an
early mismatch or a short final window. `force_only_ratio` compares the
predicted force cost with single calls at the **same** time step. A value
above one favours batching before integration and checking costs. Compare
the longest accurate steps and independent walkers before drawing performance
conclusions. See the [water and copper experiment](baselines/langevin-windows-2026-12-29.md).

Add `--walkers` to time independent trajectories at each requested width.
For example, use the command above with `--walkers --calls 9` to rotate
through the single, four consecutive and four independent groups once
per timing position. Each group has one untimed warmup. The first walker
uses the measured path. Additional walkers start with the same positions
and velocities and use separate noise streams from the start of warmup.
Every measured force is compared with its individual full-force reference.
Generating the reference paths is outside the timers.

- `batch_sd` measures variation in the number of calls conditional on the
  full path. It excludes between-path variation and timing noise.
- `unused_slots` includes the discarded tail after the first mismatch
  and padding at the end. `utilization` divides the step count by the
  expected number of slots paid for.
- `force_ps_per_s` and `walker_ps_per_s` estimate physical ps per wall
  second from median force-call times. `ratio_to_walkers` divides the
  predicted rate on one path by the aggregate rate on independent paths.
  The report also saves each timing sample in microseconds. These rates
  exclude the integrator, fitting, match decisions and correction work.
  They do not measure independent samples per second.

The [matched CPU timings](baselines/langevin-walkers-2026-12-30.md)
include both controls, discarded slots and all three predictors. A
window of eight gave about 89% of the aggregate walker rate for copper
and 37% for water with linear extrapolation at 10/ps.

## Independent classical umbrella windows

Run `python -m bench.umbrella_md --model mp0_medium.tmace --device cuda`
or select `--device cpu`. The comparison uses the same initial geometry and
random streams for separate and packed NVT trajectories. It reports setup
and propagation together, amortised time per window, total atom-steps/s,
host syncs and CUDA graph chunks for 1, 8 and 32 windows.

Use `--molecule H2O` or `--molecule CO2` for O–H and C–O profiles.
The first 240 steps (or the entire run if shorter) check packed against
separate trajectories. The full runs use eight packed windows by default,
a spring of 30 eV/Å², 300 K, 0.5 fs steps and fresh noise for each repeat.
They discard the first fifth and sample every 2 fs.
The JSON lines include the smaller of the two adjacent overlap entries,
effective samples per wall second for the distance and its squared deviation
from the mean, counts after subsampling, and profile differences in meV.
The two rates use the full production count divided by statistical
inefficiency and include equilibration time. They do not measure the
effective sample size of a reweighted free energy.
Use `--steps 20000 --repeats 2` to reproduce the
[molecular distance checks](baselines/umbrella-md-cpu-2026-12-26.md).

## Shared OPES histories on MPI ranks

With PLUMED built for MPI and OPES, point `PLUMED_KERNEL` at the kernel and
use the same mpi4py and MPI implementation as PLUMED. Give the ranks a
trusted H/O model and a new directory on a shared filesystem. Use a path
without spaces or `#`.

```bash
mpiexec -n 2 python -m mpi4py -m bench.shared_opes --model water.tmace \
    --beads 8 --steps 1000 --checkpoint-interval 100 --repeats 4 --run-dir opes-2
```

The same runner is registered as `turbomace bench shared-opes`. Under MPI
replace `-m bench.shared_opes` with `-m turbomace_doctor bench shared-opes`.
The [CPU comparison](baselines/shared-opes-cpu-2026-12-27.md) used two and
four ranks. For CUDA add `--device cuda`. Give each local rank either its own
visible GPU or the same ordered GPU list. The runner checks the selected
devices by UUID. Repeat at fixed beads per walker with one water per rank.
This measures throughput as walkers are added to one shared history.

Each timing starts at `PlumedReplicas.run` after loading the model and a
ten-step warm-up. It includes setup, the cross-rank model check, collective
updates, output, cleanup and device synchronisation. Both arms write PLUMED
state at the same interval. Only the checkpoint arm also saves per-rank
TurboMACE checkpoints and verifies the shared state. Order alternates.
`results.json` records each rank, the slowest rank per run and the paired
fractional changes. Use at least two repeats to see both orders.

The final run measures individual agreements and restarts from the
penultimate checkpoint. It is excluded from the timing pairs. Agreement
times include waiting for peers. The `deposition` check runs at every
update, while actual deposits occur every five steps. The runner checks
their count, clock and walker order. It requires exact replay for all
uninterrupted runs and allows absolute differences up to 1e-10 after
reading the text state back. Review the maximum errors for every quantity
before using the timings. Keep rank count, placement, filesystem and the
two write intervals with the results.

## PLUMED per step across walkers

These measurements cover independent contexts.

`turbomace bench plumed-walkers` times what `pimd` does per batch step with a PLUMED bias, without the model:
centroids, every walker's evaluation and `update`, and the force on the device. It sweeps walkers, beads and devices
against the device `DistanceRestraint`, with passthrough inputs (where `PlumedBias` has them), PRINT at every step and
a direct METAD. See the [15 December baseline](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/plumed-walkers-2026-12-15.md).

Before timing, a separate context follows a different O–H path for each walker.
It checks energy, force and strain on both sides of the restraint, every PRINT
row and the first two METAD hills. It also checks the force after each deposit.
`--check-only` runs the paths and writes their maximum errors without the timing
loop. The [CPU checks](baselines/plumed-cpu-2026-12-26.md#independent-walker-paths)
include the optional C++ context.

`turbomace bench plumed-md --model MODEL.tmace` times a whole classical MD run with `MD.run(..., bias=PlumedBias(...))`
against the same run unbiased, with one sync per step, and with a device `Hookean` restraint, for water boxes on CPU
and CUDA (#853). See the [16 December baseline](baselines/plumed-md-2026-12-16.md).

For PIMD supply `--beads 1 8 32`. The same box and first O–H pair are used throughout.
Use `native` for the matching harmonic CV restraint in both drivers. The older
`device` control uses a one-sided Hookean constraint in MD and a two-sided
distance restraint in PIMD. Each row records the `distance_restraint` convention.
Choose `plumed-cpp` for the compiled context.
`print` writes every step, `sparse` every 100 steps. The `energy` input needs
MD or a single bead. Compare checkpoint costs with the same PIMD command
with and without `--checkpoint-interval 100`.

```bash
python -m bench.plumed_walkers --walkers 1 8 32 64 --beads 1 8 32 \
    --variants device managed plumed-cpp passthrough print sparse metad --output walkers.json
python -m bench.plumed_md --model MODEL.tmace --molecules 32 --structures 1 \
    --variants none native plumed plumed-cpp energy history --ensemble npt --output md.json
python -m bench.plumed_md --model MODEL.tmace --molecules 32 --structures 1 \
    --variants none native plumed plumed-cpp --beads 1 8 32 --profile --output pimd.json
```

The JSON preserves every short/long pair in seconds. Throughput uses the
median wall time of the long run, including setup. The paired difference
estimates step cost and its intercept estimates setup. Increase the length
difference if either is negative or the ranges are wide. Process RSS covers
the whole process so far, including earlier cases.

`--profile` records host syncs and retries on a separate pass, with stage
times in PIMD. Add `--device cuda --trace-dir traces` for a separate Chrome
trace of up to five steps per case. Copy bytes and time in CUDA synchronization
calls cover events reported by the profiler. Empty maps mean no such events
were reported. The trace includes startup and teardown. Keep it separate
from the uninstrumented wall times.

## Block surrogate swaps

`turbomace bench surrogate-swap MODEL.tmace` compares `SurrogateSwapMonteCarlo` (#794) with serial, prefetched and
local swap MC on disordered CuNi. It reports the integrated autocorrelation times of the energy and of the
first-shell unlike-pair count over independent chains, with their errors, and effective samples per second. See the
[15 December baseline](baselines/surrogate-swap-2026-12-15.md). `--equilibrate N` starts every chain from one
configuration equilibrated by `N` serial attempts, for sizes where chains from random starts do not relax, and each
row reports the unlike count's means over both halves of its chains. `--retime OUT.json` measures the speeds again,
keeping a previous run's chains. The [19 December baseline](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/surrogate-swap-2048-2026-12-19-b200.md) has
the equilibrium measurement at 2,048 atoms.

Use `--batch-chains --chains 4` to sample four independent chains together and
time each method with both one and four walkers. `seconds_per_block` divides
elapsed time by the total number of blocks across walkers. The two widths share
the measured autocorrelations. `--equilibrate N --independent` starts each chain
from its own preliminary run. Check the split R-hat values for energy, first-shell
chemical order and the longest concentration wave. Drift between halves or starts
can give short within-chain autocorrelation times despite poor mixing.
The reported mean errors take the larger of the autocorrelation estimate and
the scatter of chain means. The rate errors propagate uncertainty in the
autocorrelation time only. `break_even_s_*` includes the fit and is null when
the arm never catches up with one serial walker on the point estimates.

Add `--cache 4096` to measure the serial kernel with a bounded cache of
occupation energies. It starts empty after warm-up, coalesces identical
configurations in one call and evicts the least recently used occupations.
The JSON includes requested and evaluated counts. This control assumes the
same fixed sites, cell, model and inputs throughout. With `--retime` it can
also add cached timings to previously measured serial statistics and reuses
the recorded pilot sample count. Timings use the same starting occupations
as the chains, saved in `meta.timing_starts`. Older files without starts use
the original fixed disordered occupation. A missing autocorrelation window
or zero variance gives null in JSON. See the
[matched-start CPU measurements](baselines/surrogate-swap-cpu-2026-12-26.md).

To compare separated swaps (#1099, #1059), add e.g.
`--region-radii 3 4 --region-eval both --global-interval 5 --timing 1000`
on CPU. Use `--region-eval full` for a GPU. Each radius adds a zero-coupling
control with one random pair per sphere (`region pairs`) and a frozen fit
for each `--k` (`region fit`). They share the starting occupations and keep
one observation per block including rejections, partial changes and returns.
Every fifth block in this example uses the entire cell to mix distant sites.
Regional chains run separately even with `--batch-chains`. Only the global
comparisons include timing widths above one.

Add `--region-gaps 0 14 17` to retain the separated baseline and also try each
minimum gap in Å between the surfaces at every radius. A zero gap still keeps
surrogate edges inside at most one region or connecting to a fixed site.
The model correction joins any regions reaching a common site energy.
Check `correction_groups`, `regions_per_correction` and `max_group_size` to see
when closer packing couples most changes into a single decision.

To diagnose the effect of overlap without sampling from an approximate
energy, use `turbomace bench swap-overlap MODEL.tmace alloy.extxyz --pairs 16
--gaps 24 20 17 14 12 10 --sizes 1 12 --threads 3 --output errors.json`.
This needs a periodic orthorhombic binary alloy and a local CPU model.
Here a gap is the minimum distance between **changed sites** in a pair of
moves, binned upwards over `--width` Å. It can exceed the schedule's minimum
between sphere surfaces. One changed site switches species. Larger changes
exchange equal numbers of both species within `--radius` Å of each anchor.
Each row reports nearest-site errors and the actual interaction in meV.
These are sample statistics and cannot certify a screening tolerance.
See the [hot CuNi example and grouped correction checks](baselines/swap-overlap-2026-12-29.md).

`region_attempts` includes unchanged endpoints and counts a whole-cell block
once. `regions_per_local_block` excludes whole-cell blocks. `region_acceptance`
is conditional on a changed proposal, while `changed_per_block` counts sites
after acceptance, averaged over all blocks. Measure both this activity and
autocorrelation. A large number of accepted swaps can still leave the
longest concentration wave nearly unchanged.

Use `--max-rhat 1.05` to suppress all effective rates for a row unless at
least two independently started chains give finite positive correlation
times and split R-hat at most 1.05 for all three observables. Check
`rate_exclusions` in the JSON. Failure of the one-walker serial comparison
also suppresses all gains and break-even times. Inspect chain halves and
uncertainties even for passing rows. When retiming, the saved limit applies
unless overridden. Use the same model and precision, keep the timing starts
and choose a multiple of each regional period. Files with a model digest
are checked before loading the model.

## Readout ridge fits

`turbomace bench readout-ridge MODEL.tmace DATA_DIR` reruns the held-out experiment of #803 on rMD17 molecules. It
uses split 01 NPZ files from https://github.com/andersx/rmd17-npz: train frames [0, 64) to fit, [64, 96) to
validate, and test frames [0, 96). It compares an offset alone, full-batch Adam on the readout weights and the
ridge path of `turbomace.readout_fit`, and checks the exported program on the engine. See the
[15 December baseline](baselines/readout-ridge-2026-12-15.md).

## Readout feature sweeps

`turbomace bench readout-sweeps MODEL.tmace DATA_DIR` times `readout_features` with one pass per readout weight
(`orientation="weights"`) against one pass per atom coordinate, seeded in every structure of a batch at once
(`"coordinates"`, #804). It runs on the rMD17 molecules of `readout-ridge` and on 135-atom SrTiO3 cells with stress,
where the weight sweep has fewer passes. It reports time, CUDA peak memory, the difference between the two designs
and the choice `"auto"` makes. On CUDA it also reports the peak of `forces=False` (energies and φ, no derivative graph
kept), so the difference is what keeping the graph costs. `--cases` loads only the molecules it selects. See the
[15 December baseline](baselines/readout-sweeps-2026-12-15.md) and the
[19 December memory baseline](baselines/readout-sweeps-memory-2026-12-19-rtx4080.md).

Use `--mixed --cases mixed --frames 24 --batch-sizes 6 --timed --seed-block 4`
to time blocks on mixed-size structures, including the cost of choosing a
direction. Repeat with `--seed-block 1` for the scalar baseline. On CUDA
add `--capture` to record derivatives separately for each batch. The JSON
report includes pilot estimates, recording times and the largest differences
in force and stress derivatives. Each timed repeat is compared with the first
weight sweep. `samples` keeps the timings, memory, direction counts and
pilots from every repeat. The CUDA peak in each summary is the maximum
over all timed repeats on the requested device.

`turbomace bench readout-stability MODEL.tmace DATA_DIR` takes `readout-ridge`'s fits away from their data: the
penalty sweep, the fitted correction on test frames stretched ×1.5 and ×2, and Langevin NVT at 500 and 1000 K (bonds
checked with hysteresis) and NVE for the base model, the selected fit and two stronger penalties. See the
[16 December baseline](baselines/readout-stability-2026-12-16-b200.md) and the
[19 December baseline](baselines/readout-stability-2026-12-19-b200.md) for the other seven molecules.

`turbomace bench readout-stream MODEL.tmace DATA_DIR` adds rMD17 train frames [0, 950) in blocks of 50 to a
`RidgeAccumulator` (#804) and solves and scores the path after each block from the accumulators alone. It reports the
learning curve, the time to come within 10% of the final validation score, and against `ridge_path` on the same rows
in memory: the bytes kept, the solve times and the largest difference between the fits. See the
[19 December baseline](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/readout-stream-2026-12-19-b200.md).

For the memory measurement use `--stream-only`. It folds the training,
validation and test designs in blocks of at most `--block` frames and
releases each block before extracting the next. It omits the dense
control. The NPZ loader still reads the source arrays. Keep the ordinary
run for parity checks, then measure each candidate in a fresh process.

```bash
turbomace bench readout-stream MODEL.tmace DATA_DIR --molecules ethanol --device cuda \
    --stream-only --orientation coordinates --seed-block 4 --target-score "$TARGET" --json coordinates.json
```

Choose `TARGET` once per molecule using a reference validation score.
It is the sum of the squared energy RMSE in eV per structure and the
squared force RMSE in eV/Å per component. Repeat with `--orientation weights`,
`auto` or `timed`, keeping the split, dtype, block size and target fixed.
Use `--capture` to include graph recording on CUDA. `time_to_target` is
null when the threshold is never reached. `seconds` counts training
extraction, folding and penalty selection. `wall_s` also includes held-out
preparation, input reads during fitting and test scoring. Both exclude model
loading, split validation and the optional dense comparison. The block
byte counts cover only φ and its force Jacobian. The RSS peak covers the
whole process and the Torch peak covers the selected CUDA allocator.

## Training steps on changing structures

`turbomace bench training-changing MODEL.tmace` times the whole update (forward, force loss, backward and Adam) on a
new rattled SrTiO₃ structure every step, from 40 to 8,640 atoms; see the
[19 December baseline](baselines/training-changing-2026-12-19-b200.md). `--ways projected one-shift` compares exact
gradients with those of `OneShift`, from two first-order passes (#1073).

The separate `--paired` study uses a force-only loss. This avoids a raw
total-energy residual dominating the gradient. Check the input shapes first.

```bash
turbomace bench training-changing --paired MODEL.tmace --plan-only --json sizes.json
turbomace bench training-changing --paired MODEL.tmace --json replay.json
```

The default cases are ethanol and cubic SrTiO₃ repeats 2, 3, 4, 6, 8 and 10.
Use `--cases ethanol 2 --steps 3 --device cpu` for a short eager-only check.
Each of the two gradient estimators runs from fresh weights with the same
rattles and Adam settings. Eager and recorded OneShift use the same seed.
Host padding makes every step of one size fit one graph. Check `edges`,
`padded_to` and `added_edges` to quantify extra work.

On CUDA, compare the replay loss and final weights to the matching eager arm
(`loss_max_abs` and `weight_max_abs`) and check `same_limited`. A successful
allocation alone says nothing about accuracy. `record_s` includes warm-up and
state restoration during graph construction. `median_ms` and `atoms_per_s`
use the updates after two initial steps, excluding host graph construction
and upload. The replay includes its copy into static input buffers.
`setup_peak_*` covers construction, recording and the first two updates.
`peak_*` covers the remaining steps. Both report PyTorch allocator peaks
above the pre-model baseline in bytes, including the active model and
optimizer. Run each large case separately to confirm capacity. `oom` rows
carry no timings.

`turbomace bench training-graph-buckets MODEL.tmace DATA_DIR` trains a pass over batches of eight rMD17 molecules
drawn at random from ethanol, malonaldehyde and uracil, so atom and edge counts change from batch to batch, eagerly and
with `GraphedSteps` for several edge buckets and cache sizes. It reports the pass time with recordings included,
the median step, the hit rate, recordings, evictions, recording time, the memory the recordings keep and the
padding fraction. Pass `--plan-only` to predict the number of recordings, evictions
and hits on the CPU using the same training batches. This skips GPU training
and the validation split. A training run checks its cache counters against
the plan.

## Centred energy and other fine-tuning objectives

`turbomace bench centred-energy MODEL.tmace DATA_DIR` fine-tunes MACE-OMAT-0 on rMD17 molecules with four energy
terms (total, centred, per-atom, none) plus the force MSE, using #805's second-subset protocol. It reports the
median test MAE per objective. See the [16 December baseline](baselines/centred-energy-2026-12-16.md).

## Distinct phonon displacements

`turbomace bench phonon-displacements MODEL.tmace [--device cuda]` runs `Phonons` on five ideal crystals (diamond Si,
MgO, cubic SrTiO3, rutile TiO2 and ZnO) with every displacement and with `symmetry=True` (#1061). It reports the
structures evaluated, the wall time of the whole call, the largest differences in force constants and phonon energies,
and the change in the heat capacity. `--strategies` adds `coloring=True`, alone and combined with symmetry, and its
truncated supports (`hops3` and `hops2`, #1060). Those group the atoms of one large cell: pass it with
`--structure FILE --supercells 1`. One cell gives just the folded Γ
spectrum at every wave vector. For an elongated crystal, use e.g.
`--supercell-shape 2 1 1` to include inter-cell couplings along the first
lattice vector. Keep `all` first and add `--json modes.json` for signed
energies, uncertainty indices, the separate Γ comparison and the actual
batches of each repeat. `--no-acoustic` isolates the acoustic correction.
`--audit-columns` compares joint and isolated displacements outside
timing. It accepts `coloring`, `hops3` and `hops2` without `both`.

For one isolated, field-free molecule without constraints, use
`--molecule FILE --nfree 4 --delta 0.003 --radial exact`. This runs
`Vibrations` and compares the Hessians and the signed internal energies
after projecting out the mass-weighted translations and rotations.
The default molecular stencil is two-point. Four-point stencils support
`all` and `symmetry`. Open-boundary PolarMACE cannot use this projection
because its energy can depend on the orientation (#386).

Compare `--symprec 1e-5` and `--symprec 1e-8` on rounded inputs. In a
four-point CPU check with MACE-MP-0b2 small on ASE 3.30.0 ammonia, the
largest internal energy difference from full batching fell from 0.035
to 3 × 10⁻¹² meV in fp64 at 0.003 Å. With fp32 at 0.01 Å it fell from
0.167 to 0.00024 meV. Both checks used exact radial weights. Tightening
the tolerance raised the count from 17 to 33 out of 49 evaluations,
including equilibrium. A smaller count alone cannot predict wall time.

The warm-up uses symmetry if requested, otherwise the first strategy.
A failed warm-up or repeat stops the comparison immediately. Each force
constant check runs after its timer stops. Spectra use the final result
of each strategy. The JSON includes all timed samples, the model hash and
the input file hash for user-supplied geometries.

The JSON gives heat capacity changes at 30, 100 and 300 K relative to the
first strategy. Undefined ratios are `null`. The benchmark counts changes
between stable and unstable frequencies at the same sorted mode index,
excluding energies within 0.05 meV of zero on either side. This counts
sign changes without tracking individual eigenvectors across degeneracies.
The [weighted bound comparison](baselines/phonon-weights-2026-12-29.md)
counts the signs left undecided by each error bound. The JSON reports
the default weighted result and the unweighted row sum on the same modes.
Use `--raw` to measure the acoustic sum-rule error in eV/Å² before
Frederiksen, symmetrisation and acoustic corrections. Compare physical
spectra in a separate run with the default corrections. For nearly symmetric
cells, set `--rattle 0.001` for reproducible 0.001 Å Gaussian noise and
compare `--symprec 1e-5` with `--symprec 0.01`.

## Phonons at any wave vector

`turbomace bench phonon-bloch MODEL.tmace [--device cuda]` evaluates `turbomace.bloch.dynamical_matrices` along a
band path of diamond Si and cubic SrTiO3, then runs `Phonons` with N × N × N supercells on the same path. It reports
the time, the Bloch path's peak memory, and the largest difference in phonon energy along the path and at
q-points each supercell contains. See the [15 December baseline](baselines/phonon-bloch-2026-12-15.md). `--structures srtio3-triclinic` takes SrTiO3 without symmetry and `--mesh M` a Γ-centred
mesh instead of the path. See the [16 December low-symmetry baseline](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/phonon-bloch-triclinic-2026-12-16-b200.md).

Use `--probes-only --supercells 2 3 4 --commensurate --delta 0.005 --json result.json` to compare seven
rational points with `CommensuratePhonons` and ordinary supercells. `--commensurate` also accepts `--mesh M`.
`--coloring` asks `Phonons` to group displacements with disjoint force supports. Check `colored_columns` for
actual use. `--symmetry` reduces displacements in both methods. `--max-atoms` sets the target number of atoms
per force submission. `--max-batch` limits the number of structures in a `Phonons` batch.

Each method uses exact radial fp64. Timings exclude loading the model and include the extra probes.
The Bloch path warms up at one point before timing. Its peak is the selected PyTorch allocator on CUDA
or the process high-water RSS on CPU, in MiB. The CUDA peak excludes the engine's own allocations.
`displacement_seconds` includes force calls and real-space processing. `band_seconds` covers the band evaluation.
The error analysis runs outside those times.

For each N the historical `commensurate_error_mev` covers only Γ, (1/N, 0, 0) and (1/N, 1/N, 1/N).
For the optional direct calculation it covers the union of the probes. `path_error_mev` covers the path,
mesh or, with `--probes-only`, the union of the probes. In a `phonons` row, `worst.commensurate` and
`worst.interpolated` split those samples by whether N times each component is integral to within 1e-10.
Empty groups are null. `worst.above_5_mev` keeps bands with absolute Bloch energy above 5 meV.
Indices and sorted band numbers start at zero. `difference_mev` is the measured signed energy minus Bloch.

At Γ check `gamma_check.translation_weight` for the worst probe band. It is the squared projection of the
mass-weighted eigenvector onto rigid translations and can depend on basis choice at exact degeneracy.
`triangle_difference_mev` compares the two triangles over all Γ bands. See the
[displacement sweep](baselines/phonon-gamma-2026-12-27.md) for an example.

## Muon on the channel matrices

`turbomace bench materials-transfer MODEL.tmace CASE [CASE ...] --loo --json result.json`
compares small periodic fits with exact radial networks in CPU fp64 (#803, #805, #806).
Provide ASE extended XYZ files `train.xyz`, `validation.xyz` and `test.xyz` in each case
directory, with energy (eV), forces (eV/Å), and stress (eV/Å³, ASE sign). An optional
`retention.xyz` needs only geometries. Use distinct `sample_id` values and check independence
at the source. The command detects repeated IDs and simple geometric duplicates, including
translated copies with the same cell. Keep entire trajectories together when splitting data.

- The `offset` control fits training-only reference energies. All arms repeat this
  calibration on the current weights before scoring. `total` uses the initial calibration
  during Adam updates, `joint` also trains the reference energies, `per-atom` divides
  each training energy error by the atom count and `weak` scales it by `--weak-weight` (0.1 by default).
  `forces` drops both energy and stress. The other gradient fits project the full
  training energy residual off the span of the composition columns (`centred` for Adam).
  The loss adds the means of the squared energy, force and stress residuals after
  scaling stress by `--stress-weight`.
- `ridge` solves for the affine readouts and reference energies. `--loo` times a
  separate leave-one-structure-out path. `readout` uses Adam on the same affine
  maps and `warm` uses full Adam starting from the first ridge penalty.
- `muon` uses channel and element matrices, `channels` only the shared channel matrices,
  `radial` includes the radial matrices and `rms` calibrates each update. `soap` uses
  the channel and element matrices, with separate `--soap-rates`. Matrix fits keep Adam
  on the rest, including matrices above `--max-matrix-dim`.
  For a scaling sensitivity check, repeat with `--channel-fan-in`. This takes
  updates in U where each exported channel matrix is W = U / √(input channels).
  Both runs start from the same function. The rescaling is a controlled change
  of coordinates, independent of the particular normalisation used upstream.
- Choose `--targets` in meV/atom, meV/Å and GPa before running. A hit requires all
  three validation MAEs at once. Selection minimises their summed squared ratios
  to the targets. The JSON gives cumulative wall time through each checkpoint, including
  earlier candidates, training calibration and validation. It excludes common input
  loading and graph building, optional leave-one-out diagnostics and final evaluation.
  Native inference uses the prepared test graph. Retention measures force and stress
  changes on unrelated structures relative to the base model. Use a separate process
  per case for peak RSS. The short NVE runs catch immediate failures only.

`turbomace bench hybrid-muon MODEL.tmace DATA_DIR` reruns the held-out fine-tuning experiment of #806 on rMD17
molecules (split 01 NPZ files, as for `readout-ridge`). It compares Adam on every weight with
`turbomace.optim.hybrid_optimizer`, which puts Muon on the channel matrices and Adam on the rest. Both arms start from
the same weights and see the same batches, over three learning rates, three checkpoints and three seeds. See the
[15 December baseline](baselines/hybrid-muon-2026-12-15.md).

Use `--arms adam hybrid channels radial rms soap --max-matrix-dim 512` to include
the other matrix updates from `materials-transfer`. Set `--soap-rates` independently
and use `--warmup 8` for eight steps of linear warm-up followed by cosine decay
in all arms. The default keeps the original constant learning rates. The per-seed
JSON curves give training time at each rate, total search time through validation
and optimizer tensor storage. The chosen weights are evaluated on the test split
once after the search.

Add `--gradients exact one-shift` to run the held-out comparison for each
optimizer. Use `--shift-step` to set the target displacement (default 0.01 Å).
The sign generator restarts for each rate. `--checkpoints` sets the validation
steps and ends at the training budget. `--seeds` selects independent batches.
See [the CPU checks](baselines/one-shift-cpu-2026-12-27.md) for a short example.

## Metal spline memory and throughput

Run on an otherwise idle Mac with a Metal build and a local, single-radial
MACE-MPA-0 medium export. For a manual CMake build, first record the loaded
extension with `python build_tools/record_build.py --build-dir <build-dir>`.

```sh
python -m bench.metal_splines /path/to/mpa-medium.tmace --threads 6 --samples 30 --md-steps 1000
```

The benchmark alternates the previous 512 MiB limit and the automatic policy on
the same binary. Each worker starts a new process and model. The fixed 1,536-atom
periodic cells use the first 3, 8, 12 or 30 atomic numbers in
`bench/metal_splines.py`, with shuffled species and displaced sites (seed 968).
The cells exercise the engine and have no intended chemical interpretation.
Each final set has a fresh run and a run grown from the preceding set.

The JSON files under `bench/results/metal-splines/` record model and build
hashes, revision, device, capacity, thresholds, paths, first-call and extension
times, and coefficient and workspace bytes. For each transition a sampler reads
the process physical footprint with macOS `proc_pid_rusage` every 2 ms and at
the endpoints. Short spikes can escape sampling. The lifetime peak can include
earlier transitions. Keep both separate from the live coefficient allocation.

After releasing scratch and warming up three times, the worker times synchronous
fp32 energy, force and stress calls. Fresh workers also run NVE at a 0.05 fs
step from 300 K. MD timing includes driver startup, with the model already warm.
`timing.atoms_per_second` is atom-steps/s for both the median call and the mean
MD step. Outside the timing windows, the worker checks the initial evaluation
of the final cell against the CPU fp64 exact reference. Its full energy, force
and stress arrays must match the first warmup after workspace release and a
separate Metal engine forced to the selected mode. Each growth run must also
match the fresh worker's program, fixture, method, table bytes and output hash.

Inspect `512.json`, `auto.json` and `comparison.json`. The command fails on an
incomplete comparison, failed accuracy check or a slowdown above 3% in steady
calls or MD. The parent records a failed worker's policy, requested case and
return code in `comparison.json`. A negative code indicates a signal on macOS.
A running report is incomplete. Use separate directories for concurrent runs.

For short runs compare the last entry in `transitions` for a growth worker
and its fresh control. It records the elapsed time and sampled process peak
of just that call. The coefficient overlap for this single radial provider is
`previous_table_bytes` plus `memory.spline_tables`. That sum can exceed the
policy's limit for a finished table.
