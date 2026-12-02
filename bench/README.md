# Reproducible benchmarks

## `turbomace bench <name>`

Every benchmark here runs by name: `turbomace bench --list` lists them (speed benchmarks, physics studies and tools,
with the devices and packages each needs), and `turbomace bench <name> --help` shows that benchmark's options; the
arguments after the name go to it unchanged. A few names cover several drivers and take a selector flag, which is not
passed on:

| Name | Driver | Selector flags |
|---|---|---|
| `engine` | built in (`turbomace_doctor`): `turbomace bench engine MODEL.tmace` | |
| `suite` | `suite.py` (`run --config NAME`, `list`, `compare`, `qtb-water`); `suite hip ...` runs `hip.py` | a config name stands for `bench/configs/NAME.json` |
| `smoke` | `suite.py run --config smoke` (default `--output bench/results/smoke.json`) | |
| `cpu-gate`, `serial`, `batched`, `neighbors`, `memory`, `multi-gpu`, `capacity`, `pimd-ipi`, `qtb` | `cpu_gate.py`, `compare_serial.py`, `compare_batched.py`, `bench_neighbors.py`, `memory_breakdown.py`, `multi_gpu.py`, `plan/capacity.py`, `pimd_ipi.py`, `qtb_water.py` | |
| `cold-start`, `ase`, `export`, `lammps` | `cold_start.py` (fresh-process import, load, first and second call), `ase_overhead.py` (ASE calculator vs `compute()` vs the engine on small cells), `export_time.py` (`turbomace-export` time and size), `lammps_md.py` (`pair_style turbomace` NVE atom-steps/s; `TM_LAMMPS_PLUGIN`/`TM_LAMMPS_RUN` as the LAMMPS tests) | `neighbors --device cpu`: the native list against ASE, vesin and matscipy |
| `md`, `relax` | `compare_md.py`, `compare_relax.py` | `--sweep`: `sweep_md.py`, `sweep_relax.py` |
| `dispersion` | `bench_dispersion.py` | `--host`: `dispersion_cpu.py` |
| `polar` | `polar.py` | `--outputs`: `polar_outputs.py`; `--cpu`: `polar_cpu.py` |
| `phonons` | `phonon_frontends.py` | `--sweep`: `phonon_sweep.py` |
| `pimd` | `pimd.py` | `--multi-gpu`: `pimd_multi_gpu.py`; `--dispersion`: `pimd_dispersion.py` |
| `domain` | `domain/dd.py` | `--capacity`: `domain/cap_dd.py`; `--check`: `domain/check_energies.py` |
| `gaudi` | `gaudi/ef_steps.py` (Gaudi2 card) | `--ab`: `gaudi/ab.py`; `--kernels`: `gaudi/kernel_times.py`; `--timeline`: `gaudi/host_timeline.py`; `--bundles`: `gaudi/bundles.py` |
| `gaudi-kernels` | `gaudi/e3_conv.py` (Gaudi2 card) | `--conv-bwd`: `gaudi/e3_conv_bwd.py`; `--radial`: `gaudi/e4_radial.py`; `--r1-radial`: `gaudi/e4_r1_radial.py`; `--python`: `gaudi/e1_python.py` |
| studies | `qtb-anharmonic`, `qt-gle-water`, `gle-harmonic`, `pimd-adiabatic` (`--cost`: `pimd_adiabatic_cost.py`), `pimd-exchange`, `suzuki-chin`, `md-thermostat`, `gaudi-r16` (`gaudi/r16_accuracy.py`) | |
| tools | `report` (`report.py`), `stats` (`repeat_stats.py`), `piglet-xml` (`piglet_xml.py`), `gaudi-fixtures` (`gaudi_fixtures.py`), `op-inventory` (`op_inventory.py`) | |

Every name except `engine` needs this source checkout: the command runs the `bench/` of the checkout the installed
`turbomace` comes from (an editable install), or of `TURBOMACE_BENCH_ROOT`, and says which on stderr. `python -m
bench.<module>` still works, and the cluster jobs use it. The registry is `python/turbomace_doctor/benchmarks.py`;
`tests/interfaces/test_bench_cli.py` fails when a module under `bench/` is neither registered nor listed as shared
code.

**Where results live.** Recorded results, measurement campaigns and the old `archive/` are in
[TurboMACE-data-store](https://github.com/SMTG-Bham/TurboMACE-data-store), at the paths they had here: a path
`bench/baselines/<set>/` in this file, the docs, a code comment or `CHANGELOG.md` is that path in the data store.
Clone it beside this checkout (`../TurboMACE-data-store`, or set `TM_DATA_STORE`); the plan drivers that write result
sets (`bench/plan/`) default to its `bench/baselines/` and stop if there is no clone. Add new result sets there, not here. This
repository keeps only what the docs and tests read: the sets `bench/report.py` publishes and the Sulis
domain-decomposition records, in `tests/fixtures/benchmarks/`.

## PIMD exchange, quantum baths and centroid spectra

- `python -m bench.pimd_exchange --gated --n-windows 15` compares the MBAR barrier uncertainty at equal force work, with independent initial ring polymers and a finite-bead reference. The [PIMD guide](../docs/guide/pimd.md) gives the independent confirmation run.
- `python -m bench.qtb_anharmonic --help` lists sampling and finite-friction controls for comparing the two bath variants against PIMD. The [bath guide](../docs/guide/quantum-thermal-bath.md) gives the parameters and uncertainties.
- `python -m bench.pimd_adiabatic_anharmonic` compares the two-bead anharmonic spectra with quadrature. The [centroid-potential guide](../docs/guide/pimd-coarse-graining.md) gives the water force and corrected-dynamics timing command.

## Domain decomposition over many GPUs (#120)

`turbomace bench domain REPS STEPS` (`bench/domain/dd.py`: MD rate of one structure over the ranks, one engine
memory mode per series: `--mode untiled|tiled|tiled-keep|offload`; `--grid PxxPyxPz` overrides the domain grid),
`turbomace bench domain --capacity search|probe ...` (`cap_dd.py`: largest system per mode, a search over fresh
processes) and `turbomace bench domain --check RECORDS --require 1,3,6,9` (`check_energies.py`: runs of one structure
must agree in energy on every GPU count, default 1e-8 eV/atom; exit 1 otherwise; test
`tests/bench/test_domain_energies.py`). Every rank runs the command, one per GPU, for example on one node of three
GPUs: `MASTER_ADDR=$(hostname) MASTER_PORT=29500 srun -n 3 --gres=gpu:3 turbomace bench domain 41 60 --model
omat.tmace`; rank 0 prints one `DD {json}` line, and `collect.py` turns those lines into JSON records. The Sulis runs
of #120/#514 (results in `baselines/sulis-dd-2026-11`), with their Slurm scripts, probes (`halo_rows.py`,
`nccl_probe.py`, `allreduce_rows.py`, `constraints_dd.py`) and plots, are in the data store's
`archive/bench-retired-2026-11/`.

## PIMD neighbour strategy (#138)

```bash
python -m bench.pimd --model MODEL.tmace --device cuda --precision fp32 \
  --molecules 16 64 --beads 8 32 --steps 200 --repeat 3 \
  --neighbor-list bead --output bench/results/pimd-bead.json
```

Repeat with `--neighbor-list centroid` and a separate output file for shared centroid candidates
(`TM_PIMD_CENTROID=1`). Use the same model, skin, hardware and thread counts. The benchmark records the strategy,
full step time, throughput, rebuild count and separate stage profiles. Process peak RSS is a process-wide
high-water mark, including earlier cases; CUDA engine and Torch memory have separate scopes. Extra pairs can
offset rebuild savings, so compare full-step time before enabling the option. See the
[measured scope and limitations](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/pimd-neighbors-2026-11/REPORT.md).

## Backend qualification notes

Run `python -m pytest -q tests/qualification/test_torchsim_skin.py -m cuda` to check NPT and variable-cell
relaxation with forced autobatching. Set `TM_TORCHSIM_QUAL_STEPS` to extend the six-step CUDA cases. On CPU
the same tests check the cached forces and configurational pressure against a freshly built graph at every step.
`TM_TORCHSIM_QUAL_MODEL=<trained water .tmace>` adds the same check with a trained model on water boxes of 27, 27
(strained) and 64 molecules, regrouped by the autobatchers (default 200 steps). On an A100-PCIE-40GB with
MACE-OFF23 small (fp64, exact radial), both the bundled-model and the trained-model cases passed at 1000 NPT and
cell-filter steps (#492).

For HIP topology-upload #218, the initial measured pair and strict124 pass. The minimal candidate-before-baseline warmed graph/ASE confirmation also passes; compare the merged #271 source against the exact changed HostEngine on one otherwise idle MI210. Record small/medium graph, full compute and ASE timing; profile neighbor construction, validation, graph work, H2D, inference and readback separately. Count copies and report device-owned/Torch/host memory scopes; verify version/geometry/features/output/error/path transitions. Keep raw reports ignored, and retain only changes with measured whole-call benefit and the unchanged 3% gate.

For resident ROCm autograd (#251), measure energy/force forward and forward-plus-backward separately,
against the existing wrapper and direct resident inference. Use the same model/graph/modes and caller
stream, warmed 30+ call blocks, wall time, atom-steps/s, native capacity, Torch memory and host RSS.
Do not describe the saved Torch force tensors as native arena memory or claim higher derivatives.

HIP multi-GPU qualification (#246, MI210-qualified) compares one and two devices on the same otherwise idle node, with identical models, precision, radial modes, outputs and structures. The [MI210 report](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-multigpu-2026-11/REPORT.md) records 1.800x/2.066x scaling, cold diagnostics and accounting scope. Measure whole-call latency/throughput plus per-device and aggregate native memory; retain raw reports locally and publish a compact scoped result.

Run a genuinely cold parallel first call before warming any shard: dynamic LibSci HIP table evaluation now shares a narrow host lock. Report cold preparation separately, then measure cached-table scaling with the same source and runtime for both device counts. Include a multi-thread host OpenMP cold build; warming the reference engine first misses concurrent preparation failures.
MI210 validation scope and measured costs: [integrated qualification report](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-resident-tiling-dispersion-2026-11/REPORT.md).


Receiver-tiling #214/#228/#230 has scoped MI210 evidence, separately from resident tensors: host-array parity for all 27 heads across four precision/radial modes, irregular receiver tiles with keep/replay and eager/lazy lists, with representative enabled timing/profiles and one calibrated physical fp64/exact capacity case; see the integrated report for the actual measured scope. Record actual tiled segments, exact full-graph weights, logical retained bytes separately from native-owned peak, host RSS, atom-steps/s and wall/event times. Use calibrated fresh-prepare typed-OOM bounds with reserve; retain failures and enforce the 3% comparison gate.
HIP host-dispersion candidate #215 needs combined-vs-CPU accuracy and controlled timing before acceptance. Compare the same host-array graph, outputs, precision/radial mode and hardware with/without explicit D3/D4; record correction cost rather than claim acceleration. Cover ATM, charged D4, PBC, per-atom outputs, context reuse/charge/cell changes and chunked ASE charges. Retain host-stage profiles and transfer scope, 30+ steady-state calls, wall time, atom-steps/s, native GPU-owned peak and host RSS. No GPU results are claimed yet.

Run the suite from the repository root after creating the Conda development
environment described in [build_tools/README.md](../build_tools/README.md). The
suite uses seeded synthetic MACE models by default, so the standard cases do not
need a foundation-model download.

The experimental HIP backend has a host-array benchmark route. Its synthetic-model numerical suite
passed on ARCHER2 MI210 (`gfx90a`, ROCm 6.3.4) on 11 November 2026. Initial shared-allocation
[measurements](../docs/performance.md#initial-mi210-measurements) are recorded; later controlled MI210
host-workflow and host-table comparisons pass their scoped 3% gates. Radeon/wave32 remains unqualified.
HIP reports include their own native build/runtime metadata;
CUDA timings are not HIP results.

```bash
conda activate "$PWD/.conda/dev"
python -m bench.suite list --config bench/configs/smoke.json
python -m bench.suite run --config bench/configs/smoke.json \
    --output bench/results/smoke.json --require-all
```

Activation is optional when using the environment's Python directly:

```bash
.conda/dev/bin/python -m bench.suite run --config bench/configs/smoke.json \
    --output bench/results/smoke.json --require-all
.conda/dev/bin/python -m bench.suite run --config bench/configs/cpu.json \
    --output bench/results/cpu-baseline.json --require-all
```

`make bench-smoke` and `make bench-cpu` provide convenience targets for these
configurations.
Reports under `bench/results/` are ignored by Git; retain or archive useful
baselines deliberately.

## Path-integral MD

`bench/pimd.py` times `turbomace.pimd.pimd` on liquid-density water boxes with `P` beads, against classical
`turbomace.md` on `P` replicas of the same box (best of `--repeat` runs, without `return_stats`), and reports the
host syncs and per-stage times of a separate `return_stats` run. `--plumed` adds a PLUMED restraint per walker,
`--skin` sets the Verlet skin. `--log-stress` includes the strain derivative.
On CPU, `--profile-engine` adds the native operator timings to `engine_profile`
in a separate diagnostics pass. Divide each operator's accumulated milliseconds
by `engine_profile.calls` to obtain its time per bead batch. Memory comes in three figures:
- `engine_device_bytes`: the CUDA engine's planned buffers, from `memory_report()`;
- `peak_torch_bytes`: torch's allocator, which holds the ring-polymer state, the CUDA graphs and the neighbour list
  but not the engine;
- `device_used_since_start_bytes`: the device-wide change since before the model was loaded. It includes spline
  tables and workspaces, and also anything other processes did.

```bash
python -m bench.pimd --model ~/.cache/mace/MACE-OFF23_small.tmace --device cuda --precision fp32 \
    --molecules 32 64 --beads 8 32 --steps 200 --skin 1.0 --output bench/results/pimd-cuda-fp32.json
```

The table in `docs/performance.md` uses `--skin 1.0` (the driver's default) and a second run with `--plumed`
(`--molecules 32`).

`bench/piglet_xml.py` writes a PIGLET (or, with `--quantum`, a single-bead quantum-thermostat) i-PI section from
the GLE4MD library files with the GLE4MD generator's scaling; `bench/pimd_gle_harmonic.py` checks a fit's exact
finite-timestep harmonic fluctuations (for one bead, the momentum variance in place of `K_cv`), and
`bench/qt_gle_water.py` runs the single-bead quantum thermostat in `turbomace.md` on the water box of a saved
`examples/pimd/eco_water.py` report and compares its energies with that report's path-integral reference (#135).

`bench/pimd_multi_gpu.py` runs `W` independent water walkers on `cuda:0` and then on a `MultiGPU` pool of every
visible device (#67), best of `--repeat` runs after a warm-up on every device. It reports ms/step, walker-steps/s,
the speed-up and parallel efficiency, GPU-hours per walker-nanosecond and each device's memory, and checks that
the per-walker centroid-virial kinetic energies of the two runs agree. Boxes whose random orientations run away in
the warm-up are skipped, so the timed work is the same on both sides.

```bash
python -m bench.pimd_multi_gpu --model ~/.cache/mace/MACE-OFF23_small.tmace --precision fp32 \
    --molecules 32 64 128 --beads 32 --walkers 1 2 4 8 --steps 200 --output bench/results/pimd-multi-gpu.json
```

The two-A100 run is archived in `baselines/pimd-multi-gpu-a100-40gb-2026-11-27/` and summarised in
`docs/guide/multi-gpu.md`.

`bench/pimd_ipi.py` measures the same path integral driven by i-PI, with `turbomace-ipi` clients on the GPU or
the CPU, against `turbomace.pimd` with 1 to `W` walkers, on the same machine and in the same job (#368). i-PI is a
black box (`--ipi` or `TM_IPI`, its executable). The client rate counts from each client's first request, so model
loading is left out:

```bash
TM_IPI=$PWD/.conda/ref/bin/i-pi python -m bench.pimd_ipi --model ~/.cache/mace/MACE-OFF23_small.tmace \
    --system box --molecules 32 --beads 32 --steps 400 --clients cuda:1 cuda:4 cpu:4 --walkers 1 8 \
    --output bench/results/pimd-ipi-box.json
```

Add `--target-sem-mev 1 --sample-interval 4 --discard-steps 100` to compare the wall time
needed for a 1 meV/atom standard error in centroid-virial kinetic energy. Both drivers then log
on the same step grid. The report estimates autocorrelation within each walker and combines the
independent walker means. It scales production time with the squared ratio of measured to target
error, counting setup and the requested discard once. The active time is measured from the first
log row in TurboMACE and estimated from the longest-serving i-PI client. Interpret the projection
only for a stationary observable with enough independent samples.
Use `--pimd-device cpu` or `--pimd-device cuda` to select the native driver explicitly. A CPU-only
i-PI client list defaults to native CPU. The throughput summary compares runs on the same device.

`bench/pimd_dispersion.py` times the same `pimd` run with the model alone, with D3(BJ) and with D4, and reports the
share of a step spent in the dispersion correction (#137: whether ring-polymer contraction of the dispersion
would pay). Systems: `water:N` (waters on a grid) and `benzene:K`, a columnar benzene crystal of `(2K)^3` molecules:

```bash
python -m bench.pimd_dispersion --model ~/.cache/mace/MACE-OFF23_small.tmace --beads 32 \
    --systems water:32 water:64 benzene:2 --output bench/results/pimd-dispersion.json
```

For the fixed-cell D3 comparison, use the `contraction` subcommand. It times the bare model, D3 on all
32 beads, D3 on four beads, and D3 at the centroid. Each walker contributes one mean potential and
centroid-virial kinetic energy per molecule, and intermolecular O–O, O–H and H–H distributions calculated
from equal-time beads after equilibration. Match walkers by index when comparing the runs.

```bash
python -m bench.pimd contraction --model ~/.cache/mace/MACE-OFF23_small.tmace --device cuda \
    --steps 4000 --walkers 4 --output bench/results/water-contraction.json
```

## Polar models (MACE-POLAR)

`bench/polar.py` times a polar checkpoint against mace-torch through the ASE calculators on rattled NaCl
cells (k-space electrostatics, with stress) and water clusters (real space). mace-torch needs graph_longrange
and mace-torch >= 0.3.17: `pip install --no-deps --target .conda/oracle mace-torch==0.3.17 graph_longrange==0.4.4`,
then `PYTHONPATH=$PWD/.conda/oracle` (it shadows the pinned mace-torch). The checkpoint is MACE-POLAR-1-S from the
mace-foundations releases (`~/.cache/mace/MACE-POLAR-1-S.model`):

```bash
python -m bench.polar --model ~/.cache/mace/MACE-POLAR-1-S.model --device cuda --precision fp32 \
    --sizes 2 4 6 --clusters 64 --repeat 20 --output bench/results/polar-cuda-fp32.json
```

mace-torch is timed over `repeat // 4` calls (at least two). With the default `--repeat 10` its first calls
still include warm-up, so use `--repeat 20` or more.
For an A/B of an engine change pass `--no-mace` and alternate the two builds.

The [CPU NonLinear planner fix](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/cpu-nl-gate-2026-11/REPORT.md) includes
baseline/candidate JSON reports, the four-case comparison, profiles and exact
build hashes. Its CPU timings are separate from AMD qualification.

The [controlled MI210 baseline](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-mi210-controlled-2026-11/REPORT.md) contains 124
standard and mixed-size cases, 12 profiles, native build provenance and original run helpers.
The [host-workflow candidate](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-host-workflows-2026-11/REPORT.md) passes the matched 3% gate;
the Radeon portion of #203 remains open. Its archive retains the rejected initial batching policy and
environment mismatch, the revised-budget runs and paired confirmations.

The [trained-model investigation](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/archive/reports/hip-foundation-2026-11.md) records separate
correctness results for MP-0, OMAT and OFF23 small, including unresolved strict failures. Reproduce it with
`python scripts/hip/qualify_foundation.py --checkpoint /path/to/trusted.model --checkpoint-sha256 <sha256> --device hip:0 --output <new-directory>`.
This run is independent of timing and fails on missing native hardware, oracle dependencies or accuracy.

## CUDA graph-capture changes

Record the actual replay eligibility when comparing CUDA schedules. Lazy tile sender lists, per-tile
receiver blocks and host-offload debug statistics require direct execution for gradient calls. Compare
those repaired schedules against `TM_GRAPH=0` on the baseline; retain ordinary replay cases as the
performance regression gate. `TM_PROFILE=1` disables replay, so keep profiles separate from wall timings.

For counts-only graph state changes, run
`python -m pytest -q tests/backends/cuda/test_cuda_tiling.py -k counts_graph`.
The same-version geometry-switch regression covers fp64/fp32 after the dry offload estimate materialises
edges; it does not require actual offload to fit in host memory. Benchmark stored/counts-only paths separately
with matching tile, geometry and offload settings, recording wall time, atom-steps/s and peak memory before
`bench.suite compare`. Small synthetic checks do not establish repeated MD capacity at 19.7 million atoms.

## Experimental HIP host calls

After installing a HIP build on a supported AMD allocation, record its exact build directory, run
the hardware qualification, then use the standard report and comparison formats:

```bash
python build_tools/record_build.py --build-dir build/hip
python scripts/hip/validate.py
python -m bench.hip --list
python -m bench.hip --output bench/results/hip-baseline.json
# Rebuild the candidate with the same compiler, architectures and libraries; record its build too.
python -m bench.hip --output bench/results/hip-candidate.json
python -m bench.suite compare bench/results/hip-baseline.json bench/results/hip-candidate.json
```

The default HIP matrix has eight graph cases: fp64/fp32, spline/exact, and two bulk sizes. Each case
runs 35 steady-state calls after warm-up. `--scopes graph e2e ase`, `--variants`, `--repeats`,
`--no-cache`, and `--model /trusted/local/model.tmace` change the matrix. All requested cases must
run successfully. A normal suite JSON can also select `device: "hip"` or `"hip:0"` for these three
scopes. Resident tensors, torch-sim, device neighbour lists, JIT and graph replay are not measured.
CPU-only PyTorch is sufficient for fixture export and the untimed numerical oracle.

The shared [workflow archive](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-host-workflows-2026-11/REPORT.md) includes serial/batch-eight
HIP Vibrations measurements, with CPU result parity, restart coverage and separate host/device memory.
The fixture is synthetic constrained water; retain its scope when citing throughput gains.

Reproduce both HIP displacement workflows with
`python scripts/hip/bench_displacements.py --device hip:0 --batch-size 8 --max-atoms 128 --output build/hip-displacements`.
The runner measures serial and batched synthetic Vibrations/Phonons in isolated workers, with CPU
parity and batch-invariance checks. It records force-submission/full-workflow throughput, native owned
GPU memory and process RSS. Both feature precisions and radial modes are included; it requires actual
HIP hardware and does not qualify trained-model displacement convergence.

For host-batching changes, include `e2e` cases with the case's `batch` field greater than one,
including batches above the automatic atom limit. Record both owned GPU peak and process RSS;
`graph` cases bypass `compute` chunking and cannot establish its performance. Run allocation-pressure
checks separately from timing, with all other workers stopped and resource cleanup verified before measurements.

HIP graph timing includes host-to-device geometry staging, GPU execution, device-to-host outputs,
output allocation and device completion. The e2e and ASE scopes also include host neighbour work.
No Torch CUDA synchronization, device query or allocator counter is used for HIP timing.

The [host-table extraction archive](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-host-tables-2026-11/REPORT.md) records a fresh
124-case warm gate, 108 cold workers, 36 table probes and 36 profiles on MI210. The report gives the
host-RSS and first-call figures and the phased old-before-new cold schedule; MI210 speed figures are not quoted
here until they are measured again (#366).

For HIP host-table changes, compare fresh-process `first_call_seconds` as well as
`setup_seconds`, warmed wall time, atom-steps/s and peak RSS. The first call includes
lazy table construction. GNU hosts now use their C++ OpenMP runtime for this stage;
run matched baseline/candidate cases at one and several allocated host threads.
Profile column-scale/search/fill and layout/upload separately with `TM_PROFILE=1`;
keep profiling disabled for the timing gate.

Reports record `_hip`'s artifact hash, compiled HIP version, runtime version, target architectures,
device architecture/wave size, and the exact build's HIP compiler flags/version and resolved AMD
runtime/BLAS library hashes. `record_build.py` writes manifests for both `_core` and `_hip` on HIP
builds; ordinary builds do not import `_hip`. A report with missing HIP provenance is ineligible
for the 3% comparison gate. Shared-library hashes do not cover separately installed rocBLAS kernel
data; preserve the matching ROCm installation/package manifest alongside the reports.

`memory.hip_owned_device` reports retained bytes and the peak allocated capacity of native
`DeviceBuffer` allocations in the isolated worker on the selected device, including host-array
staging buffers. The peak covers setup, cold execution and timing, before the accuracy oracle.
It excludes hipBLAS workspace, runtime/driver allocations, pinned host memory, external buffers
and allocation padding; **it is not a complete device-memory peak**. The raw engine breakdown
is retained separately and includes overlapping categories and counts, so its values must not
be summed. Host peak RSS is also recorded. Missing or inconsistent owned-allocation peaks or
host RSS make HIP reports ineligible for comparison. Full device-memory qualification still
requires hardware measurements with those exclusions accounted for.

For HIP checkpointing (#213), compare explicit `engine.checkpointing=False/True` and
`auto_checkpoint=0/1` with the same graph, outputs and model. The production HIP default remains
off. Call `release_workspace()` between memory measurements so grow-only buffers do not hide
the smaller checkpoint arena; retain `node_arena_used`, allocated `node_values`, native owned
peak and host RSS separately. Profile replay operations with `TM_PROFILE=1` in a separate run,
then measure at least 30 warmed calls without profiling. Automatic `-1` selection and OOM
recovery require a separately controlled memory-pressure run. The
[MI210 checkpoint archive](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-checkpoint-2026-11/REPORT.md) records native24, default124,
pressure4 and profile8 passes. The report gives the replay
cost and the memory saved. Its typed-OOM
qualification retains a calibrated 512 MiB reserve; the earlier zero-free-memory HSA abort is retained.

For the experimental resident cluster (#207/#217/#234/#233), retain one frozen qualified host baseline
and report separate ordinary resident, reused-output, prepared/image and caller-stream cases. Reuse
fixtures/oracles across the combined hardware build while retaining per-issue gates. Record actual
HIP/Torch device mapping, imported runtime paths/hashes, graph rebuild copies, event and synchronous
wall time, atom-steps/s, native owned peaks, Torch allocator counters and host RSS separately. An
asynchronous enqueue time is not evaluation latency; use 30+ completed calls after warmup and profile
in separate workers. MI210 resident acceptance is recorded in the integrated report; host mocks/offline builds alone are not execution evidence.

## Combined MACE and dispersion

With a CUDA build containing dispersion, measure the complete resident-input
MACE + D3/D4 call with matched parameters and outputs:

```bash
python -m bench.bench_dispersion --models d3 d4 --repeats 3 4 --samples 15 \
    --output bench/results/dispersion-pair.json \
    --profile bench/results/dispersion-trace.json
python -m bench.bench_dispersion --models d3 d4 --repeats 3 --samples 9 --atm \
    --output bench/results/dispersion-atm.json
```

This uses seeded synthetic MACE weights, fp32 MACE features, float64 geometry
and dispersion, PBE parameters, native default cutoffs, and energy/force/strain
outputs. `--atm` enables the three-body contribution for both models; the
benchmark's default is pair-only, whereas `Dispersion(model="d4", ...)` normally
enables ATM. Repeats 3 and 4 contain 81 and 192 atoms respectively.

The script compares MACE alone, separate host composition and native resident
composition. Changing-cell cases also include a forced-rebuild baseline using
the migrated engine with explicitly invalidated neighbors. This reproduces the
legacy rebuild frequency with the same skin and candidate-list sizes; it does
not time the original Vanderfast package. All combined paths use a 1 Å dispersion
skin and are checked for matching outputs before timing. Host composition already
uses the strain-aware cache, so comparing it with resident composition isolates
transfer and composition overhead from the savings due to cache reuse.

Frames have prescribed small motions and strains with a prebuilt MACE graph;
this is not a complete MD trajectory, an ASE comparison, or a production-model
benchmark. Synchronized wall timings include output allocation and accumulation.
The JSON also records throughput, cache counts and memory with its measurement
limits. The optional profiler trace covers up to three calls per composition path
for the first selected case; use wall timings rather than CPU annotation spans
for latency comparisons. The commands above match the sample counts in the
[retained measurements](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/README.md#combined-dispersion-measurements).

## Host (CPU) dispersion

`bench/dispersion_cpu.py` times the host D3/D4 contexts alone (energy, forces and virial, default cutoffs,
0.5 Å skin) on SrTiO3 supercells of `5 n^3` atoms:

```bash
OMP_NUM_THREADS=16 python -m bench.dispersion_cpu --sizes 2 4 8 --cases d3 d3_atm d4_noatm d4 --repeat 3
```

- Each row has the median warm call and one call with a neighbour-list rebuild per case (`d4` includes the
  three-body term, `d4_noatm` does not), the context's diagnostics (`<case>_info`: triangle count, C6 table
  bytes, charge solver, its iterations and matrix bytes) and the process's peak resident memory.
- A/B of the host paths (#317): run one process per setting of `TM_ATM_SIMD=0`, `TM_C6_CACHE_MB=n` and
  `TM_EEQ_MINRES=n` (listed in the [configuration reference](../docs/reference/configuration.md)), interleaved, on an
  otherwise idle node with one socket pinned.
- `TM_PROFILE=1` prints the stage times of every call and, for the vector three-body kernel, the time of its
  passes summed over the threads.
- The scalar three-body loop takes about 0.07 s per atom and thread at the default 40 bohr cutoff (minutes
  per call at 2560 atoms on one thread): cap `--repeat` there.

## Workloads and timing scopes

The checked-in JSON configurations are the workload definitions. Use `list` to
inspect the cases before starting a long run. The smoke configuration is a quick
installation check; use the CPU or CUDA matrix for performance work. Coverage
includes multiple model architectures, system sizes, periodic and nonperiodic
structures, batching, radial modes and thread counts. The CUDA and Metal matrices also
exercise precision and graph-cache choices. Synthetic models exercise supported
architectures; their timings do not predict the performance of every trained
foundation model.

| Configuration | Cases | Coverage |
|---|---:|---|
| `smoke.json` | 5 | Exact/spline graph calls, a molecule, a periodic batch and neighbors |
| `cpu.json` | 23 | 8–1000 atoms per bulk system, 1/4 threads, batches of 1/4/8, six architectures, outputs `e`/`ef`/`efs`, both neighbor backends and ASE |
| `cuda.json` | 15 | 64–512 atoms, fp64/fp32, batches up to 8, graph reuse/rebuild, density/attention blocks, end-to-end and ASE |
| `metal.json` | 20 | Apple GPU, fp32: 64–1000 atoms, batches of 8, outputs, graph reuse/rebuild, density/attention/three-layer blocks, 32- and 128-channel models, resident MPS tensors (`scope: mps`), end-to-end, ASE and torch-sim on `mps` |
| `gaudi2.json` | 8 | Intel Gaudi2 (`device: hpu`, fp32) on MACE-MP-0 medium (`build/gaudi/fixtures/mp0_medium.tmace`, from `python -m bench.gaudi_fixtures`): bulk 216, 1728 and 10,648 atoms, end-to-end, ASE, a batch of 16, triclinic, molecule. Records the card's module id, driver, `tpc-clang` and named device buffers. On Sol: `GAUDI_STAGES=bench sbatch scripts/cluster/sol_gaudi.slurm` |
| `torchsim.json` | 7 | Optional CPU/CUDA fixed-state calls, cached/rebuilt neighbors, batching and CUDA fp32 |
| `scaling.json` | 9 | Larger CPU workloads: 1,000/4,096/10,648 atoms, batches of eight 216-atom systems, and a model with 128 scalar/vector channels |

Gaudi2 scripts in `bench/gaudi/` (fixtures from `python -m bench.gaudi_fixtures`):

- `ef_steps.py`: accuracy against the CPU references and step times on the G0 fixtures.
- `r16_accuracy.py`: CPU emulation of fp16/bf16 storage of the radial weights and their gradient (#177).
- `ab.py`: in-process interleaved A/B of two `GaudiModel` configurations (`--a`/`--b` keyword arguments as JSON,
  `--b-env NAME=VALUE`), alternating call by call so the shared node's drift cancels; prints B/A with a bootstrap
  95% interval and a verdict against the 3% gate (exit 1 if B is slower). Host timings on the shared Gaudi nodes
  vary by about 10% between processes, so use this rather than two separate `bench.suite` runs for small changes.
- `kernel_times.py`: per-kernel device times, one sync around each launch (plans off).
- `host_timeline.py`: when each host phase of a step starts and returns, and the number of launches.

The Gaudi2 baseline `bench/baselines/gaudi2-hpu.json` (`gaudi2.json` on one Gaudi2 card, ASU Sol gaudi002, SDK
1.24.2, shared node; re-recorded 16 November 2026 at `a0b0dae` on `gaudi_dev`, Slurm job 1651791) stays in this
branch: it is not in the data store yet. Host-side timings vary by about 10% between processes on the shared node, so
A/B in one allocation (`ab.py`) before acting on a 3% difference.

The scaling configuration is optional and intentionally heavier than the default
CPU matrix. It uses four threads and can require substantially more memory and
time, including its independent accuracy oracle. Run it on a suitable allocation
and increase the per-case timeout when necessary:

```bash
.conda/dev/bin/python -m bench.suite run --config bench/configs/scaling.json \
    --output bench/results/scaling.json --timeout 1800 --require-all
```

The torch-sim configuration mixes CPU and GPU cases. On a CPU-only machine, copy
it and retain its three CPU cases for a complete `--require-all` run; the full
configuration will record unavailable GPU cases as skipped.

Each case declares a scope, which determines what the timer includes:

| Scope | Intended measurement |
|---|---|
| `graph` | Engine inference on a graph prepared before timing |
| `e2e` | Structure-to-result call, including neighbor-list work |
| `ase` | ASE calculator calls with calculator caching reset |
| `torchsim` | Public torch-sim model interface, including its graph/cache policy |
| `neighbors` | Neighbor-list construction, using the selected backend |

Compare the same scope, outputs, batch size, device and precision. A graph-only
engine time and an end-to-end calculator time answer different questions. The
suite's repeated fixed structures measure steady-state inference; they are not
a molecular-dynamics trajectory or an integration benchmark. A case with graph
cache enabled measures reuse of a fixed graph, while a cache-disabled case
measures the specified invalidation path. Neither alone captures the rebuild
frequency of a moving system.

Warmups run before timed samples. Each sample averages the configured number of
iterations. Model creation/loading, export and initial setup are outside those
timers; their memory can still contribute to process peak memory. CUDA timings
must include synchronization before and after each timed sample to measure
completed device work.

To add cases, copy a configuration and edit its `defaults` and `cases`. Defaults
merge recursively into each case, which must have a unique `name`. Useful fields
include `model.variant`/`model.seed`, `structure.kind`/`structure.repeat`/
`structure.seed`, `scope`, `batch`, `threads`, `outputs`, `radial`, `precision`,
`cache`, `warmup`, `samples` and `iterations`. `repeat` scales a bulk or triclinic
cell in three dimensions and a molecular fixture in one dimension. Local model
paths in JSON are relative to that configuration file. `--timeout` limits each
isolated worker, including setup and validation, rather than the entire suite.
CPU cases support both `precision: "fp64"` and `precision: "fp32"`; the checked-in
CPU matrix uses fp64 by default.

## Reproducing a run

Keep the following together when recording a baseline:

- The result JSON, exact configuration and Git revision. Commit source changes
  before the baseline and avoid unrelated edits during a run.
- The Conda/pip environment snapshot from `build_tools/snapshot.py`, the compiler
  and build settings. Rebuild each engine revision with those same settings.
- The same machine, CPU/GPU allocation, thread count, affinity, driver and power
  settings. Run on an otherwise idle machine; scheduler contention and thermal
  throttling affect timings.
- Any explicit model file. The result records hashes; keep the actual file
  available separately so the workload can be reconstructed.

The configuration supplies seeds for the synthetic model and structures. Case
identifiers incorporate workload configuration, and result provenance identifies
the generated fixtures and model program. Exact model/fixture hashes let the
comparison command reject workloads that changed despite having similar labels.
Seeds alone do not promise identical generated weights across dependency versions.
Runtime provenance records the selected CPU instruction set and its extension
hash, as well as `TM_ISA` and `TM_PLAN`, so comparisons reject changes to instruction
selection or CUDA buffer planning settings.

`build_tools/build.sh` records build settings against the hash of the loaded
extension. The suite uses this manifest rather than guessing from other build
directories. A run without recorded build provenance still produces measurements,
but its report is ineligible for comparison. Rebuild with the provided script or
use `build_tools/record_build.py --build-dir /exact/build-directory` when you know
the build directory that produced the loaded extension.

To benchmark your own trusted model, override the model in a copied configuration
or use the command-line override:

```bash
.conda/dev/bin/python -m bench.suite run --config bench/configs/cpu.json \
    --model /absolute/path/to/model.model \
    --output bench/results/trained-model.json --timeout 600 --require-all
```

Only load model checkpoints you trust: PyTorch checkpoint loading can execute
code. `.tmace` programs can also be supplied where the selected scope supports
them. Choose fixtures containing only elements supported by the model and check
the recorded accuracy reference before interpreting a trained-model run.

## Device memory breakdown (CUDA)

`python -m bench.memory_breakdown model.tmace --sizes 6 12 20 --precision fp32 fp64 --output mem.json`
loads a fresh CUDA model per size, evaluates a rattled SrTiO3 supercell and prints the engine's device
memory per atom by category (`CudaEngine.memory_report()`: node values, edge values, edge geometry, graph,
op workspaces, staging) plus the largest individual values. Results are in `archive/PERF_NOTES-2026-10.md`.

## Comparing changes

After changing and rebuilding the engine, repeat the same configuration on the
same machine:

```bash
.conda/dev/bin/python -m bench.suite run --config bench/configs/cpu.json \
    --output bench/results/cpu-candidate.json --require-all
.conda/dev/bin/python -m bench.suite compare \
    bench/results/cpu-baseline.json bench/results/cpu-candidate.json \
    --threshold 0.03 --output bench/results/cpu-comparison.json
```

The comparison uses median wall time. A slowdown greater than 3% fails the default
gate, matching [CONTRIBUTING.md](../CONTRIBUTING.md); any accepted regression needs
a documented justification. Missing cases, changed workloads, unsuccessful cases
and incompatible provenance must not be treated as passing performance results.
The Git revision is expected to change between baseline and candidate.
The extension hash can also change, and so can the cores a job was given (`cpu_affinity`: only their number is compared), the kernel patch level, and the CMake project file hash and build-package versions (the compiler flags, compiler versions and BLAS libraries are still compared). Changes to the benchmark runner itself,
dependencies, hardware, model/fixture hashes or recorded build/runtime settings
make the reports incomparable; establish a new baseline after those changes.
On a cluster, `scripts/cluster/merged_gate.slurm` (stage `bench`) does this in one job: it runs
`bench/configs/cuda.json` on the candidate, installs `BASE` (default `origin/main`) from `build/gate-base` into
the same venv, runs the same config with the candidate's harness (so the runner hash matches), compares, and
reinstalls the candidate.
Both reports must be finalized and contain every case in their recorded workload
manifest, with complete provenance. Two interrupted runs containing the same
partial subset are not a valid comparison.

Inspect raw samples and rerun noisy cases before concluding that a small change is
a regression or an improvement. The threshold is a project policy, not a
statistical-significance test. Do not select only the fastest repetition or combine
results from different hardware into one apparent speedup.

## Controlled CPU timing gate

The [issue 45 driver comparison](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/issue-45-cpu-2026-11-20/README.md)
records 1,000- and 100,000-atom MD and relaxation timings, atom-steps/s and process peaks.

The 3% limit for a CPU change is only meaningful when the base and the candidate are built and timed in the same
job, on an idle node, with the threads pinned, interleaved so that drift hits both alike. One command does that
(on BlueBEAR; the site-specific lines are at the top of the script):

```bash
sbatch --export=ALL,BASE=<worktree or git ref>,CAND=<worktree or git ref> scripts/cluster/cpu_gate.slurm
```

`CAND` defaults to the directory `sbatch` runs from and `BASE` to `origin/main`. A worktree is built in place (its
own `.venv-cluster`, CPU-only build in `build/cpu`); a git ref gets a detached worktree and a venv made from
`REQS`, a pip requirements file. The job needs an exclusive node (`--exclusive`; the script sets it, with one
socket pinned by `numactl --cpunodebind=0 --membind=0`, `OMP_PLACES=cores` and `OMP_PROC_BIND=close`). Cases with
more threads than a socket has cores (the 64-thread sweep point) run on the whole node. Other variables: `CONFIGS`
(colon-separated names in `bench/configs/`), `ROUNDS` (3 or more), `THRESHOLD`, `ONLY` and `SKIP` (regular
expressions on case names), `MODEL`, `OUT`, `REQUIRE_CONTROLLED=1`, `PREPARE_ONLY=1`; the header of the script lists
them all. `BASE=CAND` times one build against itself and measures the noise of the node.

`bench/cpu_gate.py` does the timing. For every case it starts a fresh interpreter per build and round
(`bench.suite`'s worker, so the cases, the accuracy check, the provenance and the report schema are the suite's),
running the two builds in alternating order, `ROUNDS` times over. The accuracy oracle runs in round 1 only; later
rounds check that the output is finite and repeats bitwise. Likewise only round 1 runs the per-op profile pass
after its timed samples (see "Results and optional capabilities"; a build without the engine's time record stores
`null`, `TM_BENCH_PROFILE_CALLS=0` skips it), so each report keeps round 1's `profile`. It writes into `OUT` (default `build/cpu-gate/<job>` of the candidate checkout):

| File | Content |
|---|---|
| `base.json`, `cand.json` | one `bench.suite` report per build; `timing.round_medians_seconds` holds every round's median and `timing.median_seconds` is their median |
| `compare.json` | `bench.suite compare` of the two, with the noise rule below |
| `table.txt`, `table.md` | per case: base and candidate median (ms), the spread of the round medians, the change, the verdict, flags |
| `gate.json` | verdict, regressions, inconclusive and incomparable cases, the cases too noisy to gate on, whether both sides are the same binary, whether the run was controlled |
| `runs.jsonl`, `environment.txt` | one line per worker run; the node and the two revisions |

The exit status is 0 only when every case passes.

Cases (`bench/configs/`, all CPU, synthetic 16x0e+16x1o model with diamond-lattice cells of 8 r^3 atoms; the first
four files make the default `CONFIGS`):

| Config | Cases |
|---|---|
| `cpu.json` | the 23 existing one-thread cases (fp64, 8 to 1000 atoms, variants, e2e, ASE, neighbour lists) |
| `cpu-fp32.json` | fp32 twins of the main graph cases (8, 64, 216, 512, 1000 atoms, one thread) |
| `cpu-16t.json` | 16 threads, fp64 and fp32, at 64, 216, 512, 1000 and 10648 atoms (the nearest cubes to the 40 / 135 / 320 / 1080 / 10985 atoms of the SrTiO3 baseline table) |
| `cpu-sweep.json` | thread sweep 1, 2, 4, 8, 16, 32, 64 at 1000 atoms, fp64 and fp32 |
| `cpu-large.json` | one 97336-atom case, 16 threads, fp32 (no accuracy oracle: `"validate": "repeat"`) |
| `cpu-real.json` | the SrTiO3 matrix of the roadmap's baseline table for a real checkpoint, see below |

**A real checkpoint.** `cpu-real.json` holds 40 / 135 / 320 / 1080 / 10985-atom cubic SrTiO3 cells (a = 3.905 A,
rattled by 0.02 A, `"kind": "perovskite"`), fp64 and fp32 at 1 and 16 threads, plus the thread sweep at 1080 atoms.
It needs a model with Sr, Ti and O, so pass one with `--model`/`MODEL` (the file is never downloaded; MACE-OMAT-0
medium exported as `omat.tmace`, or a trusted checkpoint):

```bash
sbatch --export=ALL,BASE=<base>,CAND=<cand>,CONFIGS=cpu-real,MODEL=/path/to/omat.tmace scripts/cluster/cpu_gate.slurm
```

Without a model the `perovskite` cases are skipped and the gate reports them as incomparable. With a program the
accuracy reference of a `"validate": "oracle"` case is the exact-radial CPU path of the same program; cases above
320 atoms use `"validate": "repeat"`. Use `ONLY='real-(40|320)-t16'` for a subset.

**Reading the table.** Verdicts, per case:

- `pass`: the candidate's median is within the threshold of the base's, or faster.
- `regression`: more than 3% slower and every candidate round slower than every base round (for 3 + 3 rounds a
  one-sided permutation test at p = 1/20).
- `inconclusive`: more than 3% slower but the rounds overlap. Neither a pass nor a failure: rerun that case with
  more rounds (`ROUNDS=5 ONLY=<case>`) before concluding anything. The gate's exit status is not 0.
- `incomparable`: a case missing, failed or changed, or provenance that differs (as for any `compare`).

Flags: `noisy` marks a case whose round medians spread by more than the threshold on either side
((max - min) / median): too noisy to gate a 3% limit on. It is still compared, but a pass on such a case says little.
`uncontrolled` marks a case whose run reported a problem (next paragraph). `gate.json` lists the flagged cases as `spread_flagged_cases`. When the base and
candidate are the same binary, any case whose change exceeds the threshold is listed under `too_noisy_cases`: two
runs of one build must agree within 3% on every case that is used to gate.

The rule is in `bench.suite.compare_reports`, so `python -m bench.suite compare base.json cand.json` applies it to
any two reports that carry round medians (those of `cpu_gate.py`); `--strict` restores the plain median rule, and
reports of a single process per case (`bench.suite run`) always use it. The within-process `mad_seconds` of one
worker does not decide anything: it cannot see the variation between processes (memory layout, page placement),
which is the main source of noise between two builds.

The two-mode 40-atom call seen before #297 (fp64 4.58 or 4.9 ms, fp32 2.72 or 2.90 ms at 16 threads, one mode per
process) was caused by the unaligned arena and tables. It is not present on main: fresh processes at 40 atoms agree
within 0.2-1.5% (#286, `baselines/cpu-small-systems-2026-11/small-systems.md`). `TM_ALIGN=0` brings the two modes back
(fp64 4.22 or 4.36 ms; with `TM_CONV_RECV=0` as well, 4.57 or 4.97 ms), so to test the noise handling of a gate, or a
change that touches the arena, time the small cases over many fresh processes with that switch. The noisy-case list of
the #283 baseline (`baselines/icelake-cpu-controlled-2026-11/manifest.json`) was recorded before #297 and still lists
the 40-atom cases.

**Environment checks.** Linux CPU workers record `environment_check` (and the report a `controlled` flag): threads
above 1 with `OMP_PROC_BIND` unset or false, or `OMP_PLACES` unset; more threads than allowed CPUs; no
restriction to part of the node (no `numactl`/`taskset`) for a case that needs less than half of it; and other
processes using more than half a core, measured from the node's `/proc/stat` busy time minus the worker's own CPU
time, over 0.5 s before the timed calls and over the timed calls themselves. (The 1-minute load average is recorded
but does not decide: it still holds the previous case's threads when cases run back to back.) A controlled
report needs successful pinning and load checks for every measured case, including every interleaved round.
`bench.suite run --require-controlled` fails when that evidence is missing or a check reports a problem.
`compare --require-controlled`, `REQUIRE_CONTROLLED=1` and `cpu_gate.py --require-controlled` make such cases
incomparable. Ordinary comparisons remain available for historical reports and platforms without these checks.

`TM_BENCH_ENGINE_ROOT` (the checkout whose git revision and build provenance are recorded) is how one harness
measures two builds so that their reports carry the same runner hash; `TM_BENCH_VALIDATE=repeat` skips the accuracy
oracle of every case. Both are set by `cpu_gate.py`.

**Recording a baseline.** Run the gate with `BASE=CAND` on an exclusive node, check `gate.json` (`controlled`,
`too_noisy_cases`), and archive `base.json` as the reference together with a manifest under
`bench/baselines/<set>/` of the data store (node, job, revision, build hashes, configs); keep the files small. The set recorded for
#283 is described in [baselines/README.md](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/README.md). A later candidate is gated against it with
`python -m bench.suite compare <set>/base.json <candidate>.json` only if both come from the same node type and build
settings; otherwise rerun the base in the same job, which is what the gate script is for.

## Results and optional capabilities

The JSON report preserves per-sample seconds, median/minimum/p95 seconds,
median absolute deviation, atom-steps/s and systems/s, accuracy results, peak
memory, workload configuration and provenance. It also reports setup and first
call latency separately. Atom throughput counts all atoms in the batch for one
completed call. For neighbor-only cases, it describes neighbor construction
throughput, not model inference. Peak process memory includes Python, dependencies
and model preparation; the final peak also includes the accuracy oracle. The
report preserves a separate peak measured before validation. These figures are
not the incremental memory cost of one inference. CUDA reports device-wide used
memory snapshots and Torch allocator peaks separately: the snapshots include
other processes and are not a process peak, while Torch counters omit the native
engine's CUDA allocations.

Synthetic and checkpoint models are checked against the mace-torch fp64 public
model API, using an independently constructed graph. The reference is for
validation and is not timed as a competing implementation. Exported `.tmace`
programs use TurboMACE's CPU exact mode as a parity reference, which does not
independently validate the exported model. Neighbor cases compare edge sets
between the native and vesin backends. Absolute default tolerances are:

| Mode | Energy, eV/atom | Force, eV/Å | Stress, eV/Å³ |
|---|---:|---:|---:|
| fp64 exact | 1e-10 | 1e-9 | 1e-10 |
| fp64 spline | 1e-6 | 1e-5 | 1e-6 |
| fp32 | 2e-5 | 2e-4 | 2e-5 |

Only requested outputs are checked, and stress is checked for fully periodic
systems. A case can explicitly override tolerances, which changes its identifier.
Each report records the achieved errors and tolerances; an accuracy failure makes
that case an error even if timing completed.
Some wider or density-model fixtures explicitly tighten `spline_tol` to meet these
same accuracy targets. Preserve this interpolation setting when reproducing them.

CPU cases also carry a `profile`: after the timed samples (which stay unprofiled) the worker makes three
more calls with the engine's time record on (`--profile-calls N`, 0 for none) and stores per-call means of
every stage (graph, prepare, geometry, plan, harmonics, halo, energy, zero_grad, dE_dvec, forces, virial),
every op's forward and backward time, the engine's own call time, the call's wall time measured in Python
and `coverage`, the recorded stages and ops over that wall time (the rest is Python, binding and output
allocation). Other devices store `null`. `TM_PROFILE` itself is still refused in benchmark runs. The CPU gate
(`bench/cpu_gate.py`) runs this pass in its first round only.

Case statuses distinguish `success`, `skipped`, `error` and `timeout`. Optional
features can be skipped when unavailable. Use `--require-all` for a complete
baseline or regression run; otherwise a successful command can still contain
skipped cases. Errors and timeouts fail the run. Accuracy checks must pass before
a timing is eligible for a successful performance comparison.
A run with no successful cases also fails. Each case gets a fresh process with
thread limits set before numerical libraries load, and the report is saved after
each case so completed results survive a later failure.

The default development environment is CPU-only. CUDA benchmarks require a CUDA
build, a compatible driver/GPU and a CUDA-enabled PyTorch installation. Install
torch-sim separately to run its optional cases. Do not interpret unavailable CUDA
or torch-sim cases as evidence that those paths passed. Use a dedicated GPU job
and preserve its allocation details alongside the report.

## Comparison benchmarks against other MACE implementations

`bench.suite` is the regression gate for TurboMACE itself. Two standalone scripts answer the user-facing
question "how much faster than mace-torch?": they time the other implementations the way a user calls them, on
the same weights and structures, over a series of cell sizes, and print the result as a multiple of the baseline
and as throughput in atom-steps/s (`--metric speedup|atom-steps|both`; `--plot file.png` needs matplotlib;
`--output file.json` keeps every number, the agreement with the baseline and the environment).

Both default to a seeded synthetic 128-channel model (`--model synthetic:small|medium|large`, no download) or take
a pickled mace-torch model (`--model path/to/model.model`, a trusted local file). Structures are rattled diamond
cells of about the requested atom counts with up to three elements; every step displaces the atoms slightly and
evaluates energy, forces and stress (stress only for periodic cells). The random displacements are drawn before
each step's clock starts (#108: drawing them took about 40 ns per atom, 4 ms of a 210 ms call at 102k atoms). Tools are written `name[:device[:precision]]`
with device `cpu` or `gpu` (CUDA if present, else the Apple GPU, fp32).

**Serial speedup** (`bench/compare_serial.py`): one structure per call through ASE calculators, mace-torch as the
baseline, with symmetrix-xl and TurboMACE (CPU, and GPU where available).

```bash
python -m bench.compare_serial                                  # 8-1728 atoms, every tool that is installed
python -m bench.compare_serial --model my.model --sizes 64,216,512,1000,2000 \
    --tools mace:cpu,symmetrix:cpu,turbomace:cpu,turbomace:gpu --metric speedup --plot bench/results/serial.png
```

**Batching** (`bench/compare_batched.py`): `B` cells per call, over cell sizes x batch sizes. `mace-torchsim` is
mace-torch through torch-sim's `MaceTorchSimModel` (the baseline: speedups are multiples of batched mace-torch;
`--baseline mace-serial` gives multiples of serial mace-torch), compared with `turbomace-torchsim`,
TurboMACE's native batched `compute([atoms, ...])` (`turbomace-batch`) and serial loops of both.
Each successful comparison records the largest energy difference per atom, force-component difference
in eV/Å and stress-component difference in eV/Å³ over the unperturbed batch. Each output must contain
one energy and stress tensor per cell and one three-component force per atom.

```bash
python -m bench.compare_batched --sizes 8,64,216 --batches 1,2,4,8,16,32
python -m bench.compare_batched --device gpu --sizes 64 --batches 1,8,64,256 --metric atom-steps --plot bench/results/batched.png
```

To measure capacity over 100 consecutive NVE steps with a configured cluster package, run

```bash
python -m bench.plan.capacity --package tm --md-steps 100 --out C1-md-tm.jsonl
```

Each fresh probe draws Maxwell–Boltzmann momenta at 300 K with seed 0, evaluates the initial forces,
and takes 100 velocity-Verlet steps of 0.5 fs in the fixed cell. It checks energy, forces and stress
at the initial configuration and every new position. A passing probe therefore has 101 evaluations.
`md_steps_completed` counts full integration steps. `failed_step` is zero for the initial evaluation
and one-based during integration. Failures outside the trajectory have no step number. The MD
atom-steps/s measurement includes integration and validation after the initial evaluation.
`ms_per_call` measures the final E/F/S evaluation. Use bounds from the same workload when resuming
with `--known-ok` or `--known-bad`. The default capacity workload remains three jittered calls.
As the search grows, it advances the requested size even when two requests map to the same supercell.
If the search reaches `--max-atoms` before finding an allocation failure, the largest measured size is a
lower bound on capacity.

The simulation benchmarks use `MD(model, ...).run(structures, ...)` and
`Relaxation(model, ...).run(structures, ...)`; their CLI options are unchanged. Configuration settings belong
in the constructor, while temperature, steps, relaxation tolerance and result/statistics controls belong in
`run()`. Reusing a configuration starts independent dynamics or optimiser history. Refactor qualification
reports are under `bench/baselines/simulation-objects-2026-11/`.

For a small correctness check on Apple Silicon, run both native backends with the bundled model:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q \
    tests/test_simulation_objects.py -k native_simulation_object_reuse -o junit_family=xunit1 \
    --junitxml=bench/baselines/simulation-objects-2026-11/macos-native-reuse.xml
```

The two CPU cases use fp64 and the two Metal cases use fp32 for force evaluation. At this small
batch size the default Metal driver keeps its integration or optimiser state on the host.
Each reused driver runs a different-sized structure before evaluating a three-step, nine-atom batch.
The check compares final energies, forces and positions with a fresh driver, re-evaluates the final
structures with fp64 CPU forces,
and checks MD trajectories and per-run counters. The XML records the backend, precision, host,
PyTorch version and counters. A full macOS result has four passing cases. A build without Metal
skips the two Metal cases. Timing comparisons continue to use the archived benchmark workloads above.

Because the nine-atom batch is below the size at which Metal moves the integration and optimiser state to
`mps`, a second run sets `TM_METAL_STATE=mps` to put the float32 device state through the same checks:

```sh
TM_METAL_STATE=mps OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q \
    tests/test_simulation_objects.py -k "native_simulation_object_reuse and metal" -o junit_family=xunit1 \
    --junitxml=bench/baselines/simulation-objects-2026-11/macos-native-reuse-mps-state.xml
```

Both reports were recorded on an M1 Max (macOS 27.2, PyTorch 2.14.1) on 28 November 2026 (#484). The
first has four passing cases and the second two. The MD and relaxation counters are the same as those of a
fresh driver on each backend.

The MD and relaxation comparison drivers warm each measured engine before starting its clock. Torch-sim runs an
untimed force evaluation on the same adapter and synchronises CUDA. ASE evaluates forces on the same calculator
and clears its cached properties, so the first timed configuration is evaluated again. Warm-up covers every
element in the timed set. Earlier archived driver timings can include cold reference engines (#496).

**Relaxation** (`bench/compare_relax.py`): `turbomace.relax` against torch-sim's `optimize` driving `TorchSimModel`, using
torch-sim's public API only. Both use the same model, optimiser (FIRE, L-BFGS and BFGS; torch-sim has no FIRE 2.0 or
ABC-FIRE), cell treatment and `fmax`.

- **Sets:** rattled, strained supercells (`--set strained`), or raw AIRSS starts (`--set airss --airss-dir`).
- **Accuracy:** every final structure from both tools is re-evaluated with a fresh calculator. That gives:
  - the converged count, by one rule for both tools;
  - |ΔE|/atom (mean, max);
  - the number of structures ending in a different minimum (>1 meV/atom);
  - the largest cell-length difference.
- **Sweeps:** `--refill eager,auto,0.5` and `--max-atoms` (use `--tools turbomace` to skip torch-sim).

```bash
python -m bench.compare_relax --model synthetic:small --count 32 --optimizers lbfgs,fire
python -m bench.compare_relax --model macemh1model --head matpes_r2scan --set airss \
    --airss-dir path/to/airss_structures --count 600 --device gpu --precision fp32
```

**Relaxation against size** (`bench/sweep_relax.py`): MgO supercells of 8-1728 atoms (about `--total-atoms` atoms
per size), `turbomace.relax` (refill policies × batching modes) against torch-sim + TurboMACE, torch-sim +
mace-torch and ASE + mace-torch, in seconds per structure. `--mixed` puts all sizes into one shuffled queue;
`--batching auto@N` sets `serial_atoms=N`. Rows report the fitted step time (`step_ms_fixed`, `step_us_per_atom`)
and the median refill cost. `scripts/cluster/relax_sweep.slurm` (A100, `STAGES=` selects stages) and
`relax_sweep_cpu.slurm` run the sweeps used in `archive/PERF_NOTES-2026-10.md`.

```bash
python -m bench.sweep_relax --model build/models/mace-omat-0-medium.model --device gpu --precision fp32 \
    --tools turbomace --refill eager,auto,0.5 --max-atoms 4096 --total-atoms 32768
```

**Molecular dynamics** (`bench/compare_md.py`, `bench/sweep_md.py`): `turbomace.md` against torch-sim's `integrate`
driving `TorchSimModel` and ASE's `VelocityVerlet` / `Langevin` / `Bussi` driving `TurboMACECalculator`, through their
public APIs, with the same model, ensemble, temperature, time step and steps. ASE runs one structure at a time, so it
only runs the first `--slow-count` structures; speedups compare seconds per structure.

- **`compare_md`** (strained or AIRSS sets, `--ensembles nve,nvt_langevin,nvt_bussi`, `--max-atoms` sweep):
  - speed: wall time, atom-steps/s, ms per step, host syncs per step, neighbour-list rebuilds;
  - NVE: energy drift per atom per ps and its RMS fluctuation, and the position and energy difference from ASE's
    `VelocityVerlet` after 100 steps from the same start (deterministic: round-off only);
  - NVT: mean temperature against the target, and the final potential energy per atom averaged over the structures,
    compared between tools in units of the combined standard error (`dEpot_sigma`).
- **`sweep_md`** (MgO supercells of 8-1728 atoms, `--large` for 4096-13824): seconds per structure per 1000 steps and
  atom-steps/s for `turbomace`, `turbomace-torchsim`, `mace-torchsim`, `turbomace-ase` and `mace-ase`, plus
  `turbomace` variants: `--max-atoms`, `--log-interval`, `--skin` and `--serial` (one structure at a time).
- `diagnose_md_thermostat` reports temperatures, centre-of-mass energy and net force for Bussi and Langevin.
  It bins each walker's kinetic energy by the deciles of its canonical distribution using the degrees of freedom
  for that run. It also reports autocorrelation-adjusted kinetic and potential energy samples per wall second
  over the second half of each run. This estimate uses equally spaced frames and requires at least two
  from each walker. For a short CPU check, use
  `python -m bench.diagnose_md_thermostat --device cpu --count 4 --case 'no fix_com' --max-steps 30 --output smoke.json`.
  Use a longer equilibrated run to assess the distribution.
- `sbatch --account=<project> --export=ALL,TM_ENV=<python env> scripts/cluster/md_gpu.slurm` runs the MD tests and both scripts
  on an A100 at fp64 and fp32 (`TM_ENV`: an environment with torch, ase, mace-torch, torch-sim and TurboMACE).

For repeated A100 comparisons, set `TM_BENCH_REPEATS` in the Slurm export for
`md_gpu.slurm`, `relax_gpu.slurm` or `relax_sweep.slurm`. For example, submit
`sbatch --account=<project> --export=ALL,TM_ENV=<python env>,TM_BENCH_REPEATS=3 scripts/cluster/md_gpu.slurm`
on an idle allocation with enough wall time for three runs. Setup and enabled tests run once. Each repeat
starts a fresh driver process. A single run keeps its usual filename. Multiple runs create
`bench/results/<workload>-<job-id>/<workload>-<job-id>-r1.json`, `-r2.json` and so on.
A new submission with the same workload and job ID stops if that directory already exists.
Archive the raw files and their manifest, then use `python -m bench.repeat_stats` for their median and spread.

**Publishing results** (`bench/report.py`): archive the JSONs of a set of runs with a `manifest.json` in
the data store's `bench/baselines/<set>/` (see its `bench/baselines/README.md`); a set that the docs publish is also
copied to `tests/fixtures/benchmarks/<set>/`, which is where the defaults below point and what `--check` (run by the
test suite) reads. `python -m bench.report --set <dir>` regenerates
`docs/_generated/benchmarks.md` (included by `docs/performance.md`), the plots in
`docs/_static/benchmarks/` and the README block between the `benchmarks:start` and `benchmarks:end` markers.
The CPU engine tables come from one set per CPU type (`--cpu-set`, repeatable; default the Ice Lake, Sapphire
Rapids and Emerald Rapids sets `tests/fixtures/benchmarks/*-cpu-controlled-2026-11-15/`): one directory per run of
`scripts/cluster/cpu_gate.slurm` with its `base.json`, and a `manifest.json` that names the runs, the ISA module of
each (`modules`), the run of the main table (`table_run`), the `radial="exact"` run (`exact_run`) and an optional
`reference` report of an earlier set to compare with. A set that is absent gives no figures and a sentence that it
follows. They become `docs/_generated/cpu.md` (included by `docs/performance.md`, "CPU engine") and the CPU table at
the end of the README block. `--codes-set` (rows of the comparison with other codes) gives
`docs/_generated/cpu_codes.md`, `--dispersion-set` the dispersion table `docs/_generated/cpu_dispersion.md`, and
`--cpu-relax` replaces the CPU rows of the relax/MD set. `--check` fails if the committed tables do not match the archives.

```bash
python -m bench.compare_md --model synthetic:small --count 16 --steps 200
python -m bench.sweep_md --model build/models/mace-omat-0-medium.model --device gpu --precision fp32 --large
```

Notes for reading the numbers:

* mace-torch cannot run on the Apple GPU (its model casts energies to float64), so on a Mac its tools use the CPU
  and the GPU speedups are TurboMACE-on-Metal over mace-torch-on-CPU. Of the symmetrix builds, only Symmetrix-XL built from
  source on macOS has a Metal backend (`symmetrix:gpu`; keep it in its own virtual environment with TurboMACE built into
  it, as in `bench/baselines/m1max-2026-11-17/`).
* symmetrix needs its Python package and `symmetrix_extract_mace`. The comparison caches each successful JSON
  export by checkpoint contents, requested elements, extractor contents and package versions. Its
  fast kernels are compiled at run time with `$CXX`; Apple clang cannot compile them, so a Homebrew `g++` is used
  when `CXX` is unset. Set `--threads` to match across tools.
* The TurboMACE tools each get their own engine so that one tool's systems do not evict another's cached neighbour
  graph (engines can be shared safely: all front ends draw graph versions from one process-wide counter).
* The calculators' own neighbour handling is included (TurboMACE and symmetrix reuse a Verlet skin; mace-torch builds a
  list every step), as in MD. Timings on a busy laptop vary by up to 2x: use more `--steps` and compare minima.


For experimental HIP runtime compilation and graph replay, preserve a generic reference and require positive optional dispatch/replay counters. Compare identical hardware, model, outputs and streams with unchanged accuracy/3% gates; record wall time, atom-steps/s, peak native/Torch/host memory and cold preparation separately. Include cold/warm cache, topology/output changes, caller-stream lifetimes and failure recovery. Local build/fault tests are not GPU benchmark evidence; see [runtime preparation](../docs/guide/hip-runtime-preparation.md).
