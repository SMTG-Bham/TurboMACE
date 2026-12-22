# Reproducible benchmarks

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

Keep stdout JSONL and stderr logs. The first record includes the supplied
revision and hashes of the files actually loaded. Check them before comparing.
Use a separate process per section to reproduce the element history and keep
profiling separate from timing. Inspect every error record and the exit status.
These workload measurements complement the matched-build `bench.suite compare`
gate for engine changes.

Use [the fp32 spline cases](configs/cuda_spline_alignment.json) with the
same full r2SCAN export for both runs. Check the
[alignment comparison](baselines/spline-row-alignment.md) for timings
and the memory budget test.

Use [the B200 fp32 cases](configs/cuda_medium_pair.json) with a 128-channel
MPA-0 style `.tmace` program. The [paired convolution comparison](baselines/b200-medium-pair.md)
includes the two control sizes and describes the additional single-element test.
Use [the crossover cases](configs/cuda_pair_crossover.json) to check the
[lower B200 boundary](baselines/b200-pair-crossover.md) on single cells
and batches of 216-atom cells.

Use the [CPU convolution backward cases](configs/cpu_conv_backward.json)
with `--model` and a Sr/Ti/O checkpoint. The [AVX-512 comparison](baselines/cpu-conv-backward-avx512.md)
records the build flags, elapsed times, peak memory and the 3% gate.
The [angular gradient reduction](baselines/cpu-angular-sums.md) uses both
this workload and the single-element silicon cases.
Use the same two suites for [direct harmonic reads](baselines/cpu-direct-harmonics.md).

For exporter compaction, use the same checkpoint and head at both revisions.
Record file sizes and [verify the index remapping](../proofs/README.md) on
the original export. Compare both files on one engine build and report
steady-state timing separately from storage savings.
For `--merge-symcon`, use the normally compacted program as the control.
Report the mode, stored weight and coupling counts, and maximum differences
in energy per atom, force components and stress components.

For the [MP-0 radial comparison](baselines/cuda-radial-prefix.md), run
[`cuda_zero_projection_exact.json`](configs/cuda_zero_projection_exact.json)
with `--model mp0_medium.tmace --require-all` on both loaders. Keep the
full export and the same native build on each GPU.

For the [spline layout comparison](baselines/cuda-spline-prefix.md), use
[`cuda_zero_projection_spline.json`](configs/cuda_zero_projection_spline.json)
on the same MP-0 medium file. Check the grid and stored bytes separately
with `TM_DEBUG=1`. Larger L2 caches can keep the full layout.

Use the same matrix for the [shared angular projection](baselines/cuda-edge-pullback.md).
The 64-atom case is a control. In a separate debug run check for
`shared angular projection` at 216, 512 and 1,000 atoms. Profile the
backward convolutions and final force and stress pass together.

For `--elements 1 8`, run [the exact CUDA matrix](configs/single_element_exact_cuda.json)
with `--model ho.tmace` on both loaders. The bulk fixture samples H and O
from that file. See the [two-element comparison](baselines/binary-exact-cuda.md).

For `--single-element 14`, compare loaders on the same restricted file using
[`single_element_cpu.json`](configs/single_element_cpu.json) or
[`single_element_exact_cuda.json`](configs/single_element_exact_cuda.json).
The CUDA cases use exact radial evaluation on cached graphs with 64,
216 and 512 atoms in fp32 and fp64. Pass `--model silicon.tmace` and
`--require-all` to both runs. See the
[pinned CPU measurements and paired GPU checks](baselines/single-element-cpu.md)
and the [exact CUDA comparison](baselines/single-element-exact-cuda.md).

For `--factor-symcon`, keep the merge setting identical. Compare
[shared product counts, contraction profiles and full-call times](baselines/moment-factoring.md).
The two programs have distinct hashes, so the same-input engine regression
gate cannot compare the two exports directly.

For CUDA forward calibration, compare a fresh default model with a separate
`TurboMACECalculator` after `autotune(atoms, refresh=True)`. Record the returned
schedule and calibration time separately. Measure repeated and moving frames
with identical skin settings. Include an untuned build control, odd atom counts,
changed graph densities and a return to the original graph. Profile outside
timing and verify the schedule in the `TM_DEBUG=1` log. Check which list is
active in each timing window. On a stationary structure, the switch may be
as early as call 16 or as late as call 256.
Check the fallback to the longer list after a displacement. Include incomplete
512-row tiles for `reuse` and rattled structures to test the factored kernels.
Record first and subsequent cache hits separately with the same saved schedule.
Retain `screen_calls` (16 or 32), `confirmation_ms` and `pruned_calls`.
Count how many pairs were needed and use fresh frames for the independent
comparison. Only complete samples have screening medians.
The calibration thresholds do not change the 3% regression gate.
See the [adaptive screening comparisons](baselines/cuda-adaptive-2026-12-18/README.md)
for fresh searches, cache hits and repeat runs.
The [CUDA calibration results](baselines/cuda-autotune-2026-12-18/README.md)
include a trajectory replay script, time to recover the search cost and
controlled comparisons on the RTX 3060, A100 and B200.

For a CUDA forward split that exceeds the shared memory limit, use
`TM_FWD_J=1` as the working control. Record the per-block limit, precision,
channels per lane and output width. Check the switch in a separate debug run.

For CUDA resident inputs, time host and device positions separately. Include a stream change and replace the pinned input while leaving the device storage in place. Compare energy, forces and virial with `TM_STATIC_IO=0`.

Compare short CUDA force and virial calls with the default, `TM_TAIL_FUSE=1` and `TM_TAIL_FUSE=0` in separate processes. Include a graph with a row longer than 64 edges and a graph above 4,096 edges.

For [six-pair CUDA preparation](baselines/cuda-six-pair-929.md),
separate the first cache write from subsequent model loads. Compare
first evaluations on the same structures with the same kernel cache.

For the [moving CUDA comparison](baselines/cuda-round44-929.md), keep
the order of structures fixed. Report the first call after changing
species separately from warm calls. Use the same frames and requested
outputs for both calculators. Include ASE list rebuilds and time the
native resident graph independently. For MPA-0 mixed, profile the second
receiver on both sides of 2,048 atoms and include a batch of small cells
with the same total atom count.

For the CUDA minimum-stretch experiment (#960), build the standalone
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

Review [the A100 and B200 measurements](baselines/skin-stretch-960.md)
before enabling a new rule. Ordinary NPT saw no reliable gain.
`--batch N --reps 3,3,3` runs larger batches, `compress` and `anneal`
are variable-cell runs without imposed motion, and `--widen` lifts the
8-system and 2,048-atom watch limits for measurement only; see
[larger batches](baselines/b200-stretch-batches-1025.md).

`bench/local_update_breakeven.py` compares `prepare_local_updates`
with a resident full graph of the same reach for different mobile-site
distributions, and reports the break-even call count; see
[local-update break-even](baselines/b200-local-breakeven-1025.md).

`bench/first_md.py` times the first native NVE trajectory in fresh
processes for two model instances in turn, with the kernel cache warm on
the home filesystem, warm on local disk, empty, or empty with the CUDA
driver cache disabled; see [first MD](baselines/b200-first-md-1025.md).

`bench/auto_list_displacement.py` compares the automatic `compute(atoms)`
neighbour list with `skin=0` under larger random-walk and jitter steps; see
[larger displacements](baselines/b200-auto-list-displacement-1025.md).

For [portable CUDA changes](baselines/b200-portable-929.md), compare
automatic and explicit ASE skins on moving coordinates. Include a stream
switch, a cell change and a return to Si after BaTiO₃. Keep the native
resident graph results separate.

For the [B200 regression checks](baselines/b200-recovery-929.md), use
the same compiler settings and report packed and default timings separately.
Warm through automatic list shortening before measuring steady state.

For [B200 density and fp64 basis measurements](baselines/b200-density-929.md),
compare the same MPA-0 export across moving ASE and native calls. Include
both sides of the small-list transition and keep the displacement amplitude
fixed within each comparison.

For the [CUDA projection comparison](baselines/b200-projection-929.md), use
the same MP-0 medium export in both processes. Set `TM_REPEATED_MP0` to its
path for `tests/backends/cuda/test_zero_projection.py`. Include MPA-0 and
fp64 as controls. Measure the native evaluator and ASE separately.

For the [B200 tensor-core comparison](baselines/b200-tensor-929.md),
measure the fp32 default and `TM_LIN_TC=3` in separate processes with
the same model, frames and outputs. Report the native evaluator and ASE
calculator separately. Identify the comparison precision explicitly.

For [large repeated motifs](baselines/b200-general-877.md), compare
matching host-returning calls. Report both periodic and independently
displaced controls, and record the full and reduced atom counts.

Compare [complete NVE integrations](baselines/b200-drivers-893.md)
separately from [fixed-cell calls](baselines/b200-fixed-880.md) and
[large trajectory replay](baselines/b200-large-final-893.md).
Report first and subsequent integrations independently and preserve
all rebuilds in the timed sequence.

For [SM100 NVT timings](baselines/b200-nvt-893.md), compare the default
with `TM_MD_NVT_TUNE=0` using identical seeded initial states. Record
the thermostat, temperature, log interval, skin, rebuilds and replays.
`bench md-schedule` forces the schedule for
[other thermostats and timesteps](baselines/b200-md-schedule-1025.md),
NVE included, with one warmed driver per arm.

For [SM100 NVE timings](baselines/b200-auto-893.md), compare
`TM_MD_NVE_TUNE=0` against the unset default using the same initial
state. Report the ASE comparator separately from the native driver.

See [the B200 trajectory study](baselines/b200-trajectory-880.md) for
physical MD replay, independent structures, the moving and first-call
matrices, and mace-torch validation. Report mean time including rebuilds
on physical trajectories and retain setup costs for static defects.

See [first calls and independent inputs](baselines/b200-startup-882.md)
for SM100 measurements. Benchmark a new size before timing repeated
frames and keep the same requested properties on both evaluators.

For direct CUDA calls, compare omitted skin with explicit zero on the same
moving and unrelated inputs. Separate first calls from verified reuse.
See the [B200 measurements](baselines/b200-auto-skin-880.md).
With the standalone extension on `PYTHONPATH`, run
`turbomace bench omitted-pairs --validate` before
`turbomace bench omitted-pairs mpa0.tmace mixed silicon.npz`.
For [sparse omitted-pair checks](baselines/b200-sparse-796.md), compare
against both automatic scheduling and a sweep of ordinary fixed widths.
`turbomace bench omitted-pairs --liquids MODEL.tmace DIR` writes the
[liquid trajectories](baselines/b200-liquid-omitted-1019.md) (Al, Cu, molten
NaCl and water; `--wrap` folds every frame into the cell).

## `turbomace bench <name>`

Every benchmark runs by name: `turbomace bench --list` lists them, with the devices and packages each needs, and
`turbomace bench <name> --help` shows its options. Arguments after the name go to the benchmark unchanged, except
the selector flags below.

| Name | Driver | Selector flags |
|---|---|---|
| `engine` | built in (`turbomace_doctor`): `turbomace bench engine MODEL.tmace` | |
| `crystal-auto`, `crystal-strain`, `crystal-locality`, `crystal-updates` | CUDA crystal and local-update studies | |
| `crystal-taylor` | experimental approximation study | |
| `suite` | `suite.py` (`run --config NAME`, `list`, `compare`, `qtb-water`); `suite hip ...` runs `hip.py` | a config name stands for `bench/configs/NAME.json` |
| `smoke` | `suite.py run --config smoke` (default `--output bench/results/smoke.json`) | |
| `cpu-gate`, `serial`, `batched`, `neighbors`, `memory`, `multi-gpu`, `capacity`, `pimd-ipi`, `qtb` | `cpu_gate.py`, `compare_serial.py`, `compare_batched.py`, `bench_neighbors.py`, `memory_breakdown.py`, `multi_gpu.py`, `plan/capacity.py`, `pimd_ipi.py`, `qtb_water.py` | |
| `cold-start`, `ase`, `export`, `lammps` | `cold_start.py` (fresh-process import, load, first and second call), `ase_overhead.py` (ASE calculator vs `compute()` vs the engine on small cells), `export_time.py` (`turbomace-export` time and size), `lammps_md.py` (`pair_style turbomace` NVE atom-steps/s) | `neighbors --device cpu`: the native list against ASE, vesin and matscipy |
| `md`, `relax` | `compare_md.py`, `compare_relax.py` | `--sweep`: `sweep_md.py`, `sweep_relax.py` |
| `collective-variables`, `umbrella-md` | `collective_variables.py`, `umbrella_md.py` | Collective variable costs and batched umbrella windows |
| `domain-staggered`, `md-skin-pilot`, `pimd-compact` | `domain_staggered.py`, `md_skin_pilot.py`, `pimd_compact.py` | CUDA. Staggered domains use four ranks and compact PIMD needs Triton. |
| `relax-subspace`, `relax-subspace-convergence` | `relax_subspace.py`, `relax_subspace_convergence.py` | Individual steps and full relaxations |
| `skin-ase-timing`, `skin-crossover`, `skin-trajectories` | `skin_ase_timing.py`, `skin_crossover.py`, `skin_trajectories.py` | Pass `MODEL.tmace BASELINE_PYTHON` where the second path contains `turbomace/neighbors.py`. |
| `skin-stretch`, `skin-stretch-driver` | `skin_stretch.py`, `skin_stretch_driver.py` | CUDA kernel (needs `nvcc`) and full MD driver |
| `committee-force-variance`, `committee-mean-folding` | `committee_force_variance.py`, `committee_mean_folding.py` | Variance takes no arguments. Folding takes `MODEL.tmace`. |
| `committee-trained-mean`, `committee-trained-readouts` | `committee_trained_mean.py`, `committee_trained_readouts.py` | Readouts take `MODEL.tmace DATA_DIR` and optionally `--all-readouts` and `--md`. |
| `dispersion` | `bench_dispersion.py` | `--host`: `dispersion_cpu.py` |
| `cg-reuse` | `cg_reuse.py` | `--sass`: `cg_reuse_sass.py` (two `TM_KERNEL_CACHE` directories, cuobjdump) |
| `polar` | `polar.py` | `--outputs`: `polar_outputs.py`; `--cpu`: `polar_cpu.py` |
| `phonons` | `phonon_frontends.py` | `--sweep`: `phonon_sweep.py` |
| `pimd` | `pimd.py` | `--multi-gpu`: `pimd_multi_gpu.py`; `--dispersion`: `pimd_dispersion.py` |
| `domain` | `domain/dd.py` | `--capacity`: `domain/cap_dd.py`; `--check`: `domain/check_energies.py` |
| [`quartic-validation`](baselines/b200-quartic-nve-780.md) | `quartic_validation.py` | `--model PATH --element Si --temperature 450 --seed 13107 --ps 96` compares the public driver with full-force controls. Use the same equilibrated start in every arm. |
| [`quartic-mts`](baselines/b200-quartic-transfer-780.md) | `quartic_mts.py` | `--experimental --model PATH --seed N --element Si`, also Ge and C. For C use `--sample-fs 8`. Use `--controls` for matched harmonic comparisons and `--mode cost` for force timings. See the [initial Si study](baselines/b200-quartic-mts-780.md) and [long Ge and fine C controls](baselines/b200-quartic-controls-780.md). |
| `gaudi` | `gaudi/ef_steps.py` (Gaudi2 card) | `--ab`: `gaudi/ab.py`; `--kernels`: `gaudi/kernel_times.py`; `--timeline`: `gaudi/host_timeline.py`; `--bundles`: `gaudi/bundles.py` |
| `gaudi-kernels` | `gaudi/e3_conv.py` (Gaudi2 card) | `--conv-bwd`: `gaudi/e3_conv_bwd.py`; `--radial`: `gaudi/e4_radial.py`; `--r1-radial`: `gaudi/e4_r1_radial.py`; `--python`: `gaudi/e1_python.py` |
| [`cuda-spline-tables`](baselines/b200-spline-tables-970.md) | `cuda_spline_tables.py` | `select`, `grow` or `host`, then `MODEL.tmace --sets 8 12 30 --precision fp32 fp64 --output OUT.json`. One process per case, run twice (the first can compile kernels). Needs an unshared GPU: device memory comes from `nvidia-smi`. |
| studies | `qtb-anharmonic`, `qt-gle-water`, `gle-harmonic`, `pimd-adiabatic` (`--cost`: `pimd_adiabatic_cost.py`, `mean-force-variance`), `pimd-exchange`, `suzuki-chin`, `md-thermostat`, `plumed-metad-grid`, `plumed-walkers`, `plumed-md`, `training-compact`, `swap-prefetch`, `swap-local`, `surrogate-swap`, `readout-ridge`, `readout-stability`, `readout-sweeps`, `readout-stream`, `training-symcon`, `training-symcon-orders`, `training-symcon-factor`, `training-capacity`, `training-changing`, `centred-energy`, `training-graph`, `training-graph-curve`, `training-graph-buckets`, `training-trace`, `phonon-commensurate`, `phonon-bloch`, `hybrid-muon`, `expanded-water` (`--long`: `expanded_long.py`, `--long-analysis`: `expanded_long_analysis.py`, `--paired`: `expanded_paired.py`, `--diagnose`: `expanded_diagnose.py`), `native-sampling` (`--deposition`: `sampling_deposition.py`), `sampling-statistics`, `shared-walkers`, `gaudi-r16` (`gaudi/r16_accuracy.py`) | |
| tools | `report` (`report.py`), `stats` (`repeat_stats.py`), `piglet-xml` (`piglet_xml.py`), `gaudi-fixtures` (`gaudi_fixtures.py`), `op-inventory` (`op_inventory.py`) | |

Every name except `engine` needs this source checkout. The command runs the `bench/` of the checkout the installed
`turbomace` comes from (an editable install), or of `TURBOMACE_BENCH_ROOT`, and says which on stderr. `python -m
bench.<module>` also works; the cluster jobs use it. The registry is `python/turbomace_doctor/benchmarks.py`, and
`tests/interfaces/test_bench_cli.py` fails when a module under `bench/` is neither registered nor listed as shared
code.

Run from the repository root in the development environment from [build_tools/README.md](../build_tools/README.md).
Reports under `bench/results/` are ignored by Git. The inputs for the published tables are in
[`tests/fixtures/benchmarks/`](../tests/fixtures/benchmarks/). Set `TM_BENCH_OUT` to a writable directory for new
benchmark-plan results.

## Trained committees

See the [MH-1 and fitted readout benchmark](baselines/committee-crossover-959.md) for setup,
warm calls, screening, complete trajectories and the direct stopping rule.

## CUDA startup

For the [single-model MD import check](baselines/b200-overlap-896.md)
also record whether Python can reuse bytecode. The cost of importing
the committee module depends on it.

For [overlapped CUDA startup](baselines/b200-overlap-896.md), use
independent processes with one model each. Report the first integration
minus the median warm time, the time to load and integrate, and the
state of the disk kernel cache. Disable only the background query with
`TM_CUDA_PRELOAD=0`.

For [native NVE reductions](baselines/b200-reduce-896.md) compare
the current and prior binary with the same spline settings. Setting
`TM_MD_FUSED=0` also disables other fused operations.

The [fresh-process NVE study](baselines/b200-fresh-896.md) compares
SM100 spline preparation with cuBLAS. Alternate independent processes
and record model loading, the first trajectory and warm trajectories.

`bench/crystal_admission.py` records which crystals and workflow frames
the exact SM100 crystal path (`TM_CRYSTAL_AUTO`) accepts, whether the
ASE calculator reaches it, and the warm-call cost of a rejection. See
[crystal admission](baselines/b200-crystal-admission-1024.md). Its
`--study sequence` times verification over long sequences of internal
and homogeneous motion and motif changes; see
[crystal sequences](baselines/b200-crystal-sequences-1025.md).

`bench/grid_hint_store.py` times the six-pair spline grid hints
(`.grid` files in the kernel cache) per cache directory: no cache, a
first write and a hit, in fresh processes. Pass `--micro N` to time the
store and lookup system calls alone. See
[storing hints on GPFS](baselines/b200-grid-hint-store-1024.md).

For load and first-call comparisons, alternate builds in fresh processes
on one GPU with the same disk-cache state. Time model construction, first
evaluation and steady state separately. For MD include the entire first
trajectory and compare it with a repeat from identical initial conditions.
See [B200 startup](baselines/b200-startup-896.md) for measurements.

For the [first calibration cache lookup](baselines/b200-tune-cache-1023.md), run
`bench tune-cache` with one cache directory on the shared filesystem and one on
node-local storage. Fresh processes separate the extension digest, the model
fingerprint and the lookup.

The [B200 NVE comparison](baselines/b200-nve-896.md) separates first
use in a process from the first integration of each model. Verify
trajectory and observable parity in deterministic runs before timing
with the ordinary reduction settings.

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
| `gaudi2.json` | 8 | Intel Gaudi2 (`device: hpu`, fp32) on MACE-MP-0 medium (`build/gaudi/fixtures/mp0_medium.tmace`, from `python -m bench.gaudi_fixtures`): bulk 216, 1728 and 10,648 atoms, end-to-end, ASE, a batch of 16, triclinic, molecule. Records the card's module id, driver, `tpc-clang` and named device buffers. On Sol: `GAUDI_STAGES=bench sbatch scripts/cluster/sol_gaudi.slurm` |
| `torchsim.json` | 7 | Optional CPU/CUDA fixed-state calls, cached/rebuilt neighbors, batching and CUDA fp32 |
| `scaling.json` | 9 | Larger CPU workloads: 1,000/4,096/10,648 atoms, batches of eight 216-atom systems, a 128-channel model |

`scaling.json` needs more memory and time; raise the per-case limit with `--timeout 1800`. On a CPU-only machine,
`torchsim.json` records its GPU cases as skipped, so keep only its three CPU cases for a `--require-all` run.
Synthetic models exercise the supported architectures; their timings do not predict every trained model.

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

For 384 to 2,047 atoms on CUDA, compare automatic skin with a numeric skin
of 1.0 below 1,024 atoms or 0.5 from 1,024 atoms.
Include the cost of call 16 on SM80 and call 128 on other GPUs except
for the SM100 range below. For the [call 128 measurements](baselines/ase-inner-reuse.md)
use 310 calls, then repeat with motion that leaves the shorter list on
call 131. Report warm times separately.

For [64 to 1,023 atoms on B200](baselines/b200-929.md)
compare auto with `skin=1.0` after 330 warm-ups. Time the 256th eligible
call separately and measure the full sequence including both searches.
For 4,096 to 65,536 atoms use at least 30 warm-ups to include the shorter list
in steady-state timings. Separately time sequences from the first call
and compare with `skin=0.5`. See the [B200 controls](baselines/b200-ase-inner-2026-12-15.md).

For a deforming SrTiO₃ cell, run
`python -m bench.ase_overhead --model mpa0.tmace --device cuda --precision fp32 --moving --sizes 2,8,20 --calls 40 --output moving.json`.
This uses the same moving-cell benchmark as `bench.moving_graph_777`, with an
additional ASE calculator run. Each size runs twice in opposite order with a
0.5 Å skin. Compare `host` (Cartesian shifts staged each call), `resident`
(device graph with regenerated shifts), `prepared` (integer-image reuse via
`compute`) and `ase`. The mean includes initial list construction. Each row
reports median time, samples, rebuild count and geometry payload per call
(excluding initial topology transfers). The first and last frames are checked
against fresh graphs for energy, forces and stress. A separate validation
checks rewrapping, species changes and the error for coincident atoms.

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

For CPU fp64 first-result timing, use a fresh engine per case and set
`TM_TABLE_REACH=1` before loading the candidate. Check cold and warmed
calls separately. The [partial spline study](baselines/cpu-reachable-splines-2026-12-15.md)
includes the short-job protocol, budget controls and complete trajectories.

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

### Warm CUDA calls against a matching Symmetrix export

For the SM100 ASE output path, run both Si 64 and Si 512 in all three
precisions. Check replay after changing pinned buffers with
`tests/backends/cuda/test_cuda_compute_graph_reuse.py`. Use a separate
process with `TM_STATIC_IO=0` to exercise the staging fallback.

See the [B200 comparison](baselines/b200-packing-929.md) for the separate
experimental and XL baselines. For MP-0 CUDA fp32 and mixed, compare
`TM_PACK_ANGULAR=1` with the default in separate model loads. Use the
same checkpoint, atomic numbers and
1,024 spline points for each competitor export. Use distinct environments
for Symmetrix and XL. The default competitor is `experimental` (0.3.1).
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

For a separate **approximate fp64 research model**, run
`python -m bench.approximate_angular_projection original.tmace research.tmace`.
The same tool is available as `turbomace bench approximate-angular`.
It rejects unsupported models and existing destinations. Keep the original
for validation. The local error bound does not cover final forces, stress
or energy. Never count timings for this export as ordinary fp64 results.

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

For the RTX 3060, see the [three-engine ASE comparison](baselines/sm86-threeway-2026-12-17.md)
and the [CUDA regression checks](baselines/sm86-regression-2026-12-17.md).
The comparison separates staged XL from whole-module XL and records the
model checkpoints, frame counts and warm-up procedure.

For [small fp32 graphs](baselines/cuda-small-fp32-2026-12-15.md), record each species count and
check 511, 512 and 513 atoms on both A100 and B200. Request energy, forces and virial on the
host and change the positions on every replay. Include a separate resident-output comparison.
On A100, compare with `TM_STATIC_IO=0` to check the transfer cost and `TM_LIN_SMALL_CTA=2`
to check complete tiles. Both controls can change other work, so also compare unmodified builds.

For [A100 single calls](baselines/a100-small-2026-12-15.md), compare 255, 256 and 257 atoms in mixed precision.

For the [CUDA Bessel and small projection checks](baselines/cuda-round42-929.md),
set `TM_REPEATED_MP0` and `TM_REPEATED_MPA0` to matching medium exports.
Run `tests/backends/cuda/test_cuda_bessel_grid.py` and
`tests/backends/cuda/test_cuda_shared_projection.py`. Compare the full
moving matrix in both orders, include the 768/769 boundary, and report
table preparation and the hot and quenched trajectory replays separately.

For [A100 fp64 convolution](baselines/sm80-fp64-2026-12-17.md), check
`SM80 slab grid` and its row count with `TM_DEBUG=1` before timing.
For fp32 use 1,023, 1,024 and 1,080 atoms to check the lower boundary.
Report the mean edge count including the skin. Use the previous revision
for the 128-row control because `TM_FWD_CPT=1` disables both tile sizes.

For SM86 fp32, also time 512–8,191 atoms and
[216–511 atoms with one species](baselines/sm86-small-si.md). Check
[one edge group](baselines/sm86-short-shell.md) with short neighbour lists.
Include the ASE skin change at
1,024 and the inner list at 4,096. Compare the default with each override
separately and with both together. Use `TM_DEBUG=1` outside the timed loop
to verify dispatch after each size change.

For the [SM86 large-cell schedules](baselines/sm86-large-conv-2026-12-17.md),
compare automatic dispatch with
`TM_FWD_CPT=1` in fresh processes. Include a small control and silicon
cells of 13,824 and 32,768 atoms with the same fp32 MPA-0 medium export.
Record graph and moving ASE timings separately. Set `TM_RECV_STAGE=32`
to suppress automatic receiver splitting. Set both overrides to compare
against the earlier large-cell schedule. For [dense three-element graphs](baselines/sm86-ternary-2026-12-17.md),
use SrTiO₃ with OMAT-0 medium in 13³ and 20³ cubic cells (10,985 and
40,000 atoms). Check for `SM86 slab grid`, `SM86 split receiver` and
`SM86 receiver slabs` in an untimed run. Check for `channels=64` on
SrTiO₃ and `channels=32` on silicon with the ordered receiver.
Replay both thermal crystalline and quenched silicon. Disabling
`TM_CONV_ORDER` should disable channel grouping on silicon.
See the [silicon receiver measurements](baselines/sm86-silicon-receiver-2026-12-17.md)
for block sizes, override timings and the staged XL comparison.
Check for `SM86 spline row reuse` with `channels=16` on both materials.
For mixed precision, compare the default against `TM_FWD_CPT=2` to
isolate the half-warp forward pass. Check `TM_MX_H16=2` separately
to disable both SM86 schedules.
Compare against the preceding revision with 32 channels per warp and
forward scheduling enabled. Include an odd atom count for the tail.
See the [forward edge measurements](baselines/sm86-forward-edges-2026-12-17.md)
for the group-size screen and paired thermal comparisons.
The [backward measurements](baselines/sm86-backward-atomics-2026-12-17.md)
cover mixed precision, atomic update counts and the cost of combining updates.
The [mixed forward measurements](baselines/sm86-mixed-forward-2026-12-17.md)
compare coefficient formats and tile sizes on the RTX 3060.
See the [receiver and spline reuse measurements](baselines/sm86-receiver-reuse-2026-12-17.md)
for separate kernel timings, whole steps and the repeated regression checks.
Include 300, 600 and 1,200 K SrTiO₃ frames with a 0.5 Å skin to exercise
lists averaging more than 96 and at most 100 directed edges per atom.
Check for `SM86 ordered receiver` on those lists. Time the backward kernel
separately and include a run with the permutation disabled to test fallback.
See the [thermal frame measurements](baselines/sm86-thermal-2026-12-17.md)
for the trajectory recipe, instruction counts and paired resident checks.

For the CUDA fp32 [joint angular receiver](baselines/cuda-joint-receiver.md),
use `configs/cuda_spline_alignment.json` on the same trained export and check
the automatic selection separately with `TM_DEBUG=1`. Compare against the
previous build because explicit tuning can affect other schedules too.
For [factored radial derivatives](baselines/cuda-receiver-radial.md),
check both MPA-0 and OMAT-0 on `configs/cuda_mgo.json`. Also test
4,096 atoms with [the larger case](configs/cuda_mgo_joint.json).
Verify the actual launch in a separate debug run. Small graphs can
use the ordinary receiver on the same host.

On A100, include 216, 512 and 1,000 Si atoms and 625 and 1,080 SrTiO₃ atoms
in small fp32 tests. Compare joint angular receiver timings against the previous
build with automatic settings and repeat after sustained use. Include partial
32-edge tiles, neighbours outside the radial cutoff, graphs above and below
12 atoms per SM and a cell above 2,048 atoms.
See the [SM80 receiver measurements](baselines/cuda-joint-sm80-2026-12-18/README.md) for
separate receiver and end-to-end timings.

On A100, compare single-element MPA-0 medium fp32 with `TM_GRID_STEPS` unset and
with `TM_GRID_STEPS=1`. Use `TM_DEBUG=1` for an untimed call to verify the
selected grid and check the fitted error. Include moving as well as rattled cells.

For [SM86 single-pair measurements](baselines/sm86-single-pair-2026-12-17.md),
set `TM_REPEATED_MPA0` to the original MPA-0 medium export and
run `tests/backends/cuda/test_cuda_single_pair_grid.py`. Compare fp32
`si512` and `si4096` with `TM_GRID_STEPS` unset and set to `1`. Record
the table size and sampled error with `TM_DEBUG=1` in an untimed run.
Use the same displaced frames and check energies, forces and stress.

For [the B200 single-pair grid](baselines/b200-grid-2026-12-15.md),
set `TM_REPEATED_MPA0` to the original MPA-0 medium export and run
`tests/backends/cuda/test_cuda_single_pair_grid.py`. Compare the default
fp64 grid with `TM_GRID_STEPS=2` on single-element cells. Include
both load orders and measure model preparation separately.
For [the fixed grid](baselines/b200-fixed-grid-2026-12-15.md), compare
the default with `TM_GRID_STEPS=3` in all three precisions. Verify
the interval count with `TM_DEBUG=1` in a separate untimed run.

For [MPA-0 radial grids](baselines/b200-spline-shells-2026-12-15.md),
run `turbomace bench spline-shells mp0_medium.tmace mpa0.tmace` to measure
row counts by neighbour shell on CPU. For a separate large-system experiment
use `turbomace bench split-radial mpa0.tmace mpa0-large.tmace`. Compare the
two files on the same GPU with moving positions and check each against the
original exact radial model. The alternative grid changes interpolation
and can slow small graphs. Keep the original model for general use.

On B200, benchmark the split file in fp64, fp32 and mixed with `TM_GRID_STEPS=3`.
See the [fp32 and mixed comparisons](baselines/b200-split-float-2026-12-15.md).
Check for `independent convolution grid on SM100` with `TM_DEBUG=1`
on an eligible graph. Use the default reduction mode to exercise the
two-warp path on Si 512. Time the original file separately with
`TM_GRID_STEPS` unset. Include the paired [basis and grid measurements](baselines/b200-independent-2026-12-15.md).
For the [fp64 reciprocal comparison](baselines/b200-reciprocal-2026-12-15.md),
keep the model and grid mode fixed between builds. Use both process orders
and include a cell below the 4,096-atom threshold.

For the [B200 density and repulsion comparison](baselines/b200-density-pair-2026-12-15.md),
run `tests/backends/cuda/test_cuda_density_fusions.py` with the original
export in `TM_REPEATED_MPA0`. The split test makes a temporary second
export. Time each export against the same export on the previous build.
The split layout stores the density columns side by side.

For the [B200 density columns](baselines/b200-density-columns-2026-12-15.md),
run `test_cuda_mpa_density_columns` with `TM_REPEATED_MPA0` set. Include
graphs below and above 4,096 atoms, a tight budget, a single-element
fp64 graph and a multi-element fp64 graph. The [extended density tests](baselines/b200-packed-2026-12-15.md)
compare the default with separate column loads and with `TM_ZBL_FAST=0`.
For the [ZBL pair-table comparison](baselines/b200-pair-table-2026-12-15.md),
repeat the species expansion with `TM_ZBL_TABLE=0` and profile both directions
of `k_edge_sum2_zbl`.
For [location reuse](baselines/b200-density-locations-2026-12-15.md),
run `test_cuda_density_loc.py` as well. Include long individual rows,
a partial final block and a second species. Compare the same graph with
`TM_CONV_ORDER=1` to force a separate location pass.
For the [single-element pass](baselines/b200-single-density-2026-12-15.md),
run `test_single_element_density_expands` as well. Check that adding a second
species to a captured calculation restores per-edge lookups.
For [CUDA model preparation](baselines/b200-prepare-2026-12-15.md), vary
`OMP_NUM_THREADS` before starting the process. Load a fresh model for each
first call. Check `tests/backends/cuda/test_cuda_single_pair_grid.py` on
SM100 with the original medium export in `TM_REPEATED_MPA0`.

The [30-case native comparison](baselines/b200-native-current-2026-12-15.md)
reports both model orders and the extra cost of MPA-0 over MP-0.

For the [B200 density tree](baselines/b200-density-2026-12-15.md), alternate
build order on MPA-0, keep the perturbed positions identical, and time the
complete call. Profile the forward and backward tree kernels separately.
Run the density tests with `TM_REPEATED_MPA0` set to the exported model.
For [fp64](baselines/b200-density-fp64-2026-12-15.md), repeat with
`TM_TEST_DENSITY_LARGE=1` to check graph resizing across 4,096 atoms.

For the [B200 density fusion comparison](baselines/b200-wide-807.md),
test 64 and 216 atoms with a 0.012 Å skin in fp64. Include a 1 Å skin
for fp32 and mixed, and record the mean number of edges per atom. Use
`tests/backends/cuda/test_cuda_density_loc.py` for the fallback cases.

For the [B200 MPA-0 comparison](baselines/b200-native-2026-12-15.md), test both sides of 1,024 mixed and 2,048 fp32 atoms and three to four fp64 rows per SM. Include a row over 256 neighbours and check the fallback with an explicit convolution order.

For MPA-0 density on A100, compare both sides of 1,536 and 4,096 atoms, with mean
degree inside and outside 32–64. Set `TM_CONV_ORDER=1` in a separate process to
keep ordered convolution with the previous density dispatch at these sizes. Also
check a close contact, changing frames and energy-only calls.

Check the A100 forward schedule at 2,047, 2,048, 2,049 and 4,091 atoms. Compare
automatic fp32 and fp64 with an explicit `TM_FWD_CPT=1` in a fresh process. Check the
same initial coordinates after intervening position updates and topology changes.
Use a separate deterministic control. Measure both the full call and the forward
convolution, with and without CUDA graph replay.

For the [extended comparison](baselines/a100-native-2026-12-15.md), also check 320 and 768 atoms,
the fifth call on a stable topology and a three-element oxide above 16,384 atoms.
Compare automatic density fusion with `TM_ZBL_BLOCK=1` at 64, 384, 512 and 768 atoms. Include a close contact and receivers with more than 64 neighbours.
Use separate processes for the automatic policy and explicit overrides. Include a repeated first
frame after a topology change to catch stale replay inputs.
Include 512 atoms and both sides of four and twelve atoms per streaming multiprocessor in fp32 and mixed.
Keep the topology fixed, change positions within the skin and time the host return of energy, forces and virial.
Use `TM_LIN_SMALL_N=768` to isolate the mixed linear change and `TM_RECV_STAGE=32` to keep the previous receiver
split with the same staging size. Compare each setting in a fresh process and check the outputs against fp64
with exact radial evaluation.

For small A100 mixed calls, include 47, 48, 64, 96 and 97 atoms, alternating
with a larger cell on the same model. Run
`tests/backends/cuda/test_cuda_sm80_mixed_forward.py` with `TM_REPEATED_MPA0`
set to the MPA-0 checkpoint. The comparison with `TM_FWD_CPT=2` checks the
previous channel width. Time cold compilation separately.

For the [A100 mixed linear trial](baselines/a100-mixed-linear-2026-12-15.md),
compare two builds with automatic settings. Keep graph sizes and the model fixed
and alternate build order. Check the dispatch thresholds with `TM_REPEATED_MPA0`
set to the exported MPA-0 path and run
`python -m pytest -q tests/backends/cuda/test_cuda_mixed_linear_sm80.py`.

For the [A100 mixed basis trial](baselines/a100-mixed-basis-2026-12-15.md), compare
default settings with `TM_MX_BASIS_MIN=300` in fresh processes. Include partial species
ranges and both sides of 512 rows. Set `TM_REPEATED_MPA0` to the absolute path of
the exported MPA-0 model and run
`python -m pytest -q tests/backends/cuda/test_cuda_mixed_basis_sm80.py`.

For the [B200 first-layer basis comparison](baselines/b200-basis-2026-12-15.md), replace Sr with Ba in
`bench.ase_overhead.srtio3(16)`. Profile `k_basis_fwd` and `k_basis_bwd` separately. Report whole-call
wall time with both builds using the same sender grouping. `TM_CONV_BASIS_SEG=0` changes grouping as
well as the warp schedule, so it cannot isolate the paired instructions.

For mixed linear dispatch, compare the automatic settings with `TM_LIN_SMALL_N=768`
on both sides of 64 directed edges per atom. Use separate processes. Set
`TM_REPEATED_MPA0` to the absolute path to the exported MPA-0 model and run
`python -m pytest -q tests/backends/cuda/test_cuda_mixed_density.py` on A100 or B200.
See the [compressed silicon results](baselines/mixed-crossover-2026-12-15.md).

For [mixed B200 startup](baselines/b200-mixed-startup-2026-12-15.md), alternate builds
with new CUDA and TurboMACE cache directories per pair and build. Use separate
processes to compare empty and populated caches. Check `TM_PROFILE=1` logs
for a second compilation of the same convolution.

For the [ordered B200 mixed forward](baselines/b200-mixed-forward-2026-12-15.md),
run `tests/backends/cuda/test_cuda_sm100_mixed_forward.py` with `TM_REPEATED_MP0`
and `TM_REPEATED_MPA0` set to exported checkpoints. Profile `conv_fwd_jit_mixed`
and compare whole calls with both build orders.

For B200 mixed precision, check register use and spills as well as wall time. For [wide mixed linears](baselines/b200-mixed-linear-2026-12-15.md), use both model families and compare deterministic results on partial row tiles. Include the MPA-0 [receiver and forward comparison](baselines/b200-mpa-2026-12-15.md) with moving positions and the original spline tolerance. The ordered forward kernel targets three 128-thread blocks per SM. Include fp64 oxide cases to measure the atomic receiver. See the [B200 receiver and mixed results](baselines/b200-receiver-mixed.md).

Check the 768- and 1,024-atom matrix thresholds with fp32 and a deterministic control. For the [small B200 native calls](baselines/b200-small-materials.md), compare the same moving positions, skin and output set on one GPU. Include a disordered cell and identical FCC coordinates with one and five species. Test both sides of four to six receiver rows per SM and check the five-row backward boundary. For [packed output](baselines/b200-host-2026-12-15.md), inspect CUDA traces after warm-up and measure the complete synchronous call. Check both sides of the 768-atom A100 and 1,280-atom B200 limits. Include an alternate stream and a static I/O switch change.

The [B200 projection, receiver and crystal results](baselines/b200-receiver-crystals.md) include direct comparisons with Symmetrix. Test partial species rows, automatic grouping on both sides of the size thresholds and failure of a single axis to fit its dictionary.

The [B200 small fp32 and grouped fp64 comparison](baselines/b200-small-and-fp64.md) includes full native calls, accuracy checks and the regression matrix. Include partial row tiles and multiple terms when testing grouped fp64 products.

For SM100 fp32 timings, include the row counts per species, since one incomplete tile can change the kernel for a whole launch. Compare the default and `TM_LIN_BIG_BN=64` in fresh processes. Check replay with changed coordinates, an invalid frame and a valid frame after the error.

For a B200 comparison, anchor both neighbour lists at the same positions, keep the skin and the order of chemical compositions fixed, and report the warmup count. Include changing positions within the skin. Time fixed translations separately with repeated grouping off, on and automatic. Run explicit graph and kernel settings in fresh processes. See the [paired B200 comparison](baselines/b200-paired-2026-12-14.md) and [earlier measurements](baselines/b200-native-2026-12-14.md).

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

**Relaxation Hessian storage.** Run `python bench/relax_subspace_convergence.py cuda rfo auto MODEL.tmace --trace --size 4 --count 12`. Repeat for `compact` (request compact storage), modes `1` (projected steps with dense storage) and `0` (dense steps), method `trust` and `lbfgs 1`. Set `--size` for cubic Si repeats and `--count` for batch size. The separate trace records allocated optimiser bytes including spare basis columns. For variable cells add `--cell frechet --strain 0.03 --steps 600`; see [the B200 variable-cell runs](baselines/relax-variable-cell-1026.md).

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

## Grouped fp64 CUDA linears

The [grouped matrix benchmark](../scripts/experiments/grouped_763/README.md)
reports kernel sums and whole calls separately. Use the same B200 for the
paired measurements and record the launch counts.

## Alternating CUDA compositions

Compare Si, BaTiO₃ and Si again on one model instance. Record the species
prepared at load and the species in each graph. Include graph upload when
measuring one call per composition and report warm graph replay separately.

## CUDA crystal motion

For automatic CUDA fp32 MP-0 spline reuse, run the
[one-structure matrix](configs/cuda_mp0_auto.json) with the same
MP-0 medium export on both revisions. Use `python -m bench.suite compare`
on the two reports. The matrix measures warm `compute([atoms])` calls.
Also check displaced frames against `skin=0` and time ASE separately.
See the [three-GPU measurements](baselines/cuda-mp0-auto.md).

For small cells, run the [64-atom matrix](configs/cuda_auto_small.json) with each
medium export and compare the same model on both revisions.
See the [results for small cells](baselines/cuda-auto-small.md).

Run the [8- and 32,768-atom matrix](configs/cuda_auto_limits.json) on both medium
exports. Include [moving-frame checks](baselines/cuda-auto-limits.md) on either
side of the previous limits and a sheared cell at the new upper bound.

For large cells, run the [17,576-atom matrix](configs/cuda_auto_large.json) with each
medium export and compare the same model on both revisions.
See the [results for large cells](baselines/cuda-auto-large.md).

The [native timing diagnosis](baselines/cuda-native-gap.md) separates
first-layer dispatch, wrapper time and list padding. Its prebound control
assumes an already validated sequence of frames.

For the latest [native dense comparisons](baselines/cuda-dense-public.md),
use 14 alternating cycles per engine and report the hit counts separately.

The [three-GPU recheck](baselines/cuda-auto-public.md) compares both
reuse policies with Symmetrix and includes zero-skin controls.
The [table refit trial](baselines/cuda-auto-refit.md) shows why material
transitions have to be included when measuring warm-up costs.

The [follow-up public comparison](baselines/cuda-fixed-public.md)
repeats the 128-atom smooth and 1,000-atom jump cases on all three
GPUs. See the [small convolution trials](baselines/cuda-small-splits.md)
for the rejected scheduling changes.

The [repeated native profile](baselines/cuda-native-reprofile.md)
separates public wall time from CUDA activity and tests the effect
of wider neighbour lists on identical frames.

The [combined public comparison](baselines/cuda-portable-results.md)
reports default Symmetrix timings alongside explicit skin controls.
Keep the paired engine gates separate from these ratios.

For [checked fixed-cell submission](baselines/cuda-fixed-call.md),
verify the current stream on a hit and compare both call orders.
Include [the cost of axis pruning](baselines/cuda-axis-trial.md)
when assessing savings on short trajectories.

For [native host timing](baselines/cuda-host.md), include the Python
call and result copies. Repeat close comparisons in both orders.

For the [dense first-layer basis](baselines/cuda-early.md), use both
medium models, 64 and 128 atoms, and separate build records. Record the
first call and steady-state time separately.

For the [small joint receiver](baselines/cuda-small-joint.md), check
64 and 128 atoms with both medium exports and compare the receiver
profile separately from end-to-end timings with graph replay.

For [pruning centred lists](baselines/cuda-compact.md), measure 224
calls including setup. Include the 512-atom Si and sheared controls.

For [centred searches](baselines/cuda-auto-centre.md), report the
transition cost as well as steady state. Check the number of edges,
the observed skin and parity against fresh evaluations on all frames.

Use the [moving gate](baselines/cuda-auto-motion.md) for changes to
automatic width selection. Include large independent displacements,
strain and the fixed-cell cycles. Record the skin for both engines
when making a public comparison.

For MPA-0 and OMAT-0 medium use the [density model matrix](configs/cuda_density_auto.json)
with `--model` set to the same export for each pair of runs. Compare each
model separately. Check moving cells, rebuilds and unrelated structures
as well as warm calls. See [the measurements](baselines/cuda-density-auto.md).
When measuring [submission after list expiry](baselines/cuda-cell-submission.md),
record identical positions and cells, replay both builds in separate
processes and compare each timed frame against a fresh search.

The [CUDA MgO matrix](configs/cuda_mgo.json) uses the starting geometry
of the fixed-cell [trajectory comparison](baselines/cuda-mgo-dynamics.md).
Pass an export supporting both Mg and O with `--model`. Structure kind
`mgo` repeats the eight-atom cubic rocksalt cell (4.21 Å) along all
three axes and adds a seeded 0.01 Å rattle. Compare these static calls
separately from moving frames, where padding and rebuild costs can differ.
For [compact basis lookup trials](baselines/cuda-basis-location.md),
count both reuse in the basis and combined writes in the density pass.
Check the forward cost separately if an earlier lookup replaces a
combined launch. Keep profiles separate from wall timings.
For [dense CUDA scheduling](baselines/cuda-dense-schedule.md), run both
MPA-0 and OMAT-0 medium exports. Check the 1,000-atom graph and end-to-end
times separately and count list hits on identical trajectory frames.
On BlueBEAR A100, set `defaults.warmup` to 640 in a copy of the matrix
for both builds. The 512-atom OMAT-0 samples changed speed after the
default 40 warm-up calls on two nodes.

For [SM80 joint receiver loads](baselines/cuda-receiver-loads.md)
measure the receiver and the complete backward convolution in a separate
profile. Use the same list and frame sequence in both timed builds.

The [B200 automatic reuse tests](baselines/b200-promotion-877.md)
compare static, uniformly deformed, periodically moving and independently
moving structures after an initial repeat. Check the output on a newly
built full graph near cutoff crossings.

When comparing with Symmetrix, separate default `compute`, explicit skin
reuse and resident graphs. See [paired moving and crystal cases](baselines/b200-paths-877.md).

Run `python -m bench.crystal_updates --model /path/to/mpa0.tmace --precision fp64`
on CUDA to measure local and full graph preparation, warm evaluations and
maximum discrepancies. Compare the single, clustered, scattered and
rattled cases separately. See the [B200 results](baselines/b200-reuse-877.md).
The `relax` case below includes a constrained periodic basis comparison.

Use `python -m bench.crystal_auto --model /path/to/mpa0.tmace --cases strain direct moving basis relax`
on SM100 to compare automatic repeating-cell evaluation with the full
path, including a basis-constrained BFGS relaxation. The force tolerance
for that relaxation is 1e-4 eV/Å. The benchmark rebuilds the full graph
to check the final residual. See [the results](baselines/b200-auto-877.md).

Run `python -m bench.crystal_strain --model /path/to/mpa0.tmace --precision fp64`
for homogeneous scans on two silicon sizes and BaTiO₃. Pass matching
`--sym-si` and `--sym-bto` JSON exports for the optional public Symmetrix
comparison. The `full` and `compact` arms have prepared graphs. The
`rebuild` and `symmetrix` arms take the changed cell and coordinates.

`python -m bench.crystal_taylor --model /path/to/mpa0.tmace` screens an
experimental harmonic approximation against fp64. Check errors before
interpreting timings. The approximation failed on independently moving
fixtures. See the [five motion experiments](baselines/b200-motion-877.md).

## Exact repeated environments on CUDA

Build the CUDA extension normally. To time the resident graph option on an MP-0
or MPA-0 medium export, run

```bash
python -m bench.repeated_788 --model /path/to/mp0_medium.tmace --precision fp64
```

The benchmark checks numerical agreement and times the full graph, immediate
grouping and the automatic policy. For moving systems run
`python -m bench.moving_graph_777 --model /path/to/mpa0.tmace`. It compares
deforming-cell calls and full NVE runs, including a molten aluminium fixture. It reports
graph construction, upload plus first call, two warm timing blocks in opposite
order, peak process RSS, peak Torch allocation during warm calls and a device
memory snapshot. For operation profiles run with `TM_PROFILE=1` and `--profile`.
The [eligibility conditions](../docs/guide/compute.md#repeated-crystals) allow
integer displacement comparison for verified regular lattices and exact
float64 vector equality otherwise. Inspect the first automatic call on
the 5.43 Å decimal case and compare with the disordered control. Rows with more than 64 neighbours are supported.
See the [B200 decimal-lattice results](baselines/b200-crystal-788-2026-12-15.md) for paired first-call and warm measurements.
The JSON reports raw maximum absolute differences from the full graph in
`errors` for explicit grouping and `automatic_errors` across the first eight
automatic calls, including the switch to grouping when eligible. The checks
normalise energy by atom count and strain derivatives by volume. See the
[B200 workflow measurements](baselines/b200-repeated-2026-12-14.md) for
graph construction, reuse and comparison with a known periodic repeat.

## Timing CUDA receiver schedules

The [B200 measurements](../docs/performance.md#single-call-timing-on-b200) use a resident
`device_graph` with precomputed positions and host outputs. Run the default and
`TM_FWD_STAGE=0` in fresh processes and reverse their order for the second round.
After a 1.5-second burn and 30 warm-ups, take the median of 200 calls for 512 atoms
or 40 for 4,096 atoms. The suite's resident tensor graph scope excludes host transfers.

For the large fp32 sweep, use the same fixed topology for both builds and run the
builds in A, B, B, A order. Include silicon at 512, 4,096 and 32,768 atoms plus
BaTiO₃ at 20,480 atoms. Use 40 timed calls for each large case. Measure the
first call separately because a new NVRTC kernel may need compilation.
Run with `TM_PROFILE=1` separately from wall timing.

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
studies (`pimd-exchange`, `qtb-anharmonic`, `pimd-adiabatic`, `mean-force-variance`, `qt-gle-water`,
`gle-harmonic`) are described in the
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

**Device memory (CUDA).** `python -m bench.memory_breakdown model.tmace --sizes 6 12 20 --precision fp32 fp64
--output mem.json` prints the engine's device memory per atom by category for rattled SrTiO3 cells.

For the fixed-width SM80 fp32 linear kernels compare automatic selection
with `TM_LIN_BIG_BN=64` at 1,024–2,048 atoms. Use the same channel widths
and atom order for both runs.

For SM80 fp32 prepared image lists, compare automatic replay with `TM_GRAPH_MAX=1280`
at 1,280–2,048 atoms. Include a change of neighbour-list version.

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

## Fixed-cell CUDA graph reuse

Run `python -m bench.resident_graph_777 --model mpa0.tmace` to check directed pairs
on moving atoms with fixed lattice vectors and time 64 frames of SrTiO₃.
The benchmark compares a resident 0.5 Å skin, GPU pruning to 0.14 Å and rebuilding
the 0.14 Å list directly. It includes displacement checks, transfers and rebuilds.
Use `TM_PROFILE=1` with `--profile` in a separate run. This experiment keeps the
public graph API and its neighbour-list policy unchanged.

## CUDA projection and capacity experiments

Run `python -m scripts.experiments.projection_776.run MODEL.tmace 4 8 4 oxide 4 8 4` with a medium MP-0 or MPA-0 model to time silicon before and after BaTiO₃. Repeat in another process with `TM_CONV_BASIS=0`. The group-of-eight sender prototype under `scripts/experiments/group8_772` requires a separate build.

For receiver chunks compare full buffering, several chunk lengths and recomputation. Include preparation and check byte equality only for compatible serial buffered plans. For CUDA ASE and streamed offload compare the same outputs, tile sizes and edge policies. Report host and device peaks separately from post-call snapshots. Measure displacement grouping and local relaxation over the full workflow.

## PLUMED metadynamics grids

`turbomace bench plumed-metad-grid` times direct and gridded one-dimensional METAD through TurboMACE's PLUMED context
at fixed histories and reports the differences from the direct sum. See the
[15 December comparison](baselines/plumed-metad-grid-2026-12-15.md): spline grids keep evaluation at the fixed
per-call cost, and their force differences stop at the step that PLUMED's stretched hills have at their cutoff.

## Independent classical umbrella windows

Run `python -m bench.umbrella_md --model mp0_medium.tmace --device cuda`
or select `--device cpu`. The comparison uses the same initial geometry and
random streams for separate and packed NVT trajectories. It reports setup
and propagation together, amortised time per window, total atom-steps/s,
host syncs and CUDA graph chunks for 1, 8 and 32 windows.

## PLUMED per step across walkers

These measurements cover independent contexts. For shared OPES, time
[`opes_walkers.py`](../examples/pimd/opes_walkers.py) across all ranks and
report the rank count, beads per walker, MPI implementation and deposition interval.
Record any OPES state writes and checkpoint intervals separately. State whether
the timing includes startup and the collective model check.

`turbomace bench plumed-walkers` times what `pimd` does per batch step with a PLUMED bias, without the model:
centroids, every walker's evaluation and `update`, and the force on the device. It sweeps walkers, beads and devices
against the device `DistanceRestraint`, with passthrough inputs (where `PlumedBias` has them), PRINT at every step and
a direct METAD. See the [15 December baseline](baselines/plumed-walkers-2026-12-15.md): about 20 µs per walker on a
Xeon 8568Y+ core, independent of the bead count.

`turbomace bench plumed-md --model MODEL.tmace` times a whole classical MD run with `MD.run(..., bias=PlumedBias(...))`
against the same run unbiased, with one sync per step, and with a device `Hookean` restraint, for water boxes on CPU
and CUDA (#853). See the [16 December baseline](baselines/plumed-md-2026-12-16.md): on a B200 the bias costs about 0.7 ms
per step at one structure (0.4 ms of it the lost speculation) and 0.8 ms at 32, since PLUMED runs while the device computes the model.

## Training only the data's element rows

`turbomace bench training-compact MODEL.tmace` compares `TrainableProgram(program, elements=...)` with the dense
module on the cases of #801 (ethanol, SrTiO3 with 5 and 135 atoms). It counts parameter, cached-constant, gradient and
Adam bytes separately, times a full force-training step and checks that the two exported programs agree. See the
[15 December baseline](baselines/training-compact-2026-12-15.md): 12× less persistent training state for MACE-OMAT-0
medium, with an unchanged step time.

## Swap Monte Carlo prefetch

`turbomace bench swap-prefetch MODEL.tmace` times `SwapMonteCarlo.run(prefetch=k)` (#793) on the cases of the issue:
NaCl and CuNi cells from rare to frequent acceptance, `k` from 1 to 16 and `auto`, against packing 8 or 16
independent walkers into each call. It reports ms per consumed attempt, wasted candidates, the measured block length
against `(1 − (1 − p)^k) / p`, and whether the decisions matched `k = 1`. See the
[15 December B200 baseline](baselines/swap-prefetch-2026-12-15.md): up to 4.2× faster when almost nothing is accepted,
2× slower at 91% acceptance at `k = 8`, and `auto` within 2% of `k = 1` there.

## Swap Monte Carlo with local energy changes

`turbomace bench swap-local MODEL.tmace` times `SwapMonteCarlo.run(local=True)` (#774) against full evaluations on
the CuNi cells of the issue, from 2,048 to 42,592 atoms. It splits each run into a fixed part (the energies and the
cache) and a marginal cost per attempt, and checks that every decision matches the full path. See the
[15 December baseline](baselines/swap-local-2026-12-15.md).

## Block surrogate swaps

`turbomace bench surrogate-swap MODEL.tmace` compares `SurrogateSwapMonteCarlo` (#794) with serial, prefetched and
local swap MC on disordered CuNi. It reports the integrated autocorrelation times of the energy and of the
first-shell unlike-pair count over independent chains, with their errors, and effective samples per second. See the
[15 December baseline](baselines/surrogate-swap-2026-12-15.md). `--equilibrate N` starts every chain from one
configuration equilibrated by `N` serial attempts, for sizes where chains from random starts do not relax, and each
row reports the unlike count's means over both halves of its chains. `--retime OUT.json` measures the speeds again,
keeping a previous run's chains. The [19 December baseline](baselines/surrogate-swap-2048-2026-12-19-b200.md) has
the equilibrium measurement at 2,048 atoms.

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

`turbomace bench readout-stability MODEL.tmace DATA_DIR` takes `readout-ridge`'s fits away from their data: the
penalty sweep, the fitted correction on test frames stretched ×1.5 and ×2, and Langevin NVT at 500 and 1000 K (bonds
checked with hysteresis) and NVE for the base model, the selected fit and two stronger penalties. See the
[16 December baseline](baselines/readout-stability-2026-12-16-b200.md): the validation-selected fits lose bonds at
1000 K in 3/16 ethanol and uracil replicas, where the base model and λ ≥ 1e-4 stay intact. The
[19 December baseline](baselines/readout-stability-2026-12-19-b200.md) covers the other seven molecules: azobenzene's
selected fit fails the same way, and λ = 1e-4 breaks no bond the base model keeps in any of the ten.

`turbomace bench readout-stream MODEL.tmace DATA_DIR` adds rMD17 train frames [0, 950) in blocks of 50 to a
`RidgeAccumulator` (#804) and solves and scores the path after each block from the accumulators alone. It reports the
learning curve, the time to come within 10% of the final validation score, and against `ridge_path` on the same rows
in memory: the bytes kept, the solve times and the largest difference between the fits. See the
[19 December baseline](baselines/readout-stream-2026-12-19-b200.md): the fits agree to 5e-11, and the accumulator keeps
0.34 MB against 31–40 MB of features.

## Projected symmetric contraction in training

`turbomace bench training-symcon MODEL.tmace DATA_DIR` times a full force-training step with
`TrainableProgram(contraction="projected")`, the default, against `"reference"`, on #799's cases. It reports the time,
the CUDA peak above the pre-step allocation and the force difference. See the
[15 December baseline](baselines/training-symcon-2026-12-15.md) (symmetric contraction only) and the
[16 December baseline](baselines/training-conv-2026-12-16.md) (with the convolution, #798). `turbomace bench
training-capacity MODEL.tmace` finds the largest SrTiO₃ supercell whose training step fits on the GPU with each
contraction.
`turbomace bench training-symcon-orders` exports synthetic models at correlation orders 1–4 and hidden irreps up to
`2e` and reports the plan sizes, the per-atom intermediates of both paths and the step; see the
[16 December baseline](baselines/training-symcon-orders-2026-12-16-b200.md).
With `--channels 32`, `64` or `256`, the [channel baseline](baselines/training-symcon-channels-2026-12-16-b200.md) shows
the same peak reduction at every channel count (2.0–3.4× at ν = 2–3).
`turbomace bench training-changing MODEL.tmace` times the whole update (forward, force loss, backward and Adam) on a
new rattled SrTiO₃ structure every step, from 40 to 8,640 atoms; see the
[19 December baseline](baselines/training-changing-2026-12-19-b200.md): the projected path is 1.1–1.7× faster at every
size and peaks 2.3–2.4× lower.
`turbomace bench training-symcon-factor MODEL.tmace` factorises each fixed map exactly (rank about half of
`min(n_mono, O K)`) and times the step with it dense, factorised and sparse, phase by phase; see the
[19 December baseline](baselines/training-symcon-factor-2026-12-19-b200.md): the factorised step is within 2% of
the dense one, so the dense map stays.

## Centred energy and other fine-tuning objectives

`turbomace bench centred-energy MODEL.tmace DATA_DIR` fine-tunes MACE-OMAT-0 on rMD17 molecules with four energy
terms (total, centred, per-atom, none) plus the force MSE, using #805's second-subset protocol. It reports the
median test MAE per objective. See the [16 December baseline](baselines/centred-energy-2026-12-16.md).

## Training steps replayed as CUDA graphs

`turbomace bench training-graph MODEL.tmace DATA_DIR` times #802's ethanol force-training step three ways: eager,
eager with prepared inputs, and replayed with `GraphedStep`. It also reports the recording time and the weight
difference after the same steps. `turbomace bench training-graph-curve` runs both for 2,000 updates and compares the
loss curves, the weights and the test errors. See the [16 December baseline](baselines/training-graph-2026-12-16.md).
`--contraction reference` runs the steps with the reference contraction instead of the default projected one; the
[combined baseline](baselines/training-graph-projected-2026-12-16-b200.md) shows replay and the projections
composing: 3.5–6.3× over the reference eager step in fp32.
`turbomace bench training-graph-buckets MODEL.tmace DATA_DIR` trains a pass over batches of eight rMD17 molecules
drawn at random from ethanol, malonaldehyde and uracil, so atom and edge counts change from batch to batch, eagerly and
with `GraphedSteps` for several edge buckets and cache sizes. It reports the pass time with recordings included,
the median step, the hit rate, recordings, evictions, recording time, the memory the recordings keep and the
padding fraction.

## Restricted training backward

`turbomace bench training-trace MODEL.tmace` runs one force-matching step of the training guide with
`loss.backward()` and with `loss.backward(inputs=trainable)` (#800). It counts the autograd nodes each evaluates,
compares every weight gradient and times both. See the
[15 December baseline](baselines/training-backward-trace-2026-12-15.md): on PyTorch 2.3.1 to 2.9.1 the restricted
call skips the same geometry branch (about 10% of the nodes, none added), with bitwise-identical fp64 CPU gradients.

## Phonons at selected q-points

`turbomace bench phonon-commensurate MODEL.tmace` times `CommensuratePhonons` (#782) on silicon: subsets of the 5³ grid,
the commensurate points of a band path, and every point of a mesh, each in one diagonal cell, the smallest cells, the
smallest cells with symmetry, and `auto`. See the [15 December baseline](baselines/phonon-commensurate-2026-12-15.md):
48 points of the 5³ grid take 480 atom evaluations with symmetry against 3,000 in the diagonal cell; without symmetry
all 124 nonzero points need more than the diagonal cell.

## Phonons at any wave vector

`turbomace bench phonon-bloch MODEL.tmace [--device cuda]` evaluates `turbomace.bloch.dynamical_matrices` along a
band path of diamond Si and cubic SrTiO3, then runs `Phonons` with N × N × N supercells on the same path. It reports
the time, the Bloch path's peak memory, and the largest difference in phonon energy along the path and at
q-points each supercell contains. See the [15 December baseline](baselines/phonon-bloch-2026-12-15.md). The supercell
bands converge to the Bloch ones (Si 0.05 meV and SrTiO3 0.7 meV at 6 × 6 × 6), while the Bloch path costs about
50 ms per q-point on a B200. `--structures srtio3-triclinic` takes SrTiO3 without symmetry and `--mesh M` a Γ-centred
mesh instead of the path. See the [16 December low-symmetry baseline](baselines/phonon-bloch-triclinic-2026-12-16-b200.md):
the supercells need 8 × 8 × 8 (2,560 atoms) to come within 0.2 meV of the Bloch bands.

## Muon on the channel matrices

`turbomace bench hybrid-muon MODEL.tmace DATA_DIR` reruns the held-out fine-tuning experiment of #806 on rMD17
molecules (split 01 NPZ files, as for `readout-ridge`). It compares Adam on every weight with
`turbomace.optim.hybrid_optimizer`, which puts Muon on the channel matrices and Adam on the rest. Both arms start from
the same weights and see the same batches, over three learning rates, three checkpoints and three seeds. See the
[15 December baseline](baselines/hybrid-muon-2026-12-15.md).

## CUDA host spline uploads

With `TM_TABLE_DEVICE=0`, compare the default fp32 fill against `TM_TABLE_PAR=0` in separate processes. Use `TM_PROFILE=1` for fill and upload times. Record peak RSS and VRAM on the first call and when adding elements.

For device growth, leave `TM_TABLE_DEVICE` unset, compare `TM_TABLE_INCR=0` with the default and record pair reuse counts from `TM_PROFILE=1`.

For CUDA quintic fallback (#970), record the coefficient bytes and choice from `TM_DEBUG=1`. Compare cubic, quintic and exact evaluation on identical graphs with enough budget for both tables, then check automatic selection at each byte threshold.

## CUDA bead neighbour compaction experiment

With Triton installed, run `python -m bench.pimd_compact /path/to/omat0.tmace --material water`
and repeat with `--material oxide`. This single-process benchmark compares independent bead lists,
replicated centroid candidates and per-bead filtering of centroid candidates at cutoff plus skin.
It prints one JSON record per bead count and skin, with all six execution orders. The optional
kernels run only during the experiment. No installed driver defaults change.

Times include setup of each trajectory. Rebuild times use 32 iterations after warm-up.
The scalar count covers PyTorch scalar reads during one rebuild. The separate driver count
excludes these reads. Peak Torch allocation is in bytes. Engine bytes report retained buffers
after the run, including earlier high-water marks. Compare the same precision and skin and
also compare the best skin per method.

The optional `--method buffered` caches an outer shell up to 1.5 Å wider than the
current centroid search. A rebuild reuses that shell only if every wrapped bead still
lies inside its original displacement budget. The rebuild microbenchmark holds the
coordinates fixed, so it measures a cache hit. The trajectories include misses.

See the [Baskerville results and qualification limits](baselines/cuda-pimd-797.md)
before interpreting a narrow-skin gain as a change to the best trajectory time.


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
MD step. The initial evaluation of the final cell is checked against its forced
Metal path and CPU fp64 exact evaluation outside the timing windows. Inspect
`512.json`, `auto.json` and `comparison.json`. The command fails on an incomplete
comparison, failed accuracy check or a slowdown above 3% in steady calls or MD.
Inspect first-call and growth costs separately when choosing a budget for short runs.
